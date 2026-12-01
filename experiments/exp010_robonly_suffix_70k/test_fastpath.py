"""Check variable-length visibility, transform semantics and checkpoint size validation."""
import ast
from collections.abc import Sequence
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from contract import ROOT
sys.path.insert(0,str(ROOT/'runtimes'))
from robonly_suffix import core
from robonly_suffix.packed_attention import packing_indices,layout
from robonly_suffix.train_inputs import CAMERAS,augment,draws

def test_masks():
    pads=torch.tensor([[1,1,1,0,0],[1,0,1,1,1],[1,1,1,1,1]],dtype=torch.bool)
    for drop in [torch.tensor([True,False,True]),torch.ones(3,dtype=torch.bool),torch.zeros(3,dtype=torch.bool)]:
        mapping=packing_indices(pads.numpy());p=layout(mapping,drop)
        original,_=core.layout(pads,torch.zeros_like(pads),drop)
        keys=p.keys.numpy()
        assert len(set(keys))==len(keys)
        flat=[(b,t) for b,row in enumerate(pads) for t in range(row.numel()) if row[t]]
        flat.extend((b,t+5) for b in range(3) for t in range(59))
        for block in range(len(p.q_cu)-1):
            qi=range(int(p.q_cu[block]),int(p.q_cu[block+1]))
            kv=keys[int(p.key_cu[block]):int(p.key_cu[block+1])]%len(flat)
            for idx in qi:
                b,t=flat[idx]
                assert {flat[i] for i in kv}=={(b,j) for j,v in enumerate(original[b,t]) if v}
    return True

def test_augment():
    source=ROOT/'runtimes/baseline/playground/Code/openpi_robocasa365/src/openpi/models_pytorch/preprocessing_pytorch.py'
    body=next(n for n in ast.parse(source.read_bytes()).body if getattr(n,'name','')=='preprocess_observation_pytorch')
    ns=dict(torch=torch,Sequence=Sequence,IMAGE_KEYS=CAMERAS,IMAGE_RESOLUTION=(224,224))
    exec(compile(ast.Module(body=[body],type_ignores=[]),str(source),'exec'),ns)
    x=torch.rand(2,3,224,224)*2-1
    obs=SimpleNamespace(images={key:x.clone() for key in CAMERAS},image_masks={},state=torch.zeros(2,16),
                        tokenized_prompt=None,tokenized_prompt_mask=None,token_ar_mask=None,token_loss_mask=None)
    diffs=[]
    for seed in (2,42,43):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            native=ns['preprocess_observation_pytorch'](obs,train=True).images
        outputs=augment(obs.images,seed)
        diffs.extend(float((a-native[k]).abs().max()) for a,k in zip(outputs,CAMERAS))
    assert max(diffs)<1e-4,diffs
    return max(diffs)

def test_packed_gradients():
    """Isolate visibility/packing derivatives from the rounding of the real BF16 flash kernel."""
    from unittest.mock import patch
    from types import ModuleType
    from robonly_suffix.packed_attention import grouped_attention
    torch.manual_seed(7)
    pads=torch.tensor([[1,1,0,0],[1,1,1,1]],dtype=torch.bool)
    drop=torch.tensor([False,True]);group=layout(packing_indices(pads.numpy()),drop)
    prefix=int(pads.sum());b,w=pads.shape
    tensors=[torch.randn(prefix+59*b,h,4,dtype=torch.float64,requires_grad=True) for h in (8,1,1)]
    def inner(q,k,v):
        scores=torch.einsum('qhd,khd->hqk',q,k.expand(-1,8,-1))*.5
        return torch.einsum('hqk,khd->qhd',scores.softmax(-1),v.expand(-1,8,-1))
    def exact_varlen(q,k,v,cq,ck,*dims,**options):
        return torch.cat([inner(q[cq[i]:cq[i+1]],k[ck[i]:ck[i+1]],v[ck[i]:ck[i+1]]) for i in range(len(cq)-1)])
    fake=ModuleType('flash_attn');fake.flash_attn_varlen_func=exact_varlen
    with patch.dict(sys.modules,{'flash_attn':fake}):packed=grouped_attention(*tensors,group,.5)
    full,_=core.layout(pads,torch.zeros_like(pads),drop)
    select=torch.cat((torch.nonzero(pads.flatten()).flatten()//w*(w+59)+torch.nonzero(pads.flatten()).flatten()%w,
                      (torch.arange(b)[:,None]*(w+59)+w+torch.arange(59)).flatten()))
    lifted=[]
    for t in tensors:
        v=t.new_zeros(b*(w+59),t.shape[1],4).index_copy(0,select,t)
        lifted.append(v.view(b,w+59,t.shape[1],4).expand(-1,-1,8,-1))
    q,k,v=lifted
    score=torch.einsum('bqhd,bkhd->bhqk',q,k)*.5
    probs=score.masked_fill(~full[:,None],torch.finfo(score.dtype).min).softmax(-1)
    ref=torch.einsum('bhqk,bkhd->bqhd',probs,v).flatten(0,1).index_select(0,select).flatten(1)
    target=torch.randn_like(ref)
    grads=torch.autograd.grad((packed*target).sum(),tensors)
    expected=torch.autograd.grad((ref*target).sum(),tensors)
    error=max([float((packed-ref).detach().abs().max())]+[float((x-y).abs().max()) for x,y in zip(grads,expected)])
    assert error<1e-12,error
    return error

if __name__=='__main__':
    import json
    torch.set_num_threads(1)
    print(json.dumps(dict(mask_matrix_exact=test_masks(),native_augmentation_max_abs=test_augment(),fp64_packing_forward_backward_max=test_packed_gradients())))
