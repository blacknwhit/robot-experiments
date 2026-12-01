"""Run two actual Gloo workers twice. The restart must reproduce the next update."""
import json,os,random,sys,tempfile
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from rk_checkpoint import Incompatible,leaf_hash,load,save,select,rng_state

from optim import optimizer_for

class Small(nn.Module):
    def __init__(self):
        super().__init__();self.base=nn.Linear(4,8);self.traj_out_proj=nn.Linear(8,4)
    def forward(self,x):return self.traj_out_proj(self.base(x).tanh())

def rank_main(rank,root,phase):
    root=Path(root);torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method=(root/f'init_{phase}').resolve().as_uri(),rank=rank,world_size=2)
    torch.manual_seed(42);np.random.seed(42+rank);random.seed(42+rank)
    model=Small();wrapped=DistributedDataParallel(model)
    hashes=[None,None];dist.all_gather_object(hashes,leaf_hash(model.state_dict()));assert len(set(hashes))==1
    c=dict(learning_rates=[.001,.006],betas=[.9,.95],eps=1e-8,weight_decay=1e-10,stats_sha256='fixture-stats',code_sha256='fixture-code')
    opt=optimizer_for(model,c)
    def update():
        x=torch.randn(4,4)+rank+.01*random.random()+.01*np.random.random()
        loss=wrapped(x).square().mean();loss.backward()
        dist.all_gather_object(hashes,leaf_hash([p.grad for p in model.parameters()]));assert len(set(hashes))==1
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step();opt.zero_grad(set_to_none=True)
    if phase=='reference':
        update()
        save(root/'ck',model,opt,dict(step=1,next_sample=64,global_batch=64,lrs=c['learning_rates']),c,'same',rank,2)
    else:
        path,m=select(root/'ck','same',2,True);assert path.name=='step_0000001'
        assert load(path,m,model,opt,rank)['next_sample']==64
    update()
    proof=leaf_hash([model.state_dict(),opt.state_dict(),rng_state(),128])
    out=root/f'proof_{rank}'
    if phase=='reference':out.write_text(proof)
    else:assert out.read_text()==proof
    dist.barrier();dist.destroy_process_group()

def main():
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        mp.spawn(rank_main,args=(tmp,'reference'),nprocs=2)
        (p/'ck/step_0000002').mkdir()
        (p/'ck/step_0000002/model.pt').write_bytes(b'unsealed')
        mp.spawn(rank_main,args=(tmp,'restart'),nprocs=2)
        try:select(p/'ck','changed_sha',2,True)
        except Incompatible:pass
        else:raise AssertionError('incompatible config accepted')
        print(json.dumps(dict(gloo_ranks=2,initial_equal=True,gradients_equal=True,corrupt_fallback=1,
                              config_change_rejected=True,step2_rank_leaf_hashes=[(p/f'proof_{i}').read_text() for i in range(2)])))
if __name__=='__main__':main()
