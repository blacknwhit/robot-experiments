"""H100 real-B8 acceptance for the optimized training kernel and full-gradient direction."""
import argparse
import gc
import json
from pathlib import Path
import random

import numpy as np
import pyarrow
import torch
from omegaconf import OmegaConf

from contract import write_json
from window_index import ensure_index
from windows import loader
from optim import prepare_parameters
from robonly_suffix.policy import make_framework
from robonly_suffix.training import configure_compute,Objective
from robonly_suffix.train_inputs import to_device,draws

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('phase',choices=('eager','flash'));ap.add_argument('--config',required=True,type=Path)
    ap.add_argument('--work',required=True,type=Path);ap.add_argument('--legacy-batch',type=Path)
    args=ap.parse_args()
    c=json.loads(args.config.read_bytes())
    root=args.work;root.mkdir(parents=True,exist_ok=True);c['window_index']=str(ensure_index(c))
    configure_compute(c['cudnn_benchmark'])
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    data=next(iter(loader(c,0,1,0)))
    device=torch.device('cuda',0);rows=to_device(data,device)
    cfg=OmegaConf.create(c['framework_config'])
    cfg.framework.pi05.gradient_checkpointing=args.phase=='eager'
    model=make_framework(cfg,42)
    if args.phase=='flash':
        prepare_parameters(model)
        model.policy_model.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant':False})
    model.to(device).train()
    if args.legacy_batch:
        legacy=torch.load(args.legacy_batch,map_location='cpu',weights_only=False)
        def compare(a,b):
            if isinstance(a,dict):
                assert set(a)==set(b)
                for k in a:compare(a[k],b[k])
            else:torch.testing.assert_close(a.cpu(),b.cpu(),rtol=0,atol=0)
        inp={k:v for k,v in rows['inputs'].items() if k!='actions'}
        inp['image']=dict(inp['image'])
        model._model_module.Observation.from_dict(inp)
        compare(inp,legacy['inputs'])
        if 'actions' in legacy:compare(rows['inputs']['actions'],legacy['actions'])
        np.testing.assert_array_equal(data['traj'].numpy(),legacy['traj'])
        np.testing.assert_array_equal(data['valid'].numpy(),legacy['valid'])
        assert data['index'].tolist()==[v[0] for v in legacy['ids']]
    objective=Objective(model,'full')
    seed=42
    noise=draws(device,8,32,seed)
    with torch.enable_grad():
        a,n=objective(rows,seed,reference=args.phase=='eager',noise=noise)
        g=n/(rows['valid'].sum()*12)
        (a+.5*g).backward()
    active=[(name,p.grad) for name,p in model.named_parameters() if p.grad is not None]
    assert len(active)==810
    metrics=dict(action=float(a.detach()),trajectory=float(g.detach()),active=len(active),micro_batch=8,
                 drop=noise[-1].cpu().tolist(),leading=(noise[-2]<noise[1]).cpu().tolist(),seed=seed)
    directory=root/'reference_grads'
    if args.phase=='eager':
        directory.mkdir(exist_ok=False)
        for i,(name,grad) in enumerate(active):
            torch.save((name,grad.detach().cpu()),directory/f'{i:04}.pt')
        write_json(root/'eager.json',metrics)
        print('EAGER',json.dumps(metrics));return
    sums=torch.zeros(3,device=device,dtype=torch.float64)
    families={}
    for i,(name,grad) in enumerate(active):
        key,other=torch.load(directory/f'{i:04}.pt',map_location='cpu',mmap=True,weights_only=True)
        if key!=name or other.shape!=grad.shape:raise ValueError('Gradient identity mismatch')
        family=next((k for k in ('vision_tower','language_model','gemma_expert','multi_modal_projector','traj_') if k in name),'other_heads')
        if family not in families:families[family]=torch.zeros_like(sums)
        x,y=grad.detach().reshape(-1),other.reshape(-1)
        for j in range(0,len(x),2**20):
            xc=x[j:j+2**20].double();yc=y[j:j+2**20].to(device=device,dtype=torch.float64)
            contribution=torch.stack((torch.dot(xc,yc),torch.dot(xc,xc),torch.dot(yc,yc)))
            sums+=contribution;families[family]+=contribution
    del active
    model.zero_grad(set_to_none=True)
    dot,xx,yy=sums.cpu().tolist()
    ref=json.loads((root/'eager.json').read_bytes())
    assert metrics['drop']==ref['drop'] and metrics['leading']==ref['leading']
    diffs={k:abs(metrics[k]-ref[k])/abs(ref[k]) for k in ('action','trajectory')}
    with torch.no_grad():
        from robonly_suffix import core,packed_attention
        from robonly_suffix.train_inputs import augment
        p=model.policy_model;inp=rows['inputs']
        obs=model._model_module.Observation.from_dict({**inp,'image':dict(inp['image'])})
        ea,sa,eg,sg,_=noise
        xa=torch.lerp(inp['actions'].float(),ea,sa[:,None,None]);g=torch.where(rows['valid'][:,:,None],torch.lerp(rows['traj'],eg,sg[:,None,None]),eg)
        drop=torch.ones_like(sa,dtype=torch.bool)
        from robonly_suffix.training import prefix_features
        with torch.autocast('cuda',dtype=torch.bfloat16):
            px=prefix_features(p,augment(obs.images,seed),obs);layout=packed_attention.layout(rows['packing'],drop)
            def va(gv,clock):
                sx,cond=core.suffix(p,obs.state,gv,xa,clock,sa)
                return packed_attention.velocities(p,px,sx,cond,layout,False)[1]
            blocked=float((va(g,sg)-va(g*7+3,sg*.17)).abs().max())
    cosines={}
    for name,triplet in families.items():
        xy,x2,y2=triplet.cpu().tolist()
        cosines[name]=xy/(x2*y2)**.5 if x2*y2 else None
    cosine=dot/(xx*yy)**.5
    accepted=max(diffs.values())<1e-3 and cosine>.999 and blocked==0.
    write_json(root/'flash.json',dict(accepted=accepted,eager=ref,flash=metrics,relative_loss_errors=diffs,
                                    gradient_cosine=cosine,group_gradient_cosines=cosines,blocked_action_velocity_max=blocked,
                                    gradient_elements=sum(p.numel() for p in model.parameters() if p.requires_grad)))
    print('FLASH',json.dumps(json.loads((root/'flash.json').read_bytes())),flush=True)
    if not accepted:raise RuntimeError('Flash/eager numerical acceptance failed')

if __name__=='__main__':main()
