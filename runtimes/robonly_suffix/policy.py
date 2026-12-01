"""Joint-FM training and the deterministic deployed Sync solver."""
from contextlib import nullcontext
import numpy as np
import torch
from . import core

def clocks(sa, branch, u):
    drop=branch<.2
    sg=torch.where((branch>=.6)&(sa>.05),.05+(sa-.05)*u,sa)
    return sg,drop

def autocast(device):
    return torch.autocast('cuda',dtype=torch.bfloat16) if device.type=='cuda' else nullcontext()

def make_framework(cfg, seed=42):
    import pyarrow  # load Arrow before OpenPI and the simulator-compatible native modules
    from starVLA.model.framework.openpi.pi05 import OpenPIPi05
    model=OpenPIPi05(cfg)
    if model._use_quantile_norm or (model.action_horizon,model.environment_action_dim,model.environment_state_dim)!=(50,12,16):
        raise RuntimeError("Expected native pi05_pretrain_human300 mean/std preprocessing")
    core.install(model.policy_model,seed)
    return model

@torch.inference_mode()
def sync(framework,example,seed,cached=True,check_mask=False,velocity_impl=None):
    p=framework.policy_model
    velocity=core.velocity if velocity_impl is None else velocity_impl
    obs,_,transformed=framework._prepare_batch([example],include_actions=False)
    device=next(p.parameters()).device
    rng=torch.Generator(device=device).manual_seed(int(seed))
    a=torch.randn((1,50,p.config.action_dim),device=device,generator=rng)
    g=torch.randn((1,9,15),device=device,generator=rng)[:,:,:12]
    drop=torch.zeros(1,dtype=torch.bool,device=device)
    with autocast(device):
        data=core.prefix(p,p._preprocess_observation(obs,train=False))
        cache=core.prefix_cache(p,data) if cached else None
        for i in range(10):
            t=torch.full((1,),1-i/10,device=device)
            vg,va=velocity(p,data,g,a,t,t,drop,cache)
            if check_mask and i==0:
                _,u=velocity(p,data,g,a,t,t,~drop,cache)
                _,v=velocity(p,data,7*g+3,a,t*.17,t,~drop,cache)
                if not torch.equal(u,v):raise RuntimeError('blocked action query changed')
            g=g-.1*vg;a=a-.1*va
            if cache is not None and cache.get_seq_length()!=data[1].shape[1]:
                raise RuntimeError('prefix cache acquired suffix tokens')
        result=core.decode_actions(framework,transformed,a)[0]
    out=np.array(result,dtype=np.float32,order='C',copy=True)
    if out.shape!=(50,12) or not np.isfinite(out).all():raise FloatingPointError('invalid environment action')
    return out
