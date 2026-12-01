"""Nine RobotOnly tokens and fifty action tokens, sharing the pretrained Action Expert."""
from types import MethodType
import torch
from torch import nn
from torch.nn import functional as F

def token_norm(self,x,cond=None):
    native=self._phase0_native
    if cond is None or cond.ndim==2:
        return native(x,cond=cond)
    if cond.shape[:2]!=x.shape[:2] or cond.shape[-1]!=self.cond_dim:
        raise ValueError('Token and modulation dimensions differ')
    # The constructed suffix contains precisely two expanded time embeddings.
    # Project each original batch once, retaining native BF16 arithmetic.
    if getattr(cond,'_repeated_time_groups',False):
        rows=[]
        for start,end in ((0,9),(9,59)):
            mod=self.dense(cond[:,start])
            rows.append(mod[:,None].expand(-1,end-start,-1))
        modulation=torch.cat(rows,1)
    else:
        # Independent token times, including tensors reconstructed by checkpointing.
        modulation=torch.stack([self.dense(row) for row in cond.unbind(1)],1)
    scale,shift,gate=modulation.chunk(3,dim=-1)
    out=self._norm(x)*(1+scale.float())+shift.float()
    return out.to(x.dtype),gate.to(x.dtype)

def _install(policy):
    assert policy.pi05 and policy.config.action_horizon==50
    dim=policy.action_in_proj.out_features
    policy.traj_in_proj=nn.Linear(15,dim)
    policy.traj_out_proj=nn.Linear(dim,15)
    nn.init.normal_(policy.traj_out_proj.weight,std=.001)
    nn.init.zeros_(policy.traj_out_proj.bias)
    policy.traj_time_pos_emb=nn.Parameter(torch.randn(1,9,dim)*.01)
    norms=[]
    for layer in policy.paligemma_with_expert.gemma_expert.model.modules():
        if layer.__class__.__name__=='GemmaRMSNorm' and layer.dense is not None:
            layer._phase0_native=layer.forward
            layer.forward=MethodType(token_norm,layer);norms.append(layer)
    assert len(norms)==2*len(policy.paligemma_with_expert.gemma_expert.model.layers)+1
    # Reproduce the sealed R initialization by taking the common slice of the 15D heads.
    old_in,old_out=policy.traj_in_proj,policy.traj_out_proj
    ip,op=nn.Linear(12,dim),nn.Linear(dim,12)
    with torch.no_grad():
        ip.weight.copy_(old_in.weight[:,:12]);ip.bias.copy_(old_in.bias)
        op.weight.copy_(old_out.weight[:12]);op.bias.copy_(old_out.bias[:12])
    policy.traj_in_proj,policy.traj_out_proj=ip,op
    if len(norms)!=37:raise ValueError(f"Expected 37 adaptive norms, got {len(norms)}")
    return len(norms)

def install(policy,seed=42):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return _install(policy)

def make_att_2d_masks(pad,flags):
    blocks=torch.cumsum(flags,1)
    return (blocks[:,None,:]<=blocks[:,:,None]) & pad[:,None,:] & pad[:,:,None]

def suffix(policy,state,g,a,sg,sa):
    from openpi.models_pytorch.pi0_pytorch import create_sinusoidal_pos_embedding
    aemb,_,_,ac=policy.embed_suffix(state,a,sa)
    time=create_sinusoidal_pos_embedding(sg,aemb.shape[-1],min_period=4e-3,max_period=4.,device=sg.device).to(sg.dtype)
    gc=F.silu(policy.time_mlp_out(F.silu(policy.time_mlp_in(time))))
    cond=torch.cat((gc[:,None].expand(-1,9,-1),ac[:,None].expand(-1,50,-1)),1)
    cond._repeated_time_groups=True
    return torch.cat((policy.traj_in_proj(g)+policy.traj_time_pos_emb,aemb),1),cond

def layout(pad,flags,drop,cached=False):
    assert drop.dtype==torch.bool and drop.shape==(len(pad),)
    b,p=pad.shape
    suffix=torch.ones(b,59,59,device=pad.device,dtype=torch.bool)
    suffix[:,9:,:9] &= ~drop[:,None,None]
    if cached:
        mask=torch.cat((pad[:,None,:].expand(-1,59,-1),suffix),2)
    else:
        # Use native prefix-LM mask for full training, then restrict the B block.
        sp=torch.ones(b,59,device=pad.device,dtype=torch.bool)
        sf=torch.zeros_like(sp);sf[:,0]=True
        mask=make_att_2d_masks(torch.cat((pad,sp),1),torch.cat((flags,sf),1))
        mask[:,p+9:,p:p+9] &= ~drop[:,None,None]
    # Physical tensor order is [G,A]. Preserve pretrained action RoPE positions
    # when B discards G, and use identical IDs in B and C.
    offset=pad.long().sum(1,keepdim=True)
    order=torch.cat((torch.arange(50,59,device=pad.device),torch.arange(50,device=pad.device)))
    pos=offset+order[None]
    if not cached:pos=torch.cat((pad.long().cumsum(1)-1,pos),1)
    return mask,pos

def prefix(policy,prepared):
    images,masks,tokens,lang_mask,state=prepared
    x,pad,flags=policy.embed_prefix(images,masks,tokens,lang_mask)
    return x,pad,flags,state

def prefix_cache(policy,data):
    px,pad,flags,_=data
    backbone=policy.paligemma_with_expert
    backbone.paligemma.language_model.config._attn_implementation='eager'
    backbone.gemma_expert.model.config._attn_implementation='eager'
    _,cache=backbone.forward(inputs_embeds=[px,None],position_ids=pad.long().cumsum(1)-1,
            attention_mask=policy._prepare_attention_masks_4d(make_att_2d_masks(pad,flags)),
            past_key_values=None,use_cache=True)
    return cache

def decode_actions(model,prepared_batch,normalized):
    """Same embodiment inverse transforms as the native closed-loop entry point."""
    import numpy as np
    outputs=[]
    for i,chunk in enumerate(normalized):
        action=model._output_transform(dict(state=prepared_batch['state'][i].detach().cpu().numpy(),
                                           actions=chunk.detach().float().cpu().numpy()))['actions']
        assert action.shape==(50,model.environment_action_dim) and np.isfinite(action).all()
        outputs.append(action)
    return np.stack(outputs)

def velocity(policy,data,g,a,sg,sa,drop,cache=None):
    px,pad,flags,state=data
    sx,cond=suffix(policy,state,g,a,sg,sa)
    model=policy.paligemma_with_expert
    dtype=model.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
    if dtype==torch.bfloat16:
        sx=sx.to(dtype)
        if cache is None:px=px.to(dtype)
    mask,pos=layout(pad,flags,drop,cache is not None)
    hidden,_=model.forward(inputs_embeds=[px if cache is None else None,sx],position_ids=pos,
                           attention_mask=policy._prepare_attention_masks_4d(mask),use_cache=False,
                           past_key_values=cache,adarms_cond=[None,cond])
    h=hidden[1].float()
    return policy.traj_out_proj(h[:,:9]).float(),policy.action_out_proj(h[:,9:]).float()
