"""Full-sequence, layer-major reference for checking the deployed cached solver.

Every Euler step recomputes every prefix and suffix layer. No KV cache object is
created. The two query blocks use native-shaped GEMMs so BF16 reduction order
can be compared separately from different sequence lengths in the training path.
"""
import torch
from . import core


def full_velocity(policy,data,g,a,sg,sa,drop,cache=None):
    if cache is not None:
        raise ValueError('Full-sequence reference does not take a cache')
    from transformers.models.gemma import modeling_gemma as gemma
    px,pad,flags,state=data
    sx,cond=core.suffix(policy,state,g,a,sg,sa)
    pmodel=policy.paligemma_with_expert.paligemma.language_model
    smodel=policy.paligemma_with_expert.gemma_expert.model
    dtype=pmodel.layers[0].self_attn.q_proj.weight.dtype
    if dtype==torch.bfloat16:px,sx=px.to(dtype),sx.to(dtype)
    length=px.shape[1]
    mask,pos=core.layout(pad,flags,drop,False)
    prefix_mask=policy._prepare_attention_masks_4d(mask[:,:length,:length].contiguous())
    suffix_mask=policy._prepare_attention_masks_4d(mask[:,length:,:].contiguous())
    pr=pmodel.rotary_emb(px,pos[:,:length])
    sr=smodel.rotary_emb(sx,pos[:,length:])

    def qkv(layer,x,condition,rotary):
        z,gate=layer.input_layernorm(x,condition)
        attn=layer.self_attn
        shape=(*x.shape[:2],-1,attn.head_dim)
        q=attn.q_proj(z).view(shape).transpose(1,2)
        k=attn.k_proj(z).view(shape).transpose(1,2)
        v=attn.v_proj(z).view(shape).transpose(1,2)
        q,k=gemma.apply_rotary_pos_emb(q,k,*rotary)
        return q,k,v,gate

    def finish(layer,x,q,k,v,mask,gate,condition):
        attn=layer.self_attn
        val,_=gemma.eager_attention_forward(attn,q,k,v,mask,scaling=attn.scaling,dropout=0.)
        out=attn.o_proj(val.reshape(*x.shape[:2],-1).contiguous())
        x=gemma._gated_residual(x,out,gate)
        z,gate=layer.post_attention_layernorm(x,condition)
        return gemma._gated_residual(x,layer.mlp(z),gate)

    for prefix_layer,suffix_layer in zip(pmodel.layers,smodel.layers,strict=True):
        pq,pk,pv,pg=qkv(prefix_layer,px,None,pr)
        sq,sk,sv,sgate=qkv(suffix_layer,sx,cond,sr)
        px=finish(prefix_layer,px,pq,pk,pv,prefix_mask,pg,None)
        sx=finish(suffix_layer,sx,sq,torch.cat((pk,sk),2),torch.cat((pv,sv),2),suffix_mask,sgate,cond)
    sx,_=smodel.norm(sx,cond)
    return policy.traj_out_proj(sx[:,:9].float()).float(),policy.action_out_proj(sx[:,9:].float()).float()
