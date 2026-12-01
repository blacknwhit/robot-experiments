"""Training-only varlen GQA. Queries are disjoint, including on motion-drop rows."""
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint


def packing_indices(pad):
    """Build the integer maps in Collate while language/image validity is still on the CPU."""
    batch, width = pad.shape
    prefix_indices = np.flatnonzero(pad.reshape(-1))
    lengths = pad.sum(axis=1, dtype=np.int32)
    ends = np.r_[np.int32(0), lengths.cumsum(dtype=np.int32)]
    n_prefix = len(prefix_indices)
    total = n_prefix + batch * 59
    # Three KV views isolate backward accumulation into a fixed three-way sum.
    # There are no repeated destination indices inside an individual view.
    keys = [np.arange(n_prefix)]
    for row in range(batch):
        pre = np.arange(ends[row], ends[row+1])
        suffix = n_prefix + row * 59 + np.arange(59)
        keys.extend((total + np.r_[pre,suffix], 2*total + np.r_[pre,suffix[9:]]))
    key_lengths = np.r_[lengths,np.column_stack((lengths+59,lengths+50)).reshape(-1)]
    order = np.r_[np.arange(50,59), np.arange(50)]
    positions = np.concatenate([np.arange(n) for n in lengths]+[order+n for n in lengths])
    return dict(prefix_index=torch.from_numpy(prefix_indices.astype(np.int64)),
                keys=torch.from_numpy(np.concatenate(keys).astype(np.int64)),
                prefix_cu=torch.from_numpy(ends), key_cu=torch.from_numpy(np.r_[np.int32(0),key_lengths.cumsum(dtype=np.int32)]),
                positions=torch.from_numpy(positions.astype(np.int64)), max_prefix=int(lengths.max()))


@dataclass
class Layout:
    prefix_index: torch.Tensor
    keys: torch.Tensor
    q_cu: torch.Tensor
    key_cu: torch.Tensor
    positions: torch.Tensor
    max_prefix: int


def layout(mapping, drop):
    # Undropped: [59, 0] query lengths. Dropped: [9, 50].
    # Both pairs contain exactly 59 queries; no GPU-dependent allocation or nonzero().
    ends = mapping['prefix_cu']
    base = ends[-1] + torch.arange(len(drop), device=drop.device, dtype=torch.int32)*59
    suffix_ends = torch.stack((base+59-drop.int()*50,base+59),dim=1).flatten()
    return Layout(mapping['prefix_index'],mapping['keys'],torch.cat((ends,suffix_ends)),mapping['key_cu'],
                  mapping['positions'],mapping['max_prefix'])


def grouped_attention(q,k,v,group,scale):
    from flash_attn import flash_attn_varlen_func
    def pack(t):
        return torch.cat((t,t,t),dim=0).index_select(0,group.keys)
    return flash_attn_varlen_func(q.contiguous(),pack(k),pack(v),group.q_cu,group.key_cu,
                                  max(group.max_prefix,59),group.max_prefix+59,
                                  dropout_p=0.,softmax_scale=scale,causal=False,deterministic=True).flatten(1)


def velocities(policy, prefix, suffix, condition, group, recompute):
    from transformers.models.gemma import modeling_gemma as gemma
    backbone=policy.paligemma_with_expert
    prefix_model=backbone.paligemma.language_model
    expert=backbone.gemma_expert.model
    # The native joint path enters with BF16 residuals, even when masters are FP32.
    pre=prefix.flatten(0,1).index_select(0,group.prefix_index).to(torch.bfloat16)
    suf=suffix.to(torch.bfloat16)
    rotary=prefix_model.rotary_emb(pre,group.positions.unsqueeze(0))
    def layer_call(index,pre,suf,cond):
        cond._repeated_time_groups=True  # Checkpoint recomputation has the same two expanded clocks.
        lp,ls=prefix_model.layers[index],expert.layers[index]
        def project(layer,value,clock):
            x,gate=layer.input_layernorm(value,cond=clock)
            att=layer.self_attn
            shape=(x.numel()//x.shape[-1],-1,att.head_dim)
            return att.q_proj(x).reshape(shape),att.k_proj(x).reshape(shape),att.v_proj(x).reshape(shape),gate
        pq,pk,pv,pg=project(lp,pre,None)
        sq,sk,sv,sg=project(ls,suf,cond)
        q,k=gemma.apply_rotary_pos_emb(torch.cat((pq,sq))[None],torch.cat((pk,sk))[None],*rotary,unsqueeze_dim=2)
        out=grouped_attention(q[0],k[0],torch.cat((pv,sv)),group,lp.self_attn.scaling)
        def finish(layer,value,clock,gate,att):
            value=gemma._gated_residual(value,layer.self_attn.o_proj(att),gate)
            norm,gate=layer.post_attention_layernorm(value,cond=clock)
            return gemma._gated_residual(value,layer.mlp(norm),gate)
        return (finish(lp,pre,None,pg,out[:len(pre)]),
                finish(ls,suf,cond,sg,out[len(pre):].view(*suf.shape[:2],-1)))
    for i in range(len(prefix_model.layers)):
        if recompute:
            pre,suf=checkpoint(layer_call,i,pre,suf,condition,use_reentrant=False,preserve_rng_state=False)
        else:
            pre,suf=layer_call(i,pre,suf,condition)
    hidden=expert.norm(suf,cond=condition)[0].float()
    return policy.traj_out_proj(hidden[:,:9]).float(),policy.action_out_proj(hidden[:,9:]).float()
