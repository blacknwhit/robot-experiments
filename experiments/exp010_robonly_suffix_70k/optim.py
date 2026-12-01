"""One FP32 master parameter per trainable weight; preserve all native export dtypes."""
import torch

LAST_PREFIX='paligemma_with_expert.paligemma.model.language_model.layers.17.'
UNUSED={LAST_PREFIX+suffix for suffix in (
    'self_attn.o_proj.weight','mlp.gate_proj.weight','mlp.up_proj.weight','mlp.down_proj.weight',
    'post_attention_layernorm.weight')} | {
    'paligemma_with_expert.paligemma.model.language_model.norm.weight','paligemma_with_expert.gemma_expert.lm_head.weight'}

def prepare_parameters(framework):
    dtypes={k:t.dtype for k,t in framework.state_dict().items()}
    params=dict(framework.policy_model.named_parameters())
    if not UNUSED.issubset(params) or len(params)-len(UNUSED)!=810 or len(dtypes)!=818:
        raise ValueError('The released parameter topology has changed')
    from robonly_suffix.vision_batch import configure_training_vision
    configure_training_vision(framework.policy_model.paligemma_with_expert.paligemma.vision_tower.vision_model)
    for name,param in params.items():
        if name in UNUSED:param.requires_grad_(False)
        else:param.data=param.data.float()
    return dtypes

def optimizer_for(model,c):
    p=getattr(model,'policy_model',model)
    base=[];traj=[]
    for name,param in p.named_parameters():
        if param.requires_grad:
            group=traj if name.split('.')[0] in ('traj_in_proj','traj_out_proj','traj_time_pos_emb') else base
            group.append(param)
    groups=[dict(params=items,lr=rate) for items,rate in zip((base,traj),c['learning_rates'],strict=True)]
    return torch.optim.AdamW(groups,betas=tuple(c['betas']),eps=c['eps'],weight_decay=c['weight_decay'],
                             fused=base[0].is_cuda)
