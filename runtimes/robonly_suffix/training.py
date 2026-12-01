"""Training-only RobotOnly objective. The deployed cached Euler solver lives in policy.py."""
import math
import torch
from torch import nn
from . import core,packed_attention
from .train_inputs import CAMERAS,augment,draws
from .vision_batch import embed_views

def configure_compute(benchmark=True):
    torch.use_deterministic_algorithms(False)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=True
    torch.backends.cudnn.benchmark=benchmark

def prefix_features(p,images,obs):
    b=len(obs.state)
    embeds=embed_views(p.paligemma_with_expert,images)
    visual=embeds.reshape(3,b,embeds.shape[1],-1).transpose(0,1).reshape(b,-1,embeds.shape[-1])
    # Native pi05 embeds language in the pretrained parameter dtype before scaling.
    language=p.paligemma_with_expert.embed_language_tokens(obs.tokenized_prompt).to(torch.bfloat16)*math.sqrt(embeds.shape[-1])
    return torch.cat((visual,language),dim=1)

class Objective(nn.Module):
    def __init__(self,framework,gc):
        super().__init__()
        self.framework=framework
        self.recompute=gc=='full'

    def forward(self,batch,seed,reference=False,noise=None):
        p=self.framework.policy_model
        inputs=batch['inputs']
        # Observation.from_dict normalizes uint8 and replaces its image dict entries.
        obs=self.framework._model_module.Observation.from_dict({**inputs,'image':dict(inputs['image'])})
        a=inputs['actions'].float()
        g,valid=batch['traj'],batch['valid'][:,:,None]
        devices=a.device
        ea,sa,eg,sg,drop=draws(devices,len(a),a.shape[-1],seed) if noise is None else noise
        xg=torch.where(valid,torch.lerp(g,eg,sg[:,None,None]),eg)
        xa=torch.lerp(a,ea,sa[:,None,None])
        images=augment(obs.images,seed)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            if reference:
                # Actual original three-call SigLIP and native monolithic eager Gemma.
                masks=[obs.image_masks[k] for k in CAMERAS]
                data=core.prefix(p,(images,masks,obs.tokenized_prompt,obs.tokenized_prompt_mask,obs.state))
                vg,va=core.velocity(p,data,xg,xa,sg,sa,drop)
            else:
                pre=prefix_features(p,images,obs)
                sx,cond=core.suffix(p,obs.state,xg,xa,sg,sa)
                group=packed_attention.layout(batch['packing'],drop)
                vg,va=packed_attention.velocities(p,pre,sx,cond,group,self.recompute)
        return (va-(ea-a)).square().mean(),torch.where(valid,(vg-(eg-g)).square(),0.).sum()
