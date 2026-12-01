"""External robot_eval_model_spec_v1 factory; stateless per-request action chunks."""
import hashlib,inspect,json
from pathlib import Path
import numpy as np
from robot_eval.api import ModelAdapter

class RobotOnlySyncAdapter(ModelAdapter):
    rng_mode='explicit_per_request'
    state_mode='stateless'
    max_concurrency=1
    backend='native'
    backend_version='model_native_v1'
    precision='native_bf16_autocast_fp32_output'
    def __init__(self,context):
        import pyarrow
        import torch
        from omegaconf import OmegaConf
        from strict_state_loader import strict_full_state_load
        from .policy import make_framework,sync
        from . import core
        cfg=OmegaConf.load(context.config)
        cfg.framework.pi05.init_checkpoint=None
        cfg.framework.pi05.assets_dir=str(Path(context.assets['norm_stats']).parent)
        def digest(p):
            with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
        stats_sha=digest(context.assets['trajectory_stats'])
        if stats_sha!=context.options['stats_sha256'] or digest(context.assets['norm_stats'])!=context.options['norm_sha256']:
            raise ValueError('stats asset digest changed')
        if digest(context.assets['tokenizer'])!=context.options['tokenizer_sha256']:
            raise ValueError('Native tokenizer identity changed')
        self.framework=make_framework(cfg)
        self.check_first_rgb=context.options.get('check_first_rgb',False)
        for target in (make_framework,core.velocity,core.token_norm,sync,type(self.framework),type(self.framework.policy_model)):
            implementation=inspect.unwrap(target)
            source=Path(inspect.getfile(implementation)).resolve()
            if source not in context.source_files:
                raise ValueError(f'{implementation.__qualname__} source outside manifest: {source}')
        self.load_proof=strict_full_state_load(self.framework,context.checkpoint)
        p=self.framework.policy_model
        self.load_proof.update(stats_R_300_sha256=stats_sha,trajectory_module_l2={
            'traj_in_proj':float(torch.linalg.vector_norm(torch.cat([w.detach().float().flatten() for w in p.traj_in_proj.parameters()]))),
            'traj_out_proj':float(torch.linalg.vector_norm(torch.cat([w.detach().float().flatten() for w in p.traj_out_proj.parameters()]))),
            'traj_time_pos_emb':float(p.traj_time_pos_emb.detach().float().norm())})
        self.framework.to(context.device).eval()
    def predict(self,request,state):
        from .policy import sync
        actions=sync(self.framework,request.starvla_example(),request.seed)
        if getattr(self,'check_first_rgb',False) and request.replan == 0:
            std=[float(np.std(rgb,dtype=np.float64)) for rgb in request.images]
            if min(std)<=1:raise ValueError('Initial RGB is black or constant')
            print('EXP010_FIRST_ACTION',json.dumps(dict(task=request.episode.task,episode=request.episode.episode,
                  rgb_std=std,shape=list(actions.shape),finite=bool(np.isfinite(actions).all()))),flush=True)
        return actions
def create(context):
    return RobotOnlySyncAdapter(context)
