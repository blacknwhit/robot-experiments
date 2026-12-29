"""Paired action-only updates. No alternate training inputs or auxiliary branch."""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import fcntl
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import pyarrow  # before importing the native policy
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP

from . import require, BATCH, STEPS, SMOKE_STEPS
from .plan import fingerprint, read
from .train import code_id
from .data import Paired, loader, micro_seed
from experiments.exp011_v1_human300.data import Collate
from experiments.exp011_v1_human300.worker import export
from contract import write_json
from worker import learning_rates
from resume_metrics import reconcile_metrics
from rk_checkpoint import barrier, broadcast, load, prune, save, select, inspect_checkpoint, leaf_hash
from robonly_suffix.train_inputs import to_device
from robonly_suffix.training import configure_compute
from vlm_traj_v1.training import Objective, make_framework, prepare_parameters


def initial_probe(c, objective, device):
    """A fixed, read-only pre-update batch for checking both launches on the same input."""
    sample = Paired(c['cache'],'U')
    batch = Collate(c)([sample[i] for i in range(8)])
    # Record the native prediction (not a lossy scalar) and the common input.
    with torch.no_grad():
        pred, traj, _ = objective.predict(to_device(batch, device), c['seed'])
    require(traj is None and torch.isfinite(pred).all().item(), 'invalid initial prediction')
    return dict(inputs=leaf_hash(batch['inputs']), predicted=leaf_hash(pred),
                probe_seed=c['seed'], shape=list(pred.shape))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',type=Path,required=True)
    ap.add_argument('--expect',required=True)
    ap.add_argument('--cold',action='store_true')
    a = ap.parse_args()
    c = read(a.config)
    run = Path(c['run'])
    fp = fingerprint(c)
    require(a.expect == fp and c['code_sha256']==code_id() and c['arm']=='base'
            and c['trajectory_weight']==0 and c['steps']==STEPS
            and c['micro_batch']==8 and c['global_batch']==BATCH,'training configuration')
    smoke = c['smoke']
    stop = SMOKE_STEPS if smoke else STEPS
    require(not a.cold or smoke, 'cold replay is diagnostic only')
    out = run/'replayed' if a.cold else run
    device = torch.device('cuda',int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group('nccl',timeout=timedelta(minutes=30),device_id=device)
    rank,world = dist.get_rank(),dist.get_world_size()
    require(world==c['world']==torch.cuda.device_count()
            and world*c['accumulation']==8,'DDP or GPU count')
    # Use the very same compute settings in smoke and formal jobs. Avoid separate
    # cuDNN autotuning decisions in the two independent processes.
    configure_compute(benchmark=False)
    random.seed(c['seed']+rank)
    np.random.seed(c['seed']+rank)
    torch.manual_seed(c['seed'])
    path = marker = None
    if rank == 0:
        lock = (run/'worker.lock').open('a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.cold:
            require(read(run/'FINISHED.json')['config_sha256']==fp,'continuous smoke is not sealed')
            path = run/'checkpoints/step_0000005'
            marker = inspect_checkpoint(path,fp,world)
            out.mkdir(exist_ok=False)
        else:
            claim = run/'CLAIM.json'
            if claim.exists():
                require(read(claim)['config_sha256']==fp,'foreign run')
            path,marker = select(run/'checkpoints',fp,world,claim.exists())
            if path:
                reconcile_metrics(run,marker['state']['step'])
            if not claim.exists():
                write_json(claim,dict(config_sha256=fp),exclusive=True)
    path,marker = broadcast((path,marker))
    start = marker['state']['step'] if path else 0
    require(0<=start<=stop,'wrong cursor')
    batches = iter(loader(c,start,stop,rank)) if start<stop else None
    cfg = OmegaConf.create(c['framework_config'])
    if path:
        cfg.framework.pi05.init_checkpoint = None
    model = make_framework(cfg,False,c['seed'])
    native = prepare_parameters(model,False)
    vision = model.policy_model.paligemma_with_expert.paligemma.vision_tower
    vision.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    require(len(native)==813 and len(params)==805,'unexpected parameter inventory')
    obj = Objective(model,False).train()
    wrapped = DDP(obj,device_ids=[device.index],broadcast_buffers=False,
                  gradient_as_bucket_view=True,bucket_cap_mb=64,find_unused_parameters=False)
    opt = torch.optim.AdamW(params,lr=c['learning_rates'][0],betas=tuple(c['betas']),
                            eps=c['eps'],weight_decay=c['weight_decay'],fused=True)
    if path:
        saved = load(path,marker,model,opt,rank)
        require(saved['next_sample']==start*BATCH and saved['lrs']==learning_rates(start-1,c),
                'wrong optimizer cursor')
    elif rank == 0:
        write_json(out/'INITIAL.json',initial_probe(c,obj,device))
    write_json(out/f'last_start_rank{rank}.json',dict(step=start,next_sample=start*BATCH,
               pid=os.getpid(),world=world,gpu=torch.cuda.get_device_name(device)))
    if rank == 0:
        print('READY',c['codec_arm'],world,start,'resume' if path else 'fresh',flush=True)
        if start==stop and not a.cold:
            export(model,native,c,stop,fp)
    barrier()
    torch.cuda.reset_peak_memory_stats()
    first = start+1
    tick = time.monotonic()
    for it in range(start,stop):
        step = it+1
        begin = time.monotonic()
        chunks = [next(batches) for _ in range(c['accumulation'])]
        first_idx = it*BATCH+rank*(BATCH//world)
        require(torch.cat([b['index'] for b in chunks]).tolist()==list(range(first_idx,first_idx+BATCH//world)),
                'slot counter mismatch')
        log = smoke or step<=start+3 or step%50==0 or step==stop
        if log:
            metric = torch.zeros((),device=device)
        for micro,batch in enumerate(chunks):
            with wrapped.no_sync() if micro+1<len(chunks) else nullcontext():
                loss,aux = wrapped(to_device(batch,device),micro_seed(it,rank,micro,world))
                require(aux is None, 'auxiliary route enabled')
                (loss/len(chunks)).backward()
                if log:
                    metric += loss.detach()/len(chunks)
        norm = torch.nn.utils.clip_grad_norm_(params,c['clip_grad_norm'],error_if_nonfinite=True,foreach=True)
        lr = learning_rates(it,c)
        opt.param_groups[0]['lr'] = lr[0]
        opt.step()
        opt.zero_grad(set_to_none=True)
        if log:
            dist.all_reduce(metric)
            if rank==0:
                loss_value = metric.item()/world
                require(math.isfinite(loss_value),'nonfinite action loss')
                record = dict(step=step,first_step=first,interval_steps=step-first+1,
                              next_sample=step*BATCH,lrs=lr,action_loss=loss_value,trajectory_loss=None,
                              grad_norm=norm.item(),sec_per_step=time.monotonic()-begin,
                              interval_wall_s=time.monotonic()-tick,
                              peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                              peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
                with (out/'metrics.jsonl').open('a') as f:
                    f.write(json.dumps(record,allow_nan=False)+'\n')
                print('UPDATE',step,record['next_sample'],loss_value,round(record['sec_per_step'],3),flush=True)
            first,tick = step+1,time.monotonic()
        if step==stop or (smoke and step==5) or (not smoke and (step==1 or step%c['rolling_steps']==0)):
            state = dict(step=step,next_sample=step*BATCH,lrs=lr,global_batch=BATCH,
                         schedule_steps=c['schedule_steps'],warmup_steps=c['warmup_steps'])
            save(out/'checkpoints',model,opt,state,c,fp,rank,world)
            if rank==0:
                if not smoke:
                    prune(out/'checkpoints',c)
                if step==stop and not a.cold:
                    export(model,native,c,step,fp)
            barrier()
    if rank==0:
        write_json(out/'FINISHED.json',dict(arm='base',step=stop,next_sample=stop*BATCH,config_sha256=fp))
    barrier()
    dist.destroy_process_group()
    if rank==0:
        lock.close()


if __name__=='__main__':
    main()
