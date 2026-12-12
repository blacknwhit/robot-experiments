"""Train Base-300 or V1-300 with the EXP-010 full-state commit protocol."""
import argparse
from contextlib import nullcontext
import fcntl
import json
import os
from pathlib import Path
import random
import time
import uuid

import numpy as np
import pyarrow
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel

from .config import model_spec, verify
from .data import loader
from window_index import ensure_index
from scope import object_hash
from contract import executable_for_spec, stage_tokenizer, write_json
from resume_metrics import reconcile_metrics
from rk_checkpoint import barrier, broadcast, load, prune, save, select
from worker import learning_rates
from robonly_suffix.train_inputs import to_device
from robonly_suffix.training import configure_compute
from vlm_traj_v1.training import Objective, make_framework, prepare_parameters


def export(framework, native_dtypes, c, step, fingerprint):
    import yaml
    from safetensors.torch import save_file
    root = Path(c['run'])/'exports'
    root.mkdir(exist_ok=True)
    out = root/f'step_{step:07d}'
    if out.exists():
        old = json.loads((out/'COMPLETE.json').read_bytes())
        if old['config_sha256']!=fingerprint or any((out/k).stat().st_size!=v for k,v in old['files'].items()):
            raise ValueError('Incomplete or incompatible export')
        return out
    temp = root/(out.name+'.tmp.'+uuid.uuid4().hex)
    temp.mkdir()
    payload = {k:v.detach().to(device='cpu',dtype=native_dtypes[k],copy=True).contiguous()
               for k,v in framework.state_dict().items() if k in native_dtypes}
    if payload.keys()!=native_dtypes.keys() or len(payload)!=813:
        raise ValueError('Invalid native export')
    save_file(payload,str(temp/'model.safetensors'))
    del payload
    cfg = json.loads(json.dumps(c['framework_config']))
    cfg['framework']['pi05']['init_checkpoint'] = None
    (temp/'inference.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False),encoding='utf8')
    stage_tokenizer(c,temp)
    write_json(temp/'model_spec.json',model_spec(c,step,executable_for_spec(c,temp),out))
    files = {p.relative_to(temp).as_posix():p.stat().st_size for p in temp.rglob('*') if p.is_file()}
    write_json(temp/'COMPLETE.json',dict(config_sha256=fingerprint,step=step,cursor=step*64,files=files,
                                        full_state_keys=len(native_dtypes),factory='robot_eval.pi05:create'))
    os.replace(temp,out)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--stop',type=int,required=True)
    a = p.parse_args()
    c = json.loads(a.config.read_bytes())
    verify(c)
    if a.stop != (c['smoke_steps'] if c['smoke'] else c['steps']):
        raise ValueError('Wrong selected stop')
    fingerprint = object_hash(c)
    run = Path(c['run'])
    use_traj = c['arm']=='v1'
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda',local_rank)
    from datetime import timedelta
    dist.init_process_group('nccl',timeout=timedelta(minutes=40))
    rank, world = dist.get_rank(), dist.get_world_size()
    if 'H100' not in torch.cuda.get_device_name(device):
        raise ValueError('EXP-011 training requires H100')
    if world!=c['world'] or world*8*c['accumulation']!=64:
        raise ValueError('Unexpected DDP topology')
    configure_compute(not c['smoke'])
    random.seed(c['seed']+rank)
    np.random.seed(c['seed']+rank)
    torch.manual_seed(c['seed'])
    ck = run/'checkpoints'
    if rank==0:
        lock = (run/'worker.lock').open('a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        claim = run/'CLAIM.json'
        if claim.exists() and json.loads(claim.read_bytes())['config_sha256']!=fingerprint:
            raise ValueError('Incompatible run')
        path, manifest = select(ck,fingerprint,world,claim.exists())
        if path:
            reconcile_metrics(run,manifest['state']['step'])
        index = ensure_index(c)
        receipt = json.loads((index/'COMPLETE.json').read_bytes())
        if (receipt['episodes'],receipt['frames'],receipt['rows_sha256']) != (30000,27815381,c['rows_sha256']):
            raise ValueError('Window index identity differs')
        if not claim.exists():
            write_json(claim,dict(config_sha256=fingerprint,world=world,run_id=c['run_id']),exclusive=True)
    else:
        path=manifest=index=None
    path, manifest, index = broadcast((str(path) if path else None,manifest,str(index)))
    c['window_index'] = index
    start = manifest['state']['step'] if path else 0
    if start>a.stop:
        raise ValueError('Resume is after selected stop')
    batches = iter(loader(c,start,a.stop,rank)) if start<a.stop else None
    cfg = OmegaConf.create(c['framework_config'])
    if path:
        cfg.framework.pi05.init_checkpoint = None
    model = make_framework(cfg,use_traj,c['seed'])
    native_dtypes = prepare_parameters(model,use_traj)
    vision = model.policy_model.paligemma_with_expert.paligemma.vision_tower
    vision.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    wrapped = DistributedDataParallel(Objective(model,use_traj).train(),device_ids=[local_rank],broadcast_buffers=False,
                                      gradient_as_bucket_view=True,bucket_cap_mb=64,find_unused_parameters=False)
    opt = torch.optim.AdamW(trainable,lr=c['learning_rates'][0],betas=tuple(c['betas']),eps=c['eps'],
                            weight_decay=c['weight_decay'],fused=True)
    if path:
        restored = load(Path(path),manifest,model,opt,rank)
        if restored['next_sample']!=start*64 or restored['lrs']!=learning_rates(start-1,c):
            raise ValueError('Optimizer/cursor differs after resume')
    if rank==0:
        print('READY',json.dumps(dict(start=start,cursor=start*64,world=world,arm=c['arm'],
            gpu=torch.cuda.get_device_name(device),native_keys=len(native_dtypes),
            model_keys=len(model.state_dict()),optimizer_parameters=len(trainable))),flush=True)
    if rank==0 and start and (start%c['milestone_steps']==0 or c['smoke'] and start==a.stop):
        export(model,native_dtypes,c,start,fingerprint)
    barrier()
    write_json(run/f'last_start_rank{rank}.json',dict(step=start,next_sample=start*64,checkpoint=path,pid=os.getpid(),
                                                     gpu=torch.cuda.get_device_name(),active_parameters=len(trainable)))
    torch.cuda.reset_peak_memory_stats()
    first_log_step = start+1
    for iteration in range(start,a.stop):
        step = iteration+1
        begin = time.perf_counter()
        chunks = [next(batches) for _ in range(c['accumulation'])]
        nonblocking = None
        if use_traj:
            for batch in chunks:
                batch['valid'] = batch['valid'].to(device,non_blocking=True)
            valid = sum(batch['valid'].sum() for batch in chunks).float()
            nonblocking = dist.all_reduce(valid,async_op=True)
        metrics = torch.zeros(2,device=device)
        if c['smoke'] or step==start+1:
            slots=torch.cat([b['index'] for b in chunks]).tolist()
            first=iteration*64+rank*(64//world)
            if slots!=list(range(first,first+64//world)):
                raise ValueError('Sampler cursor mismatch')
        for micro,batch in enumerate(chunks):
            with wrapped.no_sync() if micro+1<len(chunks) else nullcontext():
                action, numerator = wrapped(to_device(batch,device),c['seed']+iteration*8192+rank*256+micro)
                loss = action/len(chunks)
                if use_traj:
                    if nonblocking is not None:
                        nonblocking.wait()
                        nonblocking = None
                    # DDP averages rank gradients. Undo that average only for
                    # the globally normalized sum of valid trajectory elements.
                    loss = loss+c['trajectory_weight']*min(1.,step/c['trajectory_ramp'])*world*numerator/valid
                    metrics[1] += numerator.detach()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Nonfinite objective at step {step}')
                loss.backward()
                metrics[0] += action.detach()/len(chunks)
        grad = torch.nn.utils.clip_grad_norm_(trainable,c['clip_grad_norm'],error_if_nonfinite=True,foreach=True)
        lrs = learning_rates(iteration,c)
        opt.param_groups[0]['lr'] = lrs[0]
        opt.step()
        opt.zero_grad(set_to_none=True)
        if c['smoke'] or step<=start+3 or step%50==0 or step==a.stop:
            dist.all_reduce(metrics)
            if rank==0:
                action_loss, traj_sum = metrics.tolist()
                entry = dict(step=step,next_sample=step*64,first_step=first_log_step,interval_steps=step-first_log_step+1,
                             action_loss=action_loss/world,
                             trajectory_loss=traj_sum/float(valid) if use_traj else None,grad_norm=float(grad),
                             lrs=lrs,sec_per_step=time.perf_counter()-begin,pid=os.getpid(),
                             peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                             peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
                with (run/'metrics.jsonl').open('a') as log:
                    log.write(json.dumps(entry,allow_nan=False)+'\n')
                print('UPDATE',json.dumps(entry,allow_nan=False),flush=True)
            first_log_step = step+1
        milestone = step % c['milestone_steps']==0
        smoke_checkpoint = c['smoke'] and step in (a.stop//2,a.stop)
        if (step==1 and not c['smoke']) or step%c['rolling_steps']==0 or milestone or smoke_checkpoint:
            state = dict(step=step,next_sample=step*64,lrs=lrs,global_batch=64,schedule_steps=c['schedule_steps'],
                         warmup_steps=c['warmup_steps'])
            save(ck,model,opt,state,c,fingerprint,rank,world)
            if rank==0:
                prune(ck,c)
        if rank==0 and (milestone or c['smoke'] and step==a.stop):
            export(model,native_dtypes,c,step,fingerprint)
        if milestone or c['smoke'] and step==a.stop:
            barrier()
    if rank==0:
        write_json(run/'FINISHED.json',dict(step=a.stop,next_sample=a.stop*64,config_sha256=fingerprint,arm=c['arm']))
    barrier()
    dist.destroy_process_group()
    if rank==0:
        lock.close()


if __name__=='__main__':
    main()
