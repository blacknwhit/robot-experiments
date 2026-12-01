"""DDP RobotOnly training. Only committed optimizer steps advance the sample cursor."""
import argparse
import contextlib
import fcntl
import json
import math
import os
from pathlib import Path
import random
import time
import uuid

import pyarrow
import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP

from contract import object_hash,spec,write_json,executable_for_spec,stage_tokenizer
from optim import optimizer_for,prepare_parameters
from rk_checkpoint import barrier,broadcast,load,prune,save,select
from robonly_suffix.policy import make_framework
from robonly_suffix.training import Objective,configure_compute
from robonly_suffix.train_inputs import to_device
from windows import loader
from window_index import ensure_index
from resume_metrics import reconcile_metrics


def learning_rates(iteration,c):
    warm,end=c['warmup_steps'],c['schedule_steps']
    if iteration<warm:return [peak*(iteration+1)/(warm+1) for peak in c['learning_rates']]
    mix=(1+math.cos(math.pi*min((iteration-warm)/(end-warm),1.)))*.5
    return [floor+(peak-floor)*mix for floor,peak in zip(c['min_learning_rates'],c['learning_rates'])]


def export(model,native_dtypes,c,step,fp):
    import yaml
    from safetensors.torch import save_file
    root=Path(c['run'])/'exports';root.mkdir(exist_ok=True)
    dst=root/f'step_{step:07d}'
    if dst.exists():
        proof=json.loads((dst/'COMPLETE.json').read_bytes())
        if proof['config_sha256']!=fp or proof['step']!=step or not {'model.safetensors','inference.yaml','model_spec.json'}<=proof['files'].keys():
            raise ValueError('Previous export identity differs')
        if any((dst/k).stat().st_size!=size for k,size in proof['files'].items()):raise ValueError('Incomplete previous export')
        return
    started=time.perf_counter()
    tmp=root/(dst.name+'.tmp.'+uuid.uuid4().hex);tmp.mkdir()
    payload={k:t.detach().to(device='cpu',dtype=native_dtypes[k],copy=True).contiguous() for k,t in model.state_dict().items()}
    save_file(payload,str(tmp/'model.safetensors'));del payload
    cfg=json.loads(json.dumps(c['framework_config']))
    cfg['framework']['pi05']['init_checkpoint']=None
    (tmp/'inference.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf8')
    stage_tokenizer(c,tmp)
    write_json(tmp/'model_spec.json',spec(c,step,executable_for_spec(c,tmp),dst))
    files={p.relative_to(tmp).as_posix():p.stat().st_size for p in tmp.rglob('*') if p.is_file()}
    write_json(tmp/'COMPLETE.json',dict(files=files,step=step,format_version=2,full_state_keys=len(native_dtypes),
                                      config_sha256=fp,stats_R_300_sha256=c['stats_sha256'],bytes=sum(files.values()),
                                      write_seconds=time.perf_counter()-started))
    os.replace(tmp,dst)


class Interval:
    def __init__(self,device):
        self.device=device
        self.reset()
    def reset(self):
        self.sums=torch.zeros(4,device=self.device,dtype=torch.float64)
        self.steps=0;self.wait=0.;self.wait_max=0.;self.wall=0.
    def finish(self,run,c,rank,world,step,lr,start_time):
        # Materializing the log synchronizes only at a logging boundary.
        torch.cuda.synchronize(self.device)
        self.wall+=time.perf_counter()-start_time
        local=torch.cat((self.sums,self.sums.new_tensor([self.wait,self.wait_max,self.wall,torch.cuda.max_memory_allocated()/2**30,
                                                         torch.cuda.max_memory_reserved()/2**30])))
        slab=local.new_zeros((world,len(local)));slab[rank]=local
        if world>1:dist.all_reduce(slab)
        values=slab.cpu().numpy()
        if rank==0:
            count=self.steps;sec=values[:,6].max()/count
            entry=dict(step=step,next_sample=64*step,lrs=lr,world=world,micro_batch=8,accumulation=c['accumulation'],
                       interval_steps=count,first_step=step-count+1,sec_per_step=sec,samples_per_sec=64/sec,
                       action_mse=values[:,0].sum()/(count*world*c['accumulation']),
                       traj_mse=values[:,1].sum()/values[:,2].sum(),valid_scalars=int(values[:,2].sum()),
                       grad_norm=values[:,3].sum()/(count*world),data_wait_ms=values[:,4].mean()/count,
                       data_wait_ms_max=values[:,5].max(),peak_allocated_gib=values[:,7].max(),peak_reserved_gib=values[:,8].max(),
                       pid=os.getpid())
            with (run/'metrics.jsonl').open('a') as f:f.write(json.dumps(entry,allow_nan=False)+'\n')
            print('UPDATE',json.dumps(entry),flush=True)
        self.reset()


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True,type=Path);p.add_argument('--stop',required=True,type=int)
    p.add_argument('--profile-only',action='store_true');args=p.parse_args()
    c=json.loads(args.config.read_bytes());fp=object_hash(c);run=Path(c['run'])
    local_rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local_rank)
    device=torch.device('cuda',local_rank)
    dist.init_process_group('nccl');rank=dist.get_rank();world=dist.get_world_size()
    if world!=c['world'] or world*8*c['accumulation']!=64:raise ValueError('World/batch mismatch')
    configure_compute(c['cudnn_benchmark'])
    random.seed(c['seed']+rank);np.random.seed(c['seed']+rank);torch.manual_seed(c['seed'])
    ck=run/'checkpoints'
    if rank==0:
        lock=(run/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        claim=run/'CLAIM.json'
        if claim.exists() and json.loads(claim.read_bytes())['config_sha256']!=fp:raise ValueError('Incompatible existing run')
        path,m=select(ck,fp,world,claim.exists())
        if path is not None:reconcile_metrics(run,m['state']['step'])
        index=ensure_index(c)
        if not claim.exists():write_json(claim,dict(config_sha256=fp,world=world,run_id=c['run_id']),exclusive=True)
    else:path=m=index=None
    path,m,index=broadcast((str(path) if path else None,m,str(index)))
    c['window_index']=index
    start=m['state']['step'] if path else 0
    if start>args.stop:raise ValueError('Checkpoint beyond requested stop')
    batches=iter(loader(c,start,args.stop,rank)) if start<args.stop else None
    cfg=OmegaConf.create(c['framework_config'])
    if path:cfg.framework.pi05.init_checkpoint=None
    framework=make_framework(cfg,c['seed'])
    native_dtypes=prepare_parameters(framework)
    vision=framework.policy_model.paligemma_with_expert.paligemma.vision_tower
    if c['gradient_checkpointing']!='off':
        vision.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    framework.to(device)
    obj=Objective(framework,c['gradient_checkpointing']).train()
    wrapped=DDP(obj,device_ids=[local_rank],output_device=local_rank,broadcast_buffers=False,gradient_as_bucket_view=True,
                bucket_cap_mb=64,find_unused_parameters=False)
    opt=optimizer_for(framework,c)
    if path:
        saved=load(Path(path),m,framework,opt,rank)
        if saved['next_sample']!=64*start:raise ValueError('Wrong committed cursor')
    if start and start%c['milestone_steps']==0:
        if rank==0:export(framework,native_dtypes,c,start,fp)
        barrier()
    write_json(run/f'last_start_rank{rank}.json',dict(start=start,next_sample=64*start,rank=rank,world=world,pid=os.getpid(),
               gpu=torch.cuda.get_device_name(),stats=c['stats_sha256'],checkpoint=path,loaded_clean_base=path is None,
               active=sum(p.requires_grad for p in framework.parameters()),state_keys=len(native_dtypes),fp32_trainables=True,
               gc=c['gradient_checkpointing'],profile_only=args.profile_only,tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_benchmark=torch.backends.cudnn.benchmark,
               deterministic=torch.are_deterministic_algorithms_enabled(),attention='flash_attn_varlen_func',optimizer='fused_adamw_2_groups'))
    total_params=[p for p in framework.parameters() if p.requires_grad]
    torch.cuda.reset_peak_memory_stats();interval=Interval(device)
    for iteration in range(start,args.stop):
        step=iteration+1;begin=time.perf_counter()
        chunks=[next(batches) for _ in range(c['accumulation'])]
        wait=(time.perf_counter()-begin)*1000
        interval.wait+=wait;interval.wait_max=max(interval.wait_max,wait)
        # Issue the small pinned masks first so the denominator collective can overlap the forward.
        for batch in chunks:batch['valid']=batch['valid'].to(device,non_blocking=True)
        count=torch.stack([batch['valid'].sum() for batch in chunks]).sum()*12
        den=count.to(torch.float32)
        pending=dist.all_reduce(den,async_op=True) if world>1 else None
        for micro,batch in enumerate(chunks):
            with wrapped.no_sync() if micro+1<len(chunks) else contextlib.nullcontext():
                batch=to_device(batch,device)
                action,num=wrapped(batch,c['seed']+iteration*8192+rank*256+micro)
                if pending is not None:pending.wait();pending=None
                loss=action/len(chunks)+c['trajectory_weight']*world*num/den
                loss.backward()
            interval.sums[0].add_(action.detach());interval.sums[1].add_(num.detach())
        grad=torch.nn.utils.clip_grad_norm_(total_params,1.,error_if_nonfinite=True,foreach=True)
        lrs=learning_rates(iteration,c)
        for group,lr in zip(opt.param_groups,lrs):group['lr']=lr
        opt.step();opt.zero_grad(set_to_none=True)
        interval.sums[2].add_(count);interval.sums[3].add_(grad.detach());interval.steps+=1
        if step<=3 or step%c['log_interval']==0 or step==args.stop:
            interval.finish(run,c,rank,world,step,lrs,begin)
        else:interval.wall+=time.perf_counter()-begin
        if args.profile_only:continue
        state=dict(step=step,next_sample=step*64,lrs=lrs,global_batch=64,schedule_steps=c['schedule_steps'],warmup_steps=c['warmup_steps'])
        milestone=step%c['milestone_steps']==0
        smoke_save=c['mode']=='smoke' and step in (2,args.stop)
        if step==1 or step%c['rolling_steps']==0 or milestone or smoke_save:
            save(ck,framework,opt,state,c,fp,rank,world)
            if rank==0:prune(ck,c)
        if milestone or (smoke_save and step==args.stop and step>=2):
            if rank==0:export(framework,native_dtypes,c,step,fp)
            barrier()
    if rank==0 and args.stop==70000:write_json(run/'FINISHED.json',dict(step=70000,next_sample=4480000,config_sha256=fp,formal=True))
    barrier();dist.destroy_process_group()
    if rank==0:lock.close()

if __name__=='__main__':main()
