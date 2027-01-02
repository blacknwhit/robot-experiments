"""Launch the selected historical trainer with explicit state ownership."""
import argparse, json, os, subprocess, sys
from pathlib import Path
import yaml
from common import ROOT, environment, runtime, POSITION_VARIANTS
from release_contract import verify_release
from pri4r_profiles import expected_global_batch

def training_environment(config):
    variant=config['portable']['variant'];env=environment(variant)
    if variant=='query_fixed' and config['framework']['pi05']['foresight'].get('future_control') in ('sparse','dense'):
        src=Path(config['framework']['pi05']['video_weights']).parent/'vjepa2'
        env['PYTHONPATH'] += os.pathsep + str(src)
    if variant in POSITION_VARIANTS or variant == 'pri4r_paper':env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    resource_home = config['portable'].get('resource_home', Path(config['run_root_dir']).parent)
    env['OPENPI_DATA_HOME']=str(Path(resource_home)/'cache/openpi')
    if config['framework']['pi05'].get('official_precision_mode'):
        env.update(ACCELERATE_USE_DEEPSPEED='false', ACCELERATE_USE_FSDP='false',
                   ACCELERATE_MIXED_PRECISION='no')
    return env

def launch_configuration(c, config_path, control):
    """Keep official mixed parameter dtypes out of DeepSpeed's blanket cast."""
    n=c['portable']['world_size'];v=c['portable']['variant']
    micro=c['datasets']['vla_data']['per_device_batch_size']
    acc=c['trainer']['gradient_accumulation_steps'];batch=expected_global_batch(c)
    if micro*n*acc!=batch:raise ValueError('Global batch mismatch')
    if c['framework']['pi05'].get('official_precision_mode'):
        if c['trainer'].get('optimizer_offload_cpu'):
            raise ValueError('Native OpenPI AdamW does not support DeepSpeed CPU offload')
        # torchrun also supplies RANK/WORLD_SIZE for the single-GPU bounded gate.
        cmd=[sys.executable,'-m','torch.distributed.run','--standalone','--nnodes=1',
             '--nproc_per_node',str(n),str(ROOT/'scripts/train_entry.py'),
             '--config',str(Path(config_path).resolve())]
        return cmd, {'backend':'native_ddp','mixed_precision':'no','world':n}, None
    ds={'fp16':{'enabled':False},'bf16':{'enabled':True},'train_micro_batch_size_per_gpu':micro,'train_batch_size':batch,
        'gradient_accumulation_steps':acc,'zero_optimization':{'stage':2,'allgather_partitions':True,'allgather_bucket_size':500000000,
        'reduce_scatter':True,'reduce_bucket_size':500000000,'overlap_comm':True,'contiguous_gradients':True,'cpu_offload':False},'gradient_clipping':1.0,'steps_per_print':10}
    if c['trainer'].get('optimizer_offload_cpu',False):
        if v!='pri4r_paper' or n!=1 or not c['portable'].get('smoke'):
            raise ValueError('CPU optimizer offload is scoped to bounded one-GPU Pri4R validation')
        ds['zero_optimization'].pop('cpu_offload')
        ds['zero_optimization']['offload_optimizer']={'device':'cpu','pin_memory':True}
        ds['zero_force_ds_cpu_optimizer']=False
    ac={'compute_environment':'LOCAL_MACHINE','distributed_type':'DEEPSPEED','num_machines':1,'num_processes':n,
        'deepspeed_config':{'deepspeed_config_file':str(control/'deepspeed.json'),'deepspeed_multinode_launcher':'standard','zero3_init_flag':False}}
    cmd=[sys.executable,'-m','accelerate.commands.launch','--config_file',str(control/'accelerate.yaml'),
         str(ROOT/'scripts/train_entry.py'),'--config',str(Path(config_path).resolve())]
    return cmd, ac, ds

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--resume',action='store_true');p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();c=yaml.safe_load(a.config.read_text());v=c['portable']['variant'];n=c['portable']['world_size']
    verify_release(c)
    if v=='pri4r_paper':
        from pri4r_contract import validate_recipe
        validate_recipe(c)
    run=Path(c['run_root_dir'])/c['run_id'];env=training_environment(c)
    batch = expected_global_batch(c)
    acc = c['trainer']['gradient_accumulation_steps']
    micro = c['datasets']['vla_data']['per_device_batch_size']
    if micro*n*acc != batch:raise ValueError('Global batch mismatch')
    control=run.parent/'.launch'/c['run_id'];ds_path=control/'deepspeed.json';acc_path=control/'accelerate.yaml'
    cmd,accelerator_config,ds=launch_configuration(c,a.config,control)
    if a.resume:cmd+=['--resume']
    print(json.dumps({'command':cmd,'run':str(run),'world':n,'micro_batch':micro,'global_batch':batch,'accumulation':acc,'resume':a.resume,
        'training_profile':c['portable'].get('training_profile'),'max_train_steps':c['trainer']['max_train_steps'],
        'stop_after_steps':c['trainer']['stop_after_steps'],'cosine_decay_steps':c['trainer']['max_train_steps'],
        'save_interval':c['trainer']['save_interval'],'ema_device':c['trainer'].get('ema_device'),
        'gradient_checkpointing':c['framework']['pi05'].get('gradient_checkpointing'),
        'checkpoint_fusion':c['framework']['pi05'].get('point_track',{}).get('checkpoint_fusion')},indent=2))
    if a.dry_run:return
    control.mkdir(parents=True,exist_ok=True)
    if ds is not None:ds_path.write_text(json.dumps(ds,indent=2))
    acc_path.write_text(yaml.safe_dump(accelerator_config))
    # This process retains the lock while torchrun and every worker are alive.
    import fcntl
    with (control/'writer.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        subprocess.run(cmd,cwd=runtime(v),env=env,check=True)
if __name__=='__main__':main()
