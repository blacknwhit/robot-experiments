"""Single configuration entry for training and cold resume."""
import argparse,json,os,subprocess,sys
from pathlib import Path
from contract import ROOT,verify_config,environment
def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--stop',type=int)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--profile-only',action='store_true')
    a=p.parse_args();c=json.loads(a.config.read_bytes());stop=a.stop if a.stop is not None else c['steps']
    if c['mode']=='formal' and stop!=70000:raise ValueError('formal ends at 70000')
    if c['mode']=='smoke' and not 1<=stop<=20:raise ValueError('smoke requires --stop 1..20')
    if a.profile_only and (c['mode']!='smoke' or stop not in (3,12)):
        raise ValueError('Profile-only mode supports three-step GC and twelve-step throughput smoke runs')
    verify_config(c)
    cmd=[sys.executable,'-m','torch.distributed.run','--standalone','--nnodes=1',f"--nproc_per_node={c['world']}",
         str(Path(__file__).with_name('worker.py')),'--config',str(a.config.resolve()),'--stop',str(stop)]
    if a.profile_only:cmd.append('--profile-only')
    print(json.dumps(dict(mode=c['mode'], world=c['world'], micro_batch=c['micro_batch'],
                          accumulation=c['accumulation'], global_batch=c['global_batch'],
                          data_workers_per_rank=c['data_workers'], data_workers_total=c['world']*c['data_workers'],
                          prefetch_factor=c['prefetch_factor'], gradient_checkpointing=c['gradient_checkpointing'],
                          stop=stop, command=cmd)),flush=True)
    if a.dry_run:return
    import fcntl
    with (Path(c['run'])/'writer.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        subprocess.run(cmd,cwd=ROOT,env=environment(c),check=True,pass_fds=(f.fileno(),))
if __name__=='__main__':main()
