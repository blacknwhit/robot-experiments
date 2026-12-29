"""Launch the two arms separately. A smoke cache can never enter formal training."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from . import ARMS, BATCH, ELEVEN, HERE, ROOT, SEED, SMOKE_STEPS, STEPS, TEN, require
from .plan import read, verify, fingerprint, sha


def code_id():
    paths = [p for d in (ELEVEN,TEN,ROOT/'runtimes/robonly_suffix',ROOT/'runtimes/vlm_traj_v1',
                         ROOT/'runtimes/focalvla/focalvla',ROOT/'runtimes/baseline') for p in d.rglob('*.py')
             if not p.is_relative_to(ROOT/'runtimes/baseline/runtime')]
    paths += [HERE/p for p in ('__init__.py','train.py','worker.py','plan.py','replay.py','images.py','data.py')]
    paths += [ROOT/'configs/baseline.yaml',ROOT/'scripts/common.py',ROOT/'scripts/robot_eval/pi05.py',
              ROOT/'scripts/strict_state_loader.py',ELEVEN/'stats_v1_300.json']
    return fingerprint({p.relative_to(ROOT).as_posix():sha(p) for p in paths})


def validate_cache(cache, smoke):
    plan = verify(cache,deep=True)
    pair = read(cache/'PAIRED.json')
    require(plan['smoke'] == smoke and pair['plan']==fingerprint(plan)
            and pair['episodes']==len(pair['inventory'])==plan['episodes']
            and pair['code']==sha(HERE/'replay.py') and pair['images']==sha(HERE/'images.py'),
            'input seal or mode mismatch')
    require(pair['versions'][1:]==['3.3.1','18.0.0'],'unexpected simulator or codec version')
    from .replay import location
    for j,(idx,size,_) in enumerate(pair['inventory']):
        require(j==idx and location(cache,j).stat().st_size==size,'missing or truncated pair')
    return fingerprint(pair)


def prepare(home, run, cache, arm, world, smoke):
    from experiments.exp011_v1_human300.config import RECIPE, STATS_ID, STATS
    from contract import (resolved_resources, stage_tokenizer, BASE_SHA, NORM_SHA,
                          TOKENIZER_SHA, runtime_tokenizer, write_json)
    import yaml
    require(arm in ARMS and (world in (1,2,4) if smoke else world == 4), 'unexpected topology')
    require(sha(STATS)==STATS_ID, 'reference statistics differ')
    resources = resolved_resources(home)
    for k,v in (('base_checkpoint',BASE_SHA),('norm_stats',NORM_SHA),('tokenizer',TOKENIZER_SHA)):
        require(sha(resources[k])==v,'resource pin: '+k)
    seal = validate_cache(cache,smoke)
    f = yaml.safe_load((ROOT/'configs/baseline.yaml').read_text(encoding='utf-8'))['framework']
    f['pi05'].update(init_checkpoint=resources['base_checkpoint'],
                     assets_dir=str(Path(resources['norm_stats']).parent),
                     openpi_root=str(ROOT/'runtimes/baseline/playground/Code/openpi_robocasa365'),
                     gradient_checkpointing=False)
    c = dict(RECIPE,schema='exp014-pair-v1',run=str(run),run_id=run.name,
             arm='base',codec_arm=arm,smoke=smoke,world=world,accumulation=8//world,
             resources=resources,cache=str(cache),cache_id=seal,base_sha256=BASE_SHA,
             framework_config={'framework':f},stats_sha256=STATS_ID,code_sha256=code_id(),
             policy_python=str(Path(sys.executable).absolute()),seed=SEED,steps=STEPS,
             global_batch=BATCH,smoke_steps=SMOKE_STEPS,rolling_steps=500,keep_rolling=2,
             milestone_steps=STEPS,data_workers=2 if smoke else 4,trajectory_weight=0.)
    require(c['global_batch']==world*c['accumulation']*c['micro_batch']==64,'batch')
    path = run/'config.json'
    if path.exists():
        require(read(path)==c and sha(runtime_tokenizer(run))==TOKENIZER_SHA,'foreign run')
    else:
        run.mkdir(parents=True,exist_ok=True)
        require(not any(run.iterdir()),'non-empty unclaimed run')
        stage_tokenizer(c,run)
        write_json(path,c,exclusive=True)
    return c


def execute(c, cold=False, dry=False):
    from experiments import exp011_v1_human300
    from contract import environment
    require(not cold or c['smoke'],'replay only available in smoke runs')
    env = environment(c)
    env['PYTHONPATH'] = str(ROOT)+os.pathsep+env['PYTHONPATH']
    env.pop('PYTHONOPTIMIZE',None)
    cmd = [sys.executable,'-B','-m','torch.distributed.run','--standalone','--nnodes=1',
           '--nproc_per_node='+str(c['world']),'--module','experiments.exp014_codec_pair.worker',
           '--config',str(Path(c['run'])/'config.json'), '--expect',fingerprint(c)]
    if cold:
        cmd.append('--cold')
    print('EXP014',c['codec_arm'],c['cache_id'],c['world'],c['accumulation'],
          c['smoke_steps'] if c['smoke'] else c['steps'],flush=True)
    if not dry:
        subprocess.run(cmd,env=env,cwd=ROOT,check=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arm',choices=ARMS,required=True)
    ap.add_argument('--home',required=True,type=Path)
    ap.add_argument('--runs',required=True,type=Path)
    ap.add_argument('--cache',required=True,type=Path)
    ap.add_argument('--gpus',type=int,default=4)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--dry-run',action='store_true')
    ap.add_argument('--cold',action='store_true',help='repeat smoke updates 6-10 from the step 5 checkpoint')
    args=ap.parse_args()
    home, root, cache = [p.resolve() for p in (args.home,args.runs,args.cache)]
    for a in (home,cache,ROOT):
        require(not root.is_relative_to(a) and not a.is_relative_to(root),'separate output root required')
    root.mkdir(exist_ok=True,parents=True)
    run = root/(f'pair-{args.arm}-s42'+(f'-smoke{args.gpus}' if args.smoke else ''))
    with (root/(run.name+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        c=prepare(home,run,cache,args.arm,args.gpus,args.smoke)
        execute(c,args.cold,args.dry_run)


if __name__=='__main__':
    main()
