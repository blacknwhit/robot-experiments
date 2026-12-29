"""Audit input equality, training identities, exports and determinism without publishing data."""
import argparse
import json
import hashlib
from pathlib import Path
import statistics
import sys
import numpy as np

from . import ARMS, STEPS, SMOKE_STEPS, BATCH, require
from .data import Paired
from .plan import read, fingerprint, verify, sha


def inputs(root):
    from .train import validate_cache
    plan = verify(root)
    validate_cache(root,plan['smoke'])
    n = plan['steps']*BATCH
    idx = range(n) if plan['smoke'] else np.linspace(0,n-1,256,dtype=int)
    left,right = [Paired(root,k) for k in ARMS]
    errors = []
    labels = hashlib.sha256()
    for i in idx:
        a,b = left[i],right[i]
        require(a['index']==b['index']==i, 'wrong slot')
        x,y = a['example'],b['example']
        for k in ('state','action','lang','robot_tag'):
            require(np.array_equal(x[k],y[k]),'unpaired '+k)
            labels.update(x[k].tobytes() if isinstance(x[k],np.ndarray) else x[k].encode())
        for p,q in zip(x['image'],y['image']):
            require(p.shape==q.shape==(256,256,3) and p.dtype==q.dtype==np.uint8, 'camera shape')
            errors.append(np.mean((p.astype('f4')-q)**2).item())
    require(np.isfinite(errors).all() and min(errors)>0,'unchanged or invalid image')
    return dict(sampled_slots=len(idx),camera_pairs=len(errors),rgb_mse=statistics.mean(errors),
                shared_targets=labels.hexdigest(),max_state_action_difference=0)


def summary(runs, gpus, smoke):
    from experiments.exp011_v1_human300.check import state_hashes, audit
    from .train import code_id, validate_cache
    from rk_checkpoint import inspect_checkpoint
    results = {}
    reference = None
    driver = None
    for arm in ARMS:
        d=runs/(f'pair-{arm}-s42'+(f'-smoke{gpus}' if smoke else ''))
        c=read(d/'config.json')
        require(c['codec_arm']==arm and c['smoke']==smoke and c['world']==gpus
                and c['code_sha256']==code_id() and Path(c['run'])==d, 'scope mismatch')
        same = {k:v for k,v in c.items() if k not in ('codec_arm','run','run_id')}
        if reference is None:
            reference=same
            require(validate_cache(Path(c['cache']),smoke)==c['cache_id'],'bad pair seal')
        require(same==reference,'training condition changed beyond images')
        probe=read(d/'INITIAL.json')
        if driver is None:
            driver=probe
        require(probe==driver,'same-input zero-update prediction mismatch')
        info, history = audit(d,c)
        result={k:info[k] for k in ('native_signature_keys','model_spec_checked','checkpoint_bytes',
                                   'peak_allocated_gib','median_logged_step_s','action_first_last')}
        step=SMOKE_STEPS if smoke else STEPS
        initial = [read(d/f'last_start_rank{i}.json') for i in range(gpus)]
        result.update(step=step,cursor=step*BATCH,devices=sorted({s['gpu']for s in initial}))
        if smoke:
            t=d/'replayed'
            fp=fingerprint(c)
            require(read(t/'FINISHED.json')==read(d/'FINISHED.json'),'replay incomplete')
            actual=[json.loads(z)for z in (t/'metrics.jsonl').read_text().splitlines()]
            require([r['step'] for r in actual]==list(range(6,11)),'replayed steps')
            for j in range(gpus):
                s=read(t/f'last_start_rank{j}.json')
                require(s['step']==5 and s['next_sample']==320 and initial[j]['step']==0
                        and s['pid']!=initial[j]['pid'],'cold replay not proven')
            for a,b in zip(history[5:],actual):
                require(all(a[k]==b[k] for k in ['next_sample','lrs','grad_norm','action_loss','trajectory_loss']),
                        'step mismatch on restart')
            sub='checkpoints/step_0000010'
            inspect_checkpoint(t/sub,fp,gpus)
            original=state_hashes(d/sub)
            require(original==state_hashes(t/sub),'cold state mismatch')
            result.update(restored_step=5,equal_leaves=len(original),equal_updates=[6,7,8,9,10])
        results[arm]=result
    return dict(accepted=True,smoke=smoke,zero_update_equal=True,
                same_input_probe=driver,cache_id=reference['cache_id'],code=reference['code_sha256'],
                results=results)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs',type=Path)
    ap.add_argument('--cache',type=Path)
    ap.add_argument('--inputs-only',action='store_true')
    ap.add_argument('--gpus',type=int,default=4)
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    if args.inputs_only:
        require(args.cache is not None,'pass --cache')
        print('INPUT_OK',json.dumps(inputs(args.cache.resolve()),sort_keys=True))
    else:
        require(args.runs is not None,'pass --runs')
        from experiments import exp011_v1_human300
        from contract import environment
        import os,subprocess
        from . import ROOT
        if os.environ.get('PAIR_AUDIT_CHILD')!='1':
            runs=args.runs.resolve()
            c=read(runs/('pair-U-s42'+(f'-smoke{args.gpus}'if args.smoke else ''))/'config.json')
            env=environment(c)
            env['PYTHONPATH']=str(ROOT)+os.pathsep+env['PYTHONPATH']
            env['PAIR_AUDIT_CHILD']='1'
            subprocess.run([sys.executable,'-B','-m','experiments.exp014_codec_pair.audit',
                            '--runs',str(runs),'--gpus',str(args.gpus)]+(['--smoke'] if args.smoke else []),
                           env=env,cwd=ROOT,check=True)
        else:
            print('PAIR_REPORT',json.dumps(summary(args.runs.resolve(),args.gpus,args.smoke),sort_keys=True))


if __name__=='__main__':
    main()
