"""Bounded single-H100 acceptance. All writes go under an exclusively acquired scratch directory."""
import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from contract import EXP, ROOT, write_json
from prepare import configure
from scope import sha


def read_json(path):
    return json.loads(path.read_bytes())


def remove_owned(path,root):
    if path.is_symlink() or not path.is_dir() or path.resolve()==root or not path.resolve().is_relative_to(root):
        raise ValueError('Unexpected engineering scratch directory '+str(path))
    shutil.rmtree(path)


def step(root,num):
    return root/'checkpoints'/f'step_{num:07d}'


def stats(run,after=2):
    rows=[json.loads(s) for s in (run/'metrics.jsonl').read_bytes().splitlines()]
    cursor=0
    for row in rows:
        if row['first_step']!=cursor+1 or row['step']-cursor!=row['interval_steps']:
            raise ValueError('Missing logging interval')
        cursor=row['step']
    v=[row for row in rows if row['first_step']>after]
    assert v and all(np.isfinite([r['grad_norm'],r['traj_mse'],r['action_mse']]).all() for r in rows)
    steps=sum(r['interval_steps'] for r in v)
    duration=sum(r['sec_per_step']*r['interval_steps'] for r in v)
    return dict(steps=list(range(after+1,cursor+1)),sec_per_step=duration/steps,samples_per_sec=64*steps/duration,
                data_wait_ms_mean=sum(r['data_wait_ms']*r['interval_steps'] for r in v)/steps,
                data_wait_ms_max=max(r['data_wait_ms_max'] for r in v),allocated_gib=max(r['peak_allocated_gib'] for r in rows),
                reserved_gib=max(r['peak_reserved_gib'] for r in rows),
                first_action_mse=rows[0]['action_mse'],last_action_mse=rows[-1]['action_mse'],
                last_traj_mse=rows[-1]['traj_mse'],last_grad_norm=rows[-1]['grad_norm'])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--home',required=True,type=Path)
    ap.add_argument('--run-root',required=True,type=Path)
    ap.add_argument('--resources',type=Path)
    ap.add_argument('--sim-python',required=True,type=Path)
    ap.add_argument('--egl-device-id',type=int,default=0,
                    help='Index in the simulator EGL provider. The policy always uses the single CUDA device.')
    ap.add_argument('--port-base',type=int,default=19240)
    ap.add_argument('--profile-receipt',type=Path,help='Reuse a matching, already measured three-way H100 profile')
    ap.add_argument('--profile-sha256',help='Digest of the explicitly reused profile')
    ap.add_argument('--parity-receipt',type=Path,help='Reuse same-code real B8 comparison')
    ap.add_argument('--parity-sha256')
    ap.add_argument('--measurement-repo',type=Path,help='Verify the pinned R3 checkout for scoped math and GC receipt reuse')
    a=ap.parse_args()
    if a.measurement_repo and not (a.parity_receipt and a.profile_receipt):
        ap.error('--measurement-repo requires both existing measurement receipts')
    h=a.home.resolve();root=a.run_root.resolve()
    if root.is_relative_to(h) or h.is_relative_to(root):raise ValueError('Separate resources and scratch required')
    root.mkdir(exist_ok=False,parents=True)
    proof=root/'evidence';proof.mkdir()
    def execute(argv,label,check=True):
        with (proof/(label+'.log')).open('xb') as f:
            code=subprocess.run([sys.executable,'-u',*map(str,argv)],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT).returncode
        if check and code:raise RuntimeError(f'{label} exited {code}; see its log')
        return code
    def train(config,stop,label,check=True):
        argv=[EXP/'run.py','--config',config,'--stop',str(stop)]
        return execute(argv,label,check)
    def config(tag,checkpointing):
        return configure(h,root,tag,1,'smoke',a.resources,checkpointing)

    from contract import environment
    validation_config=config('reference','full')
    frozen=read_json(validation_config)
    compare_identity=dict(code=frozen['code_sha256'],stats=frozen['stats_sha256'],global_batch=64,micro_batch=8,
                          seed=frozen['seed'],schedule=frozen['schedule_steps'],gpu_count=1)
    measurement_source=None
    receipt_identity=compare_identity
    if a.measurement_repo:
        from acceptance_provenance import verify_measurement_source
        from contract import code_hash
        measurement_source=verify_measurement_source(a.measurement_repo,ROOT,compare_identity['code'],code_hash())
        receipt_identity=dict(compare_identity,code=measurement_source['measured_code'])
    if a.parity_receipt:
        if sha(a.parity_receipt)!=a.parity_sha256:raise ValueError('Parity receipt digest mismatch')
        parity=read_json(a.parity_receipt)
        if parity.get('identity')!=receipt_identity or not parity['accepted']:raise ValueError('Incompatible math receipt')
    else:
        comparison=root/'paired-gradients'
        for phase in ('eager','flash'):
            with (proof/('math-'+phase+'.log')).open('xb') as log:
                subprocess.run([sys.executable,EXP/'flash_parity.py',phase,'--config',validation_config,'--work',comparison],
                               cwd=ROOT,env=environment(frozen),stdout=log,stderr=subprocess.STDOUT,check=True)
        parity=dict(read_json(comparison/'flash.json'),identity=compare_identity)
    write_json(proof/'math.json',parity)
    if a.profile_receipt:
        if sha(a.profile_receipt)!=a.profile_sha256:raise ValueError('GC receipt digest mismatch')
        prof=read_json(a.profile_receipt)
        if prof['identity']!=receipt_identity or set(prof['profiles'])!={'off','vision','full'}:raise ValueError('Incompatible GC receipt')
        profiles=prof['profiles']
    else:
        profiles={}
        for mode in ('off','vision','full'):
            name='gc-'+mode
            cfg=config(name,mode)
            rc=execute([EXP/'run.py','--config',cfg,'--stop','3','--profile-only'],name,False)
            if rc:
                log=(proof/(name+'.log')).read_text(errors='replace')
                if not any(x in log.lower() for x in ('out of memory','outofmemoryerror')):raise RuntimeError(f'{name} failed; see original log')
                profiles[mode]=dict(cuda_oom=True)
            else:profiles[mode]=stats(cfg.parent,1)
            remove_owned(cfg.parent,root)
    gc_enabled=min((k for k,v in profiles.items() if 'sec_per_step' in v),key=lambda k:profiles[k]['sec_per_step'])
    write_json(proof/'profile.json',dict(profiles=profiles,gradient_checkpointing=gc_enabled,identity=receipt_identity))
    if measurement_source:
        measurement_source['trace']['receipt_sha256']={'parity':a.parity_sha256,'profile':a.profile_sha256}
        write_json(proof/'measurement_source.json',measurement_source)
    benchmark=config('benchmark',gc_enabled)
    execute([EXP/'run.py','--config',benchmark,'--stop','12','--profile-only'],'benchmark')
    continuous=stats(benchmark.parent)
    benchmark_start=read_json(benchmark.parent/'last_start_rank0.json')
    assert benchmark_start['profile_only'] and not (benchmark.parent/'checkpoints').exists()
    write_json(proof/'throughput.json',continuous)
    cfg=config('control',gc_enabled)
    train(cfg,12,'control')
    write_json(proof/'checkpointed-control-throughput.json',stats(cfg.parent))
    state2=step(cfg.parent,2)
    reference=proof/'reference-leaves.json'
    execute([EXP/'check_cold.py','reference',state2,reference],'reference-leaves')
    # Keep the immutable independent export for the simulator. The complete control
    # checkpoint has already supplied every logical reference leaf needed below.
    md=read_json(cfg.parent/'last_start_rank0.json')
    assert md['start']==0 and md['world']==1
    remove_owned(cfg.parent/'checkpoints',root)
    other=config('cold',gc_enabled)
    train(other,1,'cold-step1')
    p0=read_json(other.parent/'last_start_rank0.json')
    rows=[]
    for label in ('cold-resume','partial-fallback'):
        if label=='partial-fallback':
            target=step(other.parent,2)
            payload=target/'model.pt'
            if target.is_symlink() or payload.is_symlink() or not payload.resolve().is_relative_to(root):
                raise ValueError('Invalid partial-checkpoint fixture')
            if not (target/'COMPLETE.json').is_file():raise ValueError('Expected a sealed smoke checkpoint')
            with payload.open('r+b') as stream:stream.truncate(37)
        train(other,2,label)
        p=read_json(other.parent/'last_start_rank0.json')
        assert not p['loaded_clean_base'] and p['start']==1 and p['next_sample']==64 and p['pid'] not in (md['pid'],p0['pid'])
        execute([EXP/'check_cold.py','compare',step(other.parent,2),reference,'--out',proof/(label+'.json')],label+'-leaves')
        log_rows=[json.loads(line) for line in (other.parent/'metrics.jsonl').read_bytes().splitlines()]
        assert [(r['first_step'],r['step']) for r in log_rows]==[(1,1),(2,2)]
        write_json(proof/(label+'-metrics.json'),log_rows)
        rows.append(dict(label=label,step=p['start'],pid=p['pid'],equality=read_json(proof/(label+'.json')),
                         active_log_steps=[r['step'] for r in log_rows]))
    if rows[0]['pid']==rows[1]['pid']:raise AssertionError('Expected new OS process')
    write_json(proof/'gate4.json',dict(accepted=True,device=md['gpu'],micro_batch=8,global_batch=64,workers=4,prefetch=4,
               gc=gc_enabled,profiles=profiles,throughput=continuous,benchmark_pid=benchmark_start['pid'],
               control_pid=md['pid'],cold_start_pid=p0['pid'],
               cold=rows,math=parity,stats_sha256=md['stats'],
               **({'measurement_source':measurement_source} if measurement_source else {})))
    remove_owned(other.parent,root)
    run_eval(root,h,a.sim_python,a.port_base,proof,a.egl_device_id)


def run_eval(root,h,sim_python,port_base,proof,egl_device_id=0):
    output=root/'evaluation'
    model=root/'control/exports/step_0000012/model_spec.json'
    cmd=[ROOT/'scripts/evaluate_parallel.py','--model-spec',model,'--home',h,'--sim-python',sim_python,
             '--output',output,'--tasks','CloseBlenderLid,CoffeeSetupMug','--gpu-ids','0','--n-envs','4','--tasks-per-gpu','2',
             '--egl-device-ids',str(egl_device_id),'--rgb-schedule','final','--initial-rgb','deferred',
             '--diagnostic-episodes','0,1','--diagnostic-max-replans','2','--port-base',port_base]
    with (proof/'eval.log').open('xb') as stream:
        subprocess.run([sys.executable,'-u',*map(str,cmd)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
    verify_eval(output,proof)


def verify_eval(output,proof):
    """Check a completed public 2-by-2 run, including its four simultaneous worker slots."""
    ready_files=list(output.glob('services/*/POLICY_READY.json'))
    assert len(ready_files)==1
    service=ready_files[0].parent;meta=read_json(ready_files[0])['metadata']
    load=meta['strict_full_state']
    assert load['keys']==818 and load['strict'] and load['checkpoint_keys_dropped']==0 and load['all_keys_present'] and load['all_loaded_values_exact_at_model_dtype']
    assert not meta['tf32_enabled'] and meta['deterministic_algorithms']
    expected={(t,i) for t in ('CloseBlenderLid','CoffeeSetupMug') for i in (0,1)}
    images=[json.loads(s.split('EXP010_FIRST_ACTION ',1)[1]) for s in (service/'server.log').read_text().splitlines() if 'EXP010_FIRST_ACTION ' in s]
    assert {(r['task'].split('/')[-1],r['episode']) for r in images}==expected and len(images)==4
    assert all(min(r['rgb_std'])>1 and r['shape']==[50,12] and r['finite'] for r in images)
    committed=list(output.glob('parallel-runs/*/ACCEPTED.json'))
    assert len(committed)==1 and read_json(committed[0])['diagnostic_only']
    attempt=committed[0].parent
    started=read_json(attempt/'STARTED.json')
    simulator=attempt/'simulation'
    assert read_json(simulator/'STARTED.json')['worker_count']==4
    exited=read_json(simulator/'worker_exit.json')['workers']
    assert len({r['pid'] for r in exited})==4 and all(r['exitcode']==0 for r in exited)
    assert read_json(attempt/'EXIT.json')['returncode']==0
    assert read_json(simulator/'COMPLETE.json')['episodes']==4
    results={n:s for p in committed for n,s in read_json(p)['results'].items()}
    assert set(results)=={t for t,_ in expected}
    assert all(sha(output/'diagnostic'/(t+'.json'))==s for t,s in results.items())
    windows=[]
    for name in sorted(results):
        data=read_json(output/'diagnostic'/(name+'.json'))
        assert data['n_envs']==4 and data['episode_ids']==[0,1] and data['n_action_steps']==5
        assert data['rgb_schedule']=='final' and data['initial_rgb']=='deferred'
        assert data['diagnostic_max_replans']==2 and data['evaluation_kind']=='diagnostic'
        for row in data['episodes']:
            assert row['requests']==2 or (row['episode_complete'] and row['requests']==1)
            assert row['health_checks']==row['requests']+1
            windows.append(dict(task=name,episode=row['episode'],requests=row['requests'],health_checks=row['health_checks']))
    write_json(proof/'gate5.json',dict(accepted=True,scored_benchmark=False,episode_count=4,n_envs=4,
               max_replans=2,execution_interval=5,rgb_schedule='final',initial_rgb='deferred',results_sha256=results,first_actions=images,
               actual_sim_workers=len(exited),cuda_device=started['gpu'],egl_device=started['egl'],
               public_runner_exit=0,worker_exitcodes=[r['exitcode'] for r in exited],episode_checks=windows,
               manifest_sha256=sha(output/'MODEL_MANIFEST.json'),load_proof=load,
               tf32_enabled=meta['tf32_enabled'],deterministic_algorithms=meta['deterministic_algorithms']))
    print('EXP010_ENGINEERING_ACCEPTED',flush=True)


if __name__=='__main__':
    main()
