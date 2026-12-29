"""Time only the excluded smoke scene at the real horizon. Never save scores."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time

from . import ROOT, SMOKE_STEPS, require
from .evaluate import models, rollout
from .panel import PILOT, CELLS, panel, validate
from .plan import read, sha


class Meter:
    def __init__(self, model, records, start):
        self.model, self.records, self.start = model, records, start

    def predict(self, request, state):
        t = time.monotonic()
        out = self.model.predict(request, state)
        self.records.append((request.replan, t-self.start, time.monotonic()-t))
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--gpus', type=int, default=4, choices=(1,2,4), help='smoke training world size')
    ap.add_argument('--sim-python', type=Path, required=True)
    ap.add_argument('--sim-path', default='')
    ap.add_argument('--native', action='store_true', help='time eager inference for comparison')
    args = ap.parse_args()
    root = args.root.resolve()
    ref = validate(read(root/f'smoke-eval-{args.gpus}/smoke-only.json'), PILOT, smoke=True)
    paths = {k:root/f'runs/pair-{k}-s42-smoke{args.gpus}/exports/step_{SMOKE_STEPS:07d}' for k in 'UC'}
    sys.path.insert(0, str(ROOT/'scripts'))
    from robot_eval.spec import load_spec
    if os.environ.get('EXP014_TIMING')!='1':
        gpu = os.environ.get('CUDA_VISIBLE_DEVICES','')
        require(gpu and ',' not in gpu, 'one visible GPU required')
        env = load_spec(paths['U']/'model_spec.json').policy_environment(gpu=gpu)
        env['EXP014_TIMING'] = '1'
        env['PYTHONPATH'] = str(ROOT)+os.pathsep+env['PYTHONPATH']
        os.execve(sys.executable,[sys.executable,'-Bu','-m','experiments.exp014_codec_pair.timing',
                                  *sys.argv[1:]],env)
    require(ref['models']=={k:sha(d/'model.safetensors') for k,d in paths.items()},'wrong smoke export')
    env = dict(os.environ,MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',PYTHONHASHSEED='7',
               OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMBA_DISABLE_JIT='1')
    env['PYTHONPATH'] = os.pathsep.join(filter(None,[str(ROOT/'deployment/exp010_sim_tmp'),args.sim_path,
                                                      str(ROOT),str(ROOT/'scripts')]))
    env['TMPDIR'] = tempfile.gettempdir()
    if 'EXP014_SIM_PRELOAD' in env:
        env['LD_PRELOAD'] = env['EXP014_SIM_PRELOAD']
    policies = models(paths)
    if args.native:
        for m in policies.values():
            m.predict_fn = m.checked_sampler.eager
    samples = []
    t = time.monotonic()
    try:
        wrapped = {k:Meter(m,samples,t) for k,m in policies.items()}
        result = rollout(PILOT,env,args.sim_python.absolute(),wrapped,False)
        duration = time.monotonic()-t
    finally:
        for m in policies.values():
            m.close()
    require({a['state_hash'] for a in result.values()}=={ref['results']['A']['state_hash']},'wrong reset')
    require(len({a['raw0_hash'] for a in result.values()})==1, 'missing shared anchor')
    cells = {}
    cursor = 0
    for key in PILOT['run_order']:
        v = result[key]
        require(v['success'] or v['steps']==PILOT['horizon'],'incomplete timing run')
        require(v['requests']==(v['steps']+4)//5, 'request count')
        n = v['requests']+3*len(v['shadow'])
        records = samples[cursor:cursor+n]
        require(len(records)==n, 'missing timing data')
        cursor += n
        times = [s for r,s,_ in records if r>=10]
        mean = (times[-1]-times[0])/(len(times)-1) if len(times)>1 else None
        cells[key] = dict(steps=v['steps'],requests=v['requests'],shadow=len(v['shadow']),calls=n,
                          steady_s_per_5_actions=mean,first_request_s=records[0][1],last_request_s=records[-1][1],
                          first_frame_matches_pilot=v['raw0_hash']==ref['results'][key]['raw0_hash'],
                          matched_prefix=v['shadow'][:3]==ref['results'][key]['shadow'])
    require(cursor==len(samples) and set(cells)==set(CELLS),'calls or cells')
    out = dict(elapsed_s=duration,horizon=PILOT['horizon'],cells=cells,calls=len(samples),
               backend='eager' if args.native else 'checked_graph',model_s=sum(e[-1] for e in samples),
               same_initial_state=True)
    if all(v['steps']==PILOT['horizon'] and v['steady_s_per_5_actions'] for v in cells.values()):
        groups = panel()
        extra = sum((v['horizon']+4)//5 for v in groups)-len(groups)*((PILOT['horizon']+4)//5)
        seconds = len(groups)*duration + extra*sum(v['steady_s_per_5_actions'] for v in cells.values())
        out['panel_projection_gpu_h'] = round(seconds/3600,3)
    print('HORIZON_OK',json.dumps(out,allow_nan=False),flush=True)


if __name__=='__main__':
    main()
