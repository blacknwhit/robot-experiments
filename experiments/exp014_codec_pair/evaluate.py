"""One EGL simulator and two frozen models per evaluation GPU. Independent, atomic scene receipts."""
import argparse
from collections import deque
import hashlib
import json
from multiprocessing import Pipe
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from . import HERE, ROOT, ARMS, STEPS, SMOKE_STEPS, require
from .images import long_input, validate_rgb
from .panel import PILOT, PANEL_ID, CELLS, assign, validate
from .plan import fingerprint, read, sha, dump


def translation(a, b):
    u,v = [np.clip(x[:,:3].astype('f8'),-1,1) for x in (a,b)]
    x,y = np.linalg.norm(u,axis=1),np.linalg.norm(v,axis=1)
    valid=(x>1e-4)&(y>1e-4)
    cos=np.sum(u[valid]*v[valid],axis=1)/(x[valid]*y[valid])
    return [float(x.mean()),float(y.mean()),float(np.clip(cos,-1,1).sum()),
            int(valid.sum()),int(((a[:,11]>=.5)!=(b[:,11]>=.5)).sum())]


def preview(cmds, request):
    """Matched branch predictions. Only the designated command is ever executed."""
    record={'request':request}
    for x,y in [('A','B'),('C','D')]:
        a,b,d,n,m=translation(cmds[x],cmds[y])
        record.update({x:a,y:b,x+'_cos_sum':d,x+'_cos_n':n,x+'_mode_mismatch':m})
    return record


def models(paths, verify_all=False):
    import av
    import torch
    from cuda_graph_policy import CheckedCudaGraphPolicy
    from robot_eval.runtime import configure
    from robot_eval.api import LoadContext
    from robot_eval.pi05 import Pi05Adapter
    from robot_eval.spec import load_spec
    require(av.__version__=='18.0.0','use the same PyAV 18.0.0 as the replay cache')
    require(torch.cuda.device_count()==1,'expose one GPU per evaluator')
    configure()
    out={}
    for key,p in paths.items():
        s=load_spec(p/'model_spec.json')
        require(s.checkpoint==p/'model.safetensors' and s.factory=='robot_eval.pi05:create','export path')
        context=LoadContext(s.config,s.checkpoint,'cuda:0',s.data['options'],s.data['backend'],
                            s.data['backend_version'],frozenset(s.source_files().values()),s.assets)
        model=Pi05Adapter(context)
        require(model.load_proof['keys']==813 and model.load_proof['checkpoint_keys_dropped']==0,
                'partial model restore')
        # Only replace the sampler call. The batch-one policy, weights and noise stay native.
        # A discrepancy anywhere in the full 50 x 12 chunk aborts before the simulator steps.
        checked=CheckedCudaGraphPolicy(model.framework,verify_every_request=verify_all)
        model.predict_fn=checked.predict_action
        model.checked_sampler=checked
        out[key]=model
    return out


def execute(conn,case,policies,smoke):
    from robot_eval.api import EpisodeContext,PolicyRequest
    result={}
    anchor=state_id=None
    def receive(tag):
        if not conn.poll(600):
            raise TimeoutError('simulator '+tag)
        evt,*vals=conn.recv()
        require(evt==tag, 'simulator event '+evt+' while waiting for '+tag)
        return vals
    for cell in case['run_order']:
        key,state_hash,lang,renderer=receive('reset')
        require(key==cell and key not in result,'cell order')
        if state_id is None:
            state_id=state_hash
        require(state_hash==state_id,'physical state, proprioception or instruction changed')
        arm,mode=CELLS[key]
        history=deque(maxlen=11)
        actions_hash=hashlib.sha256()
        episode=EpisodeContext('pair30k',case['task'],case['scene_seed'])
        shadow=[]
        initial_predictions={}
        it=0
        while True:
            if not conn.poll(600):
                raise TimeoutError('simulation stalled')
            msg=conn.recv()
            if msg[0]=='done':
                _,k,steps,count,success=msg
                require(count==it and k==key and it>0,'wrong completion')
                break
            tag,k,num,step,block,raw_state=msg
            require(tag=='request' and k==cell and num==it and step==it*5,'noncontiguous request')
            frames=[np.frombuffer(x,'u1').reshape(3,256,256,3) for x in block]
            if it==0:
                native_hash=hashlib.sha256(block[0]).hexdigest()
                if anchor is None:
                    anchor=frames[0].copy()
                frames[0]=anchor
            history.extend(frames)
            rgb=history[-1]
            validate_rgb(rgb)
            paired=mode=='raw' and it<10
            coded=long_input(history) if mode=='long' or paired else None
            state=np.frombuffer(raw_state,'<f4').copy()
            seed=case['policy_noise_start']+it
            def infer(letter):
                who,kind=CELLS[letter]
                pixels=rgb if kind=='raw' else coded
                request=PolicyRequest(tuple(v.copy()for v in pixels),state.copy(),lang,seed,episode,it,'robocasa')
                y=policies[who].predict(request,None)
                require(y.shape==(50,12) and np.isfinite(y).all(),'invalid action')
                return y[:5].astype('<f4',copy=True)
            action=infer(cell)
            if it==0:
                first_action=hashlib.sha256(action.tobytes()).hexdigest()
            if paired:
                other={z:(action if z==cell else infer(z)) for z in CELLS}
                if it==0:
                    initial_predictions={z:hashlib.sha256(a.tobytes()).hexdigest() for z,a in other.items()}
                shadow.append(preview(other,it))
                if smoke:
                    require(np.array_equal(infer(cell),action),'same input changed after shadow calls')
            conn.send_bytes(action.tobytes())
            actions_hash.update(action.tobytes())
            it+=1
        result[key]=dict(key=key,arm=arm,mode=mode,seed=case['scene_seed'],noise=case['policy_noise_start'],
                         success=success,steps=steps,requests=it,renderer=renderer,state_hash=state_hash,
                         raw0_hash=hashlib.sha256(anchor.tobytes()).hexdigest(),native_hash=native_hash,
                         first_action=first_action,initial_predictions=initial_predictions,
                         actions_hash=actions_hash.hexdigest(),shadow=shadow)
        print('CELL_COMPLETE',case['case_id'],key,steps,it,flush=True)
    receive('closed')
    return result


def rollout(case,env,sim,policies,smoke):
    parent,child=Pipe()
    cmd=[str(sim),'-Bu','-m','experiments.exp014_codec_pair.simulate',str(child.fileno()),
         json.dumps(case),'smoke' if smoke else 'formal']
    proc=subprocess.Popen(cmd,cwd=ROOT,env=env,pass_fds=(child.fileno(),))
    child.close()
    try:
        results=execute(parent,case,policies,smoke)
        require(proc.wait(timeout=90)==0,'simulator exit')
        return results
    finally:
        parent.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    import fcntl
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--sim-python',type=Path,required=True)
    ap.add_argument('--sim-path',default='',help='simulator imports only, if not installed')
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--gpus',type=int,default=4,help='original training world size')
    ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--worker',type=int,default=0)
    args=ap.parse_args()
    require(0<=args.worker<args.workers<=1000 and (not args.smoke or args.workers==1),'shard')
    stem=f'-smoke{args.gpus}' if args.smoke else ''
    step=SMOKE_STEPS if args.smoke else STEPS
    runs={k:args.runs.resolve()/('pair-'+k+'-s42'+stem) for k in ARMS}
    paths={k:v/f'exports/step_{step:07d}' for k,v in runs.items()}
    configs={k:read(v/'config.json')for k,v in runs.items()}
    sys.path.insert(0,str(ROOT/'scripts'))
    from robot_eval.spec import load_spec
    if os.environ.get('EXP014_EVAL')!='1':
        s=load_spec(paths['U']/'model_spec.json')
        visible=os.environ.get('CUDA_VISIBLE_DEVICES','0')
        require(visible and ',' not in visible,'set one CUDA_VISIBLE_DEVICES per worker')
        env=s.policy_environment(gpu=visible)
        env['EXP014_EVAL']='1'
        env['PYTHONPATH']=str(ROOT)+os.pathsep+env['PYTHONPATH']
        os.execve(sys.executable,[sys.executable,'-Bu','-m','experiments.exp014_codec_pair.evaluate',
                                  *sys.argv[1:]],env)
    from .train import code_id
    from experiments import exp011_v1_human300
    from contract import NORM_SHA, TOKENIZER_SHA
    codes=code_id()
    common=None
    for k,c in configs.items():
        require(c['smoke']==args.smoke and c['world']==args.gpus and c['codec_arm']==k and
                c['code_sha256']==codes and c['cache_id']==configs['U']['cache_id'],'training mismatch')
        paired={name:value for name,value in c.items() if name not in ('run','run_id','codec_arm')}
        if common is None:
            common=paired
        require(paired==common and Path(c['run'])==runs[k],'inconsistent run pair')
        for v in (read(runs[k]/'FINISHED.json'),read(paths[k]/'COMPLETE.json')):
            require(v['config_sha256']==fingerprint(c) and v['step']==step,'run or step mismatch')
        require(v['full_state_keys']==813 and v['cursor']==64*step
                and all((paths[k]/p).stat().st_size==n for p,n in v['files'].items()),'export changed')
        spec=load_spec(paths[k]/'model_spec.json')
        require(sha(spec.assets['norm_stats'])==NORM_SHA and sha(spec.assets['tokenizer'])==TOKENIZER_SHA,
                'wrong assets')
    pins={k:sha(v/'model.safetensors')for k,v in paths.items()}
    require(pins['U']!=pins['C'],'identical checkpoints')
    version=fingerprint([codes,*(sha(HERE/x) for x in ['simulate.py','evaluate.py','panel.py']),
                         *(sha(ROOT/'scripts'/x) for x in ['fresh_scene.py','simulator_renderer.py',
                           'cuda_graph_policy.py','robot_eval/spec.py','robot_eval/api.py','robot_eval/runtime.py'])])
    cases=[PILOT] if args.smoke else assign(args.workers)[args.worker]
    root=args.out.resolve()
    root.mkdir(exist_ok=True,parents=True)
    senv=dict(os.environ,MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',PYTHONHASHSEED='7',
              OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMBA_DISABLE_JIT='1')
    senv['PYTHONPATH']=os.pathsep.join(filter(None,[str(ROOT/'deployment/exp010_sim_tmp'),args.sim_path,
                                               str(ROOT),str(ROOT/'scripts')]))
    senv['TMPDIR']=tempfile.gettempdir()
    if 'EXP014_SIM_PRELOAD' in senv:
        senv['LD_PRELOAD']=senv['EXP014_SIM_PRELOAD']
    policies={}
    try:
        for case in cases:
            dst=root/(case['case_id']+'.json')
            with dst.with_suffix('.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                if dst.exists():
                    old=validate(read(dst),case,pins,args.smoke)
                    require(old['code_id']==version,'mixed evaluation code')
                    print('REUSED',case['case_id'],fingerprint(old),flush=True)
                    continue
                if not policies:
                    policies=models(paths,verify_all=args.smoke)
                start=time.monotonic()
                block=dict(case=case,results=rollout(case,senv,args.sim_python.absolute(),policies,args.smoke),
                           complete=True,smoke=args.smoke,step=step,panel=PANEL_ID,models=pins,code_id=version)
                validate(block,case,pins,args.smoke)
                with tempfile.TemporaryDirectory(dir=root) as temp:
                    tmp=Path(temp)/'result.json'
                    dump(tmp,block)
                    os.replace(tmp,dst)
                print('ACCEPTED',case['case_id'],fingerprint(block),round(time.monotonic()-start,2),flush=True)
    finally:
        for key,policy in policies.items():
            count=policy.checked_sampler.requests
            print('GRAPH_PARITY',key,'requests',count,'checked',count if args.smoke else min(1,count),flush=True)
            policy.close()


if __name__=='__main__':
    main()
