"""Simulator process. No PyTorch policy paths or state shared with this interpreter."""
import gc
import hashlib
import json
from multiprocessing.connection import Connection
import random
import sys

import numpy as np

from . import CAMERAS, require
from .images import validate_rgb

STATE = ('end_effector_position_relative','end_effector_rotation_relative',
         'base_position','base_rotation','gripper_qpos')


def packet(obs):
    views=[]
    for camera in CAMERAS:
        frame=np.asarray(obs['video.'+camera])
        if frame.dtype.kind=='f':
            require(np.isfinite(frame).all() and frame.min()>=0 and frame.max()<=1,'RGB range')
            frame=(frame*255).astype('uint8')
        views.append(frame)
    rgb=np.stack(views)
    validate_rgb(rgb)
    state=np.concatenate([np.asarray(obs['state.'+key]) for key in STATE]).astype('<f4')
    require(state.shape==(16,) and np.isfinite(state).all(),'bad state')
    return rgb.tobytes(),state.tobytes()


def simulate(pipe,case,smoke):
    import gymnasium as gym
    import simulator_renderer as renderer
    renderer.install()
    import robocasa
    from robocasa.utils.env_utils import convert_action
    from fresh_scene import install_stable_regions
    install_stable_regions()
    for key in case['run_order']:
        seed=case['scene_seed']
        random.seed(seed)
        np.random.seed(seed)
        env=gym.make('robocasa/'+case['task'],split='pretrain',seed=seed)
        try:
            obs,_=env.reset()
            proof=renderer.retain_environment(env)
            require(proof['backend']=='egl' and 'egl' in proof['gl_context_type'].lower(),'renderer')
            rgb,q=packet(obs)
            lang=str(obs['annotation.human.task_description'])
            require(lang.strip(),'missing language')
            physics=np.asarray(env.unwrapped.env.sim.get_state().flatten(),dtype='<f8')
            state_hash=hashlib.sha256(physics.tobytes()+q+lang.encode()).hexdigest()
            pipe.send(('reset',key,state_hash,lang,proof))
            block=[rgb]
            step=requests=0
            success=False
            while step<case['horizon']:
                pipe.send(('request',key,requests,step,block,q))
                actions=np.frombuffer(pipe.recv_bytes(),'<f4').reshape(5,12)
                require(np.isfinite(actions).all(),'invalid command')
                block=[]
                requests+=1
                for command in actions:
                    obs,_,term,trunc,info=env.step(convert_action(command.copy()))
                    step+=1
                    success=bool(info['success'])
                    rgb,q=packet(obs)
                    block.append(rgb)
                    if success or step==case['horizon']:
                        break
                    require(not(term or trunc),'unexpected simulator interruption')
                if success or (smoke and requests==3):
                    break
                if key in ('A','C') and step>=50:
                    block=[block[-1]]
        finally:
            env.close()
            renderer.release_all()
            del env
            gc.collect()
        pipe.send(('done',key,step,requests,success))
    pipe.send(('closed',))


if __name__=='__main__':
    with Connection(int(sys.argv[1])) as conn:
        simulate(conn,json.loads(sys.argv[2]),sys.argv[3]=='smoke')
