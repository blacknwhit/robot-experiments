"""Load the native export in a fresh policy process and decode one real training observation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def policy(spec_file, observation):
    # Do not put the training stack on this interpreter's import path.
    import pyarrow  # native dependency load order
    import numpy as np
    import torch
    from robot_eval.api import EpisodeContext, LoadContext, PolicyRequest
    from robot_eval.pi05 import create
    from robot_eval.spec import load_spec
    spec = load_spec(spec_file)
    if spec.factory!='robot_eval.pi05:create':
        raise ValueError('Expected native export')
    context = LoadContext(spec.config,spec.checkpoint,'cuda:0',spec.data['options'],
                          spec.data['backend'],spec.data['backend_version'],
                          frozenset(spec.source_files().values()),spec.assets)
    with np.load(observation,allow_pickle=False) as data:
        request = PolicyRequest(tuple(data[f'rgb{i}'] for i in range(3)),data['state'],str(data['text']),
                                42,EpisodeContext('engineering','Human300',0),0,'robocasa')
    if any(im.min()==im.max() for im in request.images):
        raise ValueError('Constant RGB')
    model = create(context)
    try:
        with torch.inference_mode():
            actions = model.predict(request,None)
        if actions.shape!=(50,12) or not np.isfinite(actions).all() or model.load_proof['keys']!=813:
            raise ValueError('Invalid native inference')
        print('NATIVE_PROBE_OK',json.dumps(dict(arm=spec.model_id, shape=list(actions.shape),
                                                rgb_views=3, **model.load_proof)),flush=True)
    finally:
        model.close()


def run(run_dir):
    import pyarrow
    import numpy as np
    from .preflight import verify
    from .data import Dataset
    from window_index import ensure_index
    from robot_eval.spec import load_spec

    c = json.loads((run_dir/'config.json').read_bytes())
    verify(c)
    c['window_index'] = str(ensure_index(c))
    step = c['smoke_steps'] if c['smoke'] else c['steps']
    spec = load_spec(run_dir/f'exports/step_{step:07d}/model_spec.json')
    sample = Dataset(c).__getitems__([0])[0]['example']
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')[0]
    with tempfile.TemporaryDirectory() as tmp:
        example = Path(tmp)/'first.npz'
        np.savez(example, state=sample['state'], text=sample['lang'],
                 **{f'rgb{i}':im for i,im in enumerate(sample['image'])})
        subprocess.run([str(spec.policy_python),'-B',str(Path(__file__).resolve()),
                        '--native',str(spec.path),str(example)],
                       cwd=tmp,env=spec.policy_environment(gpu=gpu),check=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--native']:
        policy(*sys.argv[2:])
    else:
        p=argparse.ArgumentParser(description=__doc__)
        p.add_argument('run',type=Path)
        run(p.parse_args().run.resolve())
