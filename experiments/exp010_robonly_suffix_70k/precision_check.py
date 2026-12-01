"""Reproduce the H100 precision comparison using a configured clean-base smoke run."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
from contract import environment,write_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--child',action='store_true')
    a=parser.parse_args()
    c=json.loads(a.config.read_bytes())
    if c['mode']!='smoke':raise ValueError('Precision probe requires a smoke configuration')
    if not a.child:
        subprocess.run([sys.executable,__file__,'--config',str(a.config.resolve()),'--out',str(a.out.resolve()),'--child'],
                       env=environment(c),check=True)
        return
    import pyarrow
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from robot_eval.runtime import configure
    from robonly_suffix import core,policy
    from robonly_suffix.reference import full_velocity
    from windows import WindowDataset
    from window_index import ensure_index
    c['window_index']=str(ensure_index(c))
    torch.cuda.set_device(0);configure();torch.manual_seed(c['seed'])
    model=policy.make_framework(OmegaConf.create(c['framework_config'])).cuda().eval()
    sample=WindowDataset(c)[0];data=sample['example'];seed=1717
    def fresh(p,inputs,g,act,sg,sa,drop,cache=None):
        return core.velocity(p,inputs,g,act,sg,sa,drop,core.prefix_cache(p,inputs))
    def diff(x,y):
        delta=x.astype('float64')-y
        return {'max_abs':float(np.max(abs(delta))),'rmse':float(np.mean(delta**2)**.5)}
    result={'slot':sample['index'],'episode':sample['episode'],'frame':sample['frame'],'seed':seed}
    for typ in ('bf16','fp32'):
        if typ=='fp32':model.float()
        ctx=patch.object(policy,'autocast',lambda device:nullcontext()) if typ=='fp32' else nullcontext()
        with ctx:
            cache=policy.sync(model,data,seed,True,True)
            dense=policy.sync(model,data,seed,False,True)
            split=policy.sync(model,data,seed,False,True,full_velocity)
            recomputed=policy.sync(model,data,seed,True,True,fresh)
            result[typ]=dict(cached_vs_monolithic=diff(cache,dense),cached_vs_full_layerwise=diff(cache,split),
                             reuse_vs_fresh_prefix=diff(cache,recomputed))
    assert result['fp32']['cached_vs_monolithic']['max_abs']<1e-6
    for typ in ('bf16','fp32'):
        assert result[typ]['reuse_vs_fresh_prefix']['max_abs']==0
        assert result[typ]['cached_vs_full_layerwise']['max_abs']<1e-6
    write_json(a.out,result,exclusive=True)
    print(json.dumps(result))
if __name__=='__main__':main()
