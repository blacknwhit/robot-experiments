"""Compare logical checkpoint leaves across processes independently of storage layout."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from contract import write_json
from scope import object_hash
from rk_checkpoint import inspect_checkpoint


def leaves(value, name):
    if isinstance(value, dict):
        yield name+'/keys',object_hash(sorted((type(k).__name__,str(k)) for k in value))
        for key, child in value.items():
            yield from leaves(child,name+'/'+str(key))
    elif isinstance(value,(tuple,list)):
        yield name+'/length',str(len(value))
        for i,child in enumerate(value):
            yield from leaves(child,name+'/'+str(i))
    elif torch.is_tensor(value) or isinstance(value,np.ndarray):
        if torch.is_tensor(value):
            shape,dtype=tuple(value.shape),str(value.dtype)
            view=value.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
        else:
            shape,dtype=value.shape,value.dtype.str
            view=np.ascontiguousarray(value).view(np.uint8)
        digest=hashlib.sha256(str((shape,dtype)).encode())
        digest.update(memoryview(view))
        yield name,digest.hexdigest()
    else:
        yield name,hashlib.sha256(repr(value).encode()).hexdigest()


def snapshot(checkpoint):
    marker=json.loads((checkpoint/'COMPLETE.json').read_bytes())
    marker=inspect_checkpoint(checkpoint,marker['config_sha256'],marker['world'])
    assert set(marker['state'])=={'step','next_sample','lrs','global_batch','schedule_steps','warmup_steps'}
    assert marker['state']['global_batch']==64 and len(marker['state']['lrs'])==2
    result=dict(leaves(marker['state'],'schedule'))
    for name,info in sorted(marker['files'].items()):
        file=checkpoint/name
        if file.stat().st_size!=info['bytes']:
            raise ValueError('Checkpoint length mismatch: '+name)
        tree=torch.load(file,map_location='cpu',mmap=True,weights_only=not name.startswith('rng-'))
        if name=='model.pt':
            assert len(tree)==818 and all(torch.is_tensor(value) for value in tree.values())
        elif name.startswith('rng-'):
            assert set(tree)=={'python','numpy','cpu','cuda'}
        elif name=='adam.pt':
            assert len(tree['param_groups'])==2 and len(tree['state'])==810
            for entry in tree['state'].values():
                assert entry['exp_avg'].dtype==entry['exp_avg_sq'].dtype==torch.float32
        result.update(leaves(tree,name))
        del tree
    return result


def compare(checkpoint,reference):
    current=snapshot(checkpoint)
    bad=sorted(k for k in current.keys()|reference.keys() if current.get(k)!=reference.get(k))
    if bad:raise AssertionError(f'{len(bad)} unequal leaves; first {bad[:8]}')
    return dict(matching_leaves=len(current),logical_sha256=object_hash(current),
                model_leaves=sum(k.startswith('model.pt/') for k in current),
                fp32_masters_are_model_parameters=True,
                exp_avg_leaves=sum(k.endswith('/exp_avg') for k in current),
                exp_avg_sq_leaves=sum(k.endswith('/exp_avg_sq') for k in current),
                rng_leaves=sum(k.startswith('rng-') for k in current),
                cursor=json.loads((checkpoint/'COMPLETE.json').read_bytes())['state']['next_sample'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['reference','compare'])
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('reference',type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.action=='reference':
        fingerprint=snapshot(args.checkpoint)
        write_json(args.reference,fingerprint,exclusive=True)
        print(json.dumps({'leaves':len(fingerprint),'logical_sha256':object_hash(fingerprint)}))
    else:
        result=compare(args.checkpoint,json.loads(args.reference.read_bytes()))
        if args.out:write_json(args.out,result,exclusive=True)
        print(json.dumps(result))
