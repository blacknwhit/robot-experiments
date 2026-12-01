"""Reconstruct the official training manifest from the released episode metadata."""
import ast
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
REVISIONS={"robocasa365-pretrain-atomic":"d5eac857ee9b07ff089e89c594c64493b8df6e41",
           "robocasa365-pretrain-composite":"4a5e4552f8823b8c92944e08bba1ff268c51bef9"}
REGISTRY_SHA="23e8e31bb56bae80de86c34eafadfe32dd1e1eba6608376152ba9fdda5532a4b"
FIELDS=('episode_index','length','source_prefix','source_episode_index','dataset_from_index','dataset_to_index','data/chunk_index','data/file_index')
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def object_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def registry():
    f=ROOT/'assets/dataset_registry.py'
    if sha(f)!=REGISTRY_SHA:raise ValueError('official training registry hash mismatch')
    for node in ast.parse(f.read_text(encoding='utf8')).body:
        if isinstance(node,ast.Assign) and any(isinstance(v,ast.Name) and v.id=='PRETRAINING_TASKS' for v in node.targets):
            values=next(x.value for x in node.value.keywords if x.arg=='pretrain300')
            tasks=ast.literal_eval(values)
            if len(tasks)!=len(set(tasks)) or len(tasks)!=300:raise ValueError('invalid training registry')
            return tasks
    raise KeyError('pretrain300')
def selected(data_root):
    import pyarrow.parquet as pq
    by_task=defaultdict(list);metadata={}
    for ds in REVISIONS:
        files=sorted((data_root/ds/'meta/episodes').glob('*/*.parquet'))
        if not files:raise FileNotFoundError(data_root/ds/'meta/episodes')
        for f in files:
            metadata[f.relative_to(data_root).as_posix()]=sha(f)
            for r in pq.read_table(f,columns=list(FIELDS)).to_pylist():
                parts=r['source_prefix'].strip('/').split('/')
                if parts[0]!='pretrain':raise ValueError('unexpected training prefix')
                task=parts[2];by_task[task].append(dict(**r,dataset_name=ds,task_name=task))
    tasks = registry()
    if set(by_task) != set(tasks):
        raise ValueError('Official registries and aggregate task IDs differ')
    rows=[]
    for task in tasks:
        subset=sorted(by_task[task],key=lambda r:r['source_episode_index'])
        ids=[e['source_episode_index'] for e in subset]
        if len(set(ids))!=len(ids) or len(set(r['dataset_name'] for r in subset))!=1:
            raise ValueError('duplicate/ambiguous source episode: '+task)
        random.Random(0).shuffle(ids)
        keep=set(ids[:100])
        chosen=sorted((r for r in subset if r['source_episode_index'] in keep),key=lambda r:r['episode_index'])
        if len(chosen)!=100:raise ValueError('expected 100 demonstrations: '+task)
        rows.extend(chosen)
    if len(rows)!=30000 or sum(r['length'] for r in rows)!=27815381:raise ValueError('300-task scope changed')
    return rows,metadata

def groups(rows):
    out=defaultdict(list)
    for r in rows:
        path=f"{r['dataset_name']}/data/chunk-{r['data/chunk_index']:03d}/file-{r['data/file_index']:03d}.parquet"
        out[path].append(r)
    return sorted(out.items())
def read_states(data_root,rel,entries):
    import pyarrow.parquet as pq
    t=pq.read_table(data_root/rel,columns=['episode_index','frame_index','observation.state','timestamp'],memory_map=True)
    ids=t['episode_index'].to_numpy();frames=t['frame_index'].to_numpy();times=t['timestamp'].to_numpy()
    if np.any(ids[1:]<ids[:-1]):raise ValueError('nonmonotonic episode IDs: '+rel)
    arr=t['observation.state'].combine_chunks().flatten().to_numpy().reshape(-1,16)
    if len(arr)!=len(ids):raise ValueError('state row count')
    for r in entries:
        lo=int(np.searchsorted(ids,r['episode_index']));hi=int(np.searchsorted(ids,r['episode_index'],side='right'))
        index=np.arange(r['length'])
        if hi-lo!=len(index) or not np.array_equal(frames[lo:hi],index) or not np.allclose(times[lo:hi],index/20,atol=1e-5,rtol=1e-6):
            raise ValueError('frame identity mismatch: '+str(r))
        yield r,np.asarray(arr[lo:hi],dtype=np.float32)
