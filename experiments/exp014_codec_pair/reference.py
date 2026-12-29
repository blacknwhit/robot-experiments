"""CPU-only parity check against the EXP-011 Base reader for the restricted smoke sample."""
import argparse
from pathlib import Path

import numpy as np

from . import BATCH,CAMERAS,ELEVEN,SMOKE_STEPS,require
from .data import sample_numeric
from .plan import read,verify


def parity(cache,data):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from experiments.exp011_v1_human300.data import Dataset
    cfg=verify(cache,deep=True)
    require(cfg['smoke'],'only the four-demo input precheck')
    ref=Dataset(dict(seed=42,steps=SMOKE_STEPS,global_batch=BATCH,resources={'data_root':str(data)},
                     stats=str(ELEVEN/'stats_v1_300.json'),arm='base'))
    rows=read(cache/'episodes.json')
    ref.bind_sampler(rows)
    # Provide the original Arrow slices directly; do not compare with pre-existing MP4 pixels.
    ref._open=lambda:None
    ref.languages,ref.tables,ref.langcol,ref.pads,ref.meta,ref.video_paths={},{},{},{},{},{}
    ref.cameras=CAMERAS
    class IgnoreImages:
        def read_many(self,requests):
            return [None]*len(requests)
    ref.video=IgnoreImages()
    for name in {r['dataset_name']for r in rows}:
        table=pq.read_table(data/name/'meta/tasks.parquet')
        ref.languages[name]={int(r['task_index']):r['task'] for r in table.to_pylist()}
        ref.langcol[name]='annotation.human.task_description'
        ref.pads[name]=np.ones(12,dtype=bool)
        parts=[]
        start=0
        for r in rows:
            if r['dataset_name']!=name:
                continue
            file=data/name/'data'/('chunk-%03d'%r['data/chunk_index'])/('file-%03d.parquet'%r['data/file_index'])
            z=pq.read_table(file,filters=[('episode_index','=',r['episode_index'])])
            require(len(z)==r['length'],'numeric source')
            parts.append(z)
            ref.meta[name,r['episode_index']]=dict(start=start,length=len(z),video_chunk=[0]*3,
                                                   video_file=[0]*3,video_start=[0]*3)
            start+=len(z)
        ref.tables[name]=pa.concat_tables(parts)
    state,action,lang,slots=[np.load(cache/(n+'.npy'),allow_pickle=False)
                             for n in ('state','action','lang','slots')]
    text=read(cache/'text.json')
    tails=0
    for item in ref.__getitems__(range(len(slots))):
        i=item['index']
        j,t=map(int,slots[i])
        r=rows[j]
        v=sample_numeric(state,action,text[int(lang[r['start']+t])],r['start'],t,r['length'])
        tails+=int(r['length']-t<50)
        for key in ('state','action','lang','robot_tag'):
            require(np.array_equal(v[key],item['example'][key]),f'{i}: {key}')
    require(tails>0,'did not check padding')
    return dict(slots=len(slots),tail_windows=tails,max_error=0)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache',type=Path,required=True)
    ap.add_argument('--data',type=Path,required=True)
    args=ap.parse_args()
    print('EXP011_NUMERIC_PARITY',parity(args.cache,args.data))
