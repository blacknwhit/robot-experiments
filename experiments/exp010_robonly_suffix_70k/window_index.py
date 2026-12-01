"""Single-writer DataLoader index. Workers mmap selected episode and video offsets."""
import json
import os
import shutil
import uuid
from pathlib import Path

import numpy as np
from scope import ROOT, REVISIONS, object_hash, selected

CAMERAS=('robot0_agentview_left','robot0_eye_in_hand','robot0_agentview_right')
DTYPE=np.dtype([('dataset','u1'),('episode','<i8'),('start','<i8'),('length','<i4'),
                ('video_chunk','<i4',(3,)),('video_file','<i4',(3,)),('video_start','<i8',(3,))])

def ensure_index(c):
    """Rank zero calls this once per run. The index is reusable by other compatible runs."""
    import fcntl
    import pandas as pd
    import pyarrow.parquet as pq
    from windows import arrow_reader,focal_component
    ACTION_KEYS=focal_component('data_contract').ACTION_KEYS
    root=Path(c['resources']['data_root'])
    stats=json.loads((Path(__file__).parent/'assets/stats_R_300.json').read_bytes())
    sig={str(p.relative_to(root)):[p.stat().st_size,p.stat().st_mtime_ns] for ds in REVISIONS
         for p in sorted((root/ds/'meta').rglob('*')) if p.is_file() and p.suffix in ('.parquet','.json')}
    identity=object_hash([2,str(root),c['resources']['arrow_cache'],stats['selected_rows_sha256'],sig])
    store=Path(c['run']).parent/'window-indices'
    store.mkdir(exist_ok=True)
    dst=store/identity
    with (store/(identity+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (dst/'COMPLETE.json').is_file():return dst
        rows,metadata=selected(root)
        if object_hash(rows)!=stats['selected_rows_sha256'] or metadata!=stats['metadata_sha256']:
            raise ValueError('Training selection differs from the released 300-task statistics')
        tmp=store/('.tmp-'+uuid.uuid4().hex)
        tmp.mkdir()
        try:
            records=np.empty((len(rows),),dtype=DTYPE)
            lookup={(r['dataset_name'],r['episode_index']):i for i,r in enumerate(rows)}
            seen=np.zeros(len(rows),dtype=bool)
            assets={}
            for j,ds in enumerate(REVISIONS):
                p=root/ds
                reader=arrow_reader()(p,cache_dir=c['resources']['arrow_cache'])
                manifest=json.loads(reader._manifest_path.read_bytes())
                if manifest['format_version']!=1 or manifest['source_files']!=reader._source_file_metadata():
                    raise ValueError('Stale Arrow index for '+ds)
                tasks=pd.read_parquet(p/'meta/tasks.parquet').reset_index()
                lang=dict(zip(tasks['task_index'].astype(str),tasks['task' if 'task' in tasks else 'index'].astype(str)))
                mod=p/'meta/modality.json'
                spec=json.loads((mod if mod.exists() else Path(__file__).parent/'assets/modality.json').read_bytes())
                action=spec['action']
                reorder=np.concatenate([np.arange(action[k]['start'],action[k]['end']) for k in ACTION_KEYS])
                if not np.array_equal(reorder,np.r_[5:12,0:5]):raise ValueError('Unexpected action order')
                absolute=np.concatenate([np.repeat(action[k].get('absolute',True),action[k]['end']-action[k]['start']) for k in ACTION_KEYS])
                assets[ds]=dict(arrow=manifest['arrow_files'],language=lang,absolute=absolute.astype(bool).tolist(),
                                lang_key=spec['annotation']['human.task_description'].get('original_key','annotation.human.task_description'))
                names=['videos/observation.images.'+cam for cam in CAMERAS]
                columns=['episode_index','dataset_from_index','length']+[f'{n}/{k}' for n in names for k in ('chunk_index','file_index','from_timestamp')]
                for meta in sorted((p/'meta/episodes').glob('*/*.parquet')):
                    for row in pq.read_table(meta,columns=columns).to_pylist():
                        episode=row['episode_index'];i=lookup.get((ds,episode))
                        if i is None:continue
                        start=np.array([row[n+'/from_timestamp'] for n in names])*20
                        if np.max(np.abs(start-start.round()))>.01 or seen[i]:raise ValueError('Invalid video offset or repeated episode')
                        records[i]=(j,episode,row['dataset_from_index'],row['length'],[row[n+'/chunk_index'] for n in names],
                                    [row[n+'/file_index'] for n in names],start.round().astype('i8'))
                        seen[i]=True
            if not seen.all():raise ValueError('Incomplete episode index')
            np.save(tmp/'episodes.npy',records.reshape(300,100),allow_pickle=False)
            (tmp/'COMPLETE.json').write_text(json.dumps(dict(identity=identity,datasets=list(REVISIONS),assets=assets,
                                                  rows_sha256=stats['selected_rows_sha256'],episodes=30000,frames=int(records['length'].sum()))))
            os.replace(tmp,dst)
        except BaseException:
            shutil.rmtree(tmp,ignore_errors=True)
            raise
    return dst
