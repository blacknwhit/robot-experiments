"""Exact, bounded-disk quantiles for all valid starts in the official 100_demos scope."""
import json,shutil,sys,tempfile
from pathlib import Path
import numpy as np
from scope import ROOT,REVISIONS,REGISTRY_SHA,groups,object_hash,read_states,selected,sha
sys.path.insert(0,str(ROOT/'runtimes/robonly_suffix'))
from kinematics import NODES,quaternion_matrix,robot_points_from_raw_state

def build(data_root,scratch):
    rows,meta=selected(data_root)
    files=groups(rows)
    counts=[sum(max(r['length']-int(k),0) for r in rows) for k in NODES]
    low=np.empty((9,12));high=np.empty_like(low)
    scratch.mkdir(parents=True,exist_ok=True)
    # Three nodes at a time: below 4.1 GB mapped scratch. Quantiles operate on
    # one contiguous channel in-place and do not pool short/long-horizon nodes.
    for first in range(0,9,3):
        which=range(first,first+3)
        with tempfile.TemporaryDirectory(dir=scratch,prefix='rk-quantiles-') as tmp:
            if shutil.disk_usage(tmp).free < sum(counts[j]*48 for j in which):
                raise OSError('Exact quantile scratch needs more free space')
            arrays={j:np.memmap(Path(tmp)/f'node-{j}',mode='w+',dtype='f4',shape=(12,counts[j])) for j in which}
            cursor={j:0 for j in which}
            for path,entries in files:
                for row,state in read_states(data_root,path,entries):
                    pts=robot_points_from_raw_state(state)
                    axes=quaternion_matrix(state[:,3:7])
                    origin=pts[:,:2].mean(1)
                    zero=((pts-origin[:,None])@axes).astype('f4')
                    for j in which:
                        k=int(NODES[j]);n=len(pts)-k
                        if n<=0:continue
                        val=((pts[k:]-origin[:n,None])@axes[:n]).astype('f4')-zero[:n] if k else zero
                        start=cursor[j];arrays[j][:,start:start+n]=val.reshape(n,12).T;cursor[j]+=n
            for j in which:
                if cursor[j]!=counts[j]:raise ValueError('valid sample count mismatch')
                mapped=arrays.pop(j)
                for channel in range(12):
                    low[j,channel],high[j,channel]=np.quantile(mapped[channel],[.01,.99],method='linear',overwrite_input=True)
                mapped.flush();del mapped
        print('exact quantiles finished for node indices',list(which),flush=True)
    mid=(low+high)*.5;half=np.maximum((high-low)*.5,1e-6)
    half[0]=np.maximum(half[0],.02)
    return dict(schema='robonly_12d_full300_v1',nodes=NODES.tolist(),units='metres',raw_order='base_xyz, base_xyzw, eef_relative_xyz, hand_relative_xyzw, fingers',
                coordinate_frame='start mobile base axes and start pad midpoint',encoding='absolute at k0, per-point delta thereafter',
                revisions=REVISIONS,official_filter_key='100_demos',official_filter_seed=0,weight_alpha=.4,
                registry_sha256=REGISTRY_SHA,selected_rows_sha256=object_hash(rows),metadata_sha256=meta,
                tasks=300,episodes=len(rows),frames=counts[0],shorter_than_50=sum(r['length']<50 for r in rows),
                valid_start_counts=counts,quantile_method='linear exact on float32 metric delta',
                q01=low.tolist(),q99=high.tolist(),center=mid.tolist(),half=half.tolist(),
                lower=(mid-half).tolist(),upper=(mid+half).tolist())
