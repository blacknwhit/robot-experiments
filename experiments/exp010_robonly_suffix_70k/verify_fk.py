"""CPU-only alignment with the sealed six-task archive. Training never needs this archive."""
import argparse,io,json,sys,tarfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from scope import ROOT,FIELDS,groups,read_states,sha
sys.path.insert(0,str(ROOT/'runtimes/robonly_suffix'))
from kinematics import window_xyz,robot_points_from_raw_state,quaternion_matrix

REFERENCE='ee243c058e0375d1e15072ad0e79befff56db2bf1363811eadaf13c6da308f42'
def describe(errors):
    vals=np.concatenate(errors)
    q=np.quantile(vals,[.5,.99,.999,1.])
    return dict(n=len(vals),median_mm=float(q[0]),p99_mm=float(q[1]),p999_mm=float(q[2]),max_mm=float(q[3]),above_05=int((vals>.5).sum()))
def audit(data_root,archive):
    import pyarrow.parquet as pq
    assert sha(archive)==REFERENCE
    ds='robocasa365-pretrain-atomic'
    meta={r['episode_index']:r for f in sorted((data_root/ds/'meta/episodes').glob('*/*.parquet')) for r in pq.read_table(f,columns=list(FIELDS)).to_pylist()}
    seen=set();per_node=defaultdict(list);per_point=defaultdict(list);valid_errors=[];frame_count=0;worst=None
    with tarfile.open(archive) as tar:
        rows=json.load(tar.extractfile('manifest.json'))
        for path,rs in groups(rows):
            for row,state in read_states(data_root,path,rs):
                name=row['name'];assert name not in seen and all(row[k]==meta[row['episode_index']][k] for k in FIELDS)
                seen.add(name)
                with np.load(io.BytesIO(tar.extractfile(f'episodes/{name}.npz').read())) as z:
                    xyz,valid=window_xyz(state)
                    truth=z['xyz'][:,:,:4]
                    assert xyz.shape==truth.shape
                    mask=z['mask'][:,:,:4]
                    assert np.array_equal(mask,np.broadcast_to(valid[:,:,None],mask.shape))
                    e=np.linalg.norm(xyz.astype('float64')-truth,axis=-1)*1000
                    db=np.max(np.abs(quaternion_matrix(state[:,3:7])-z['axes']))
                    origin=np.linalg.norm(robot_points_from_raw_state(state)[:,:2].mean(1)-z['orig'],axis=1).max()*1000
                    i,j,k=np.unravel_index(np.argmax(np.where(mask,e,-1)),e.shape)
                    if worst is None or e[i,j,k]>worst['mm']:worst=dict(name=name,t=int(i),node=int(j),point=int(k),mm=float(e[i,j,k]),base_axis_diff=float(db),max_origin_mm=float(origin))
                    frame_count+=len(state);valid_errors.append(e[mask])
                    for j in range(9):per_node[j].append(e[:,j][mask[:,j]])
                    for k in range(4):per_point[k].append(e[:,:,k][valid])
    assert len(seen)==600 and frame_count==137786
    totals=describe(valid_errors)
    return dict(archive_sha=REFERENCE,episodes=len(seen),frames=frame_count,frame_id_mismatch=0,mask_mismatch=0,
                source='LeRobot raw state cast to float32, FK arithmetic in float64, metric coordinates cast to float32',all=totals,
                per_node={k:describe(v) for k,v in per_node.items()},per_point={k:describe(v) for k,v in per_point.items()},worst=worst,
                accepted=totals['median_mm']<.05 and totals['p999_mm']<.5 and totals['max_mm']<=.5)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=audit(a.data_root,a.archive)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2))
    print(result['all'],result['worst'],flush=True)
    if not result['accepted']:raise SystemExit('FK verification failed')
