"""Fit EXP-011 scales on exactly the EXP-010 Human300 source rows, without rendering."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from . import EXP010
import pyarrow.parquet as pq
from scope import groups, selected, object_hash, sha
from vlm_traj_v1.kinematics import NODES, episode_geometry, metric_node


def episodes(root, path, entries):
    proof = SOURCE_LOCK[path]
    f = root / path
    if f.stat().st_size != proof['bytes'] or sha(f) != proof['sha256']:
        raise ValueError('Frozen numeric shard differs: '+path)
    data = pq.read_table(f, columns=['episode_index', 'frame_index', 'timestamp', 'observation.state', 'action'], memory_map=True)
    ids = data['episode_index'].to_numpy()
    frames, times = data['frame_index'].to_numpy(), data['timestamp'].to_numpy()
    state = data['observation.state'].combine_chunks().flatten().to_numpy().reshape(-1, 16)
    actions = data['action'].combine_chunks().flatten().to_numpy().reshape(-1, 12)
    if np.any(ids[1:] < ids[:-1]):
        raise ValueError('Nonmonotone episode IDs: '+path)
    for row in entries:
        lo, hi = np.searchsorted(ids, [row['episode_index'], row['episode_index'] + 1])
        t = np.arange(row['length'])
        if hi-lo != len(t) or not np.array_equal(frames[lo:hi], t) or not np.allclose(times[lo:hi], t/20, atol=1e-5):
            raise ValueError('Misaligned raw state/action rows: '+str(row['episode_index']))
        yield row, state[lo:hi], actions[lo:hi, 4]


SOURCE_LOCK = json.loads((EXP010/'assets/numeric_sources.json').read_bytes())


def fit(root, scratch):
    records, metadata = selected(root)
    selection = EXP010/'assets/stats_R_300.json'
    lock = json.loads(selection.read_bytes())
    if metadata != lock['metadata_sha256'] or object_hash(records) != lock['selected_rows_sha256']:
        raise ValueError('Human300 data identity mismatch')
    counts = lock['valid_start_counts']
    scratch.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(scratch).free < sum(counts)*64:
        raise OSError('Provide at least 16 GB free local scratch')
    scales = np.full((9,16), .02, dtype=np.float64)
    bounds = np.empty((2,9,12))
    active_counts = []
    control = 0
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        maps = []
        try:
            for j, count in enumerate(counts):
                maps.append(np.memmap(Path(tmp)/str(j), mode='w+', dtype='f4', shape=(16,count)))
            cursors = np.zeros(9, dtype=np.int64)
            shards = groups(records)
            for i,(path,entries) in enumerate(shards,1):
                for _, states, modes in episodes(root,path,entries):
                    control += int((modes==1).sum())
                    geometry = episode_geometry(states)
                    for j,k in enumerate(NODES):
                        n = max(len(states)-k,0)
                        if not n:
                            continue
                        start = cursors[j]
                        maps[j][:,start:start+n] = metric_node(geometry,np.arange(n),k).T
                        cursors[j] += n
                if i % 10 == 0 or i == len(shards):
                    print(f'Checked {i}/{len(shards)} source shards', flush=True)
            np.testing.assert_array_equal(cursors,counts)
            for j,values in enumerate(maps):
                active = np.max(np.abs(values[12:]),axis=0) > .001
                active_counts.append(int(active.sum()))
                if (j == 0) != (active_counts[-1] == 0):
                    raise ValueError('Invalid active-base mask')
                for c in range(16):
                    if c < 12:
                        bounds[:,j,c] = np.quantile(values[c],[.01,.99])
                        scales[j,c] = max(.02 if not j else .005,np.quantile(np.abs(values[c]),.99))
                    elif j:
                        scales[j,c] = max(.02,np.quantile(np.abs(values[c,active]),.99))
                    if not np.isfinite(values[c]).all():
                        raise ValueError(f'Nonfinite labels at {j},{c}')
                print(f'k={NODES[j]} valid={counts[j]} active={active_counts[-1]}',flush=True)
        finally:
            for mapped in maps:
                mapped._mmap.close()
    if not np.isfinite(scales).all() or not (scales>0).all():
        raise ValueError('Invalid scale')
    return dict(schema='exp011_v1_human300', normalization='x / scale, no clipping', units='metres',
                tasks=300, episodes=len(records), frames=counts[0], nodes=NODES.tolist(),
                selected_rows_sha256=object_hash(records), metadata_sha256=metadata,
                selection_reference_sha256=sha(selection), revisions=lock['revisions'],
                valid_start_counts=counts, base_active_start_counts=active_counts,
                control_plus_one=control, scale=scales.tolist(), arm_q01=bounds[0].tolist(),
                arm_q99=bounds[1].tolist())


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data-root',required=True,type=Path)
    cli.add_argument('--scratch',required=True,type=Path)
    cli.add_argument('--out',required=True,type=Path)
    args=cli.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    data=fit(args.data_root.resolve(),args.scratch)
    with args.out.open('x',encoding='utf8',newline='\n') as f:
        json.dump(data,f,sort_keys=True,indent=2,allow_nan=False)
        f.write('\n')
    print(sha(args.out))
