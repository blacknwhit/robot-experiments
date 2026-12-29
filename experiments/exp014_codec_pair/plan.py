"""Pin the training order and shared numeric columns. No video files are read."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from collections import Counter
import numpy as np

from . import (TEN, ELEVEN, SOURCE_ID, SLOT_ID, STEPS, SMOKE_STEPS, SMOKE_ROWS,
               BATCH, SEED, require)

TASK_FILES = {
    'robocasa365-pretrain-atomic': '49be42103606d159561601b4f31cf080fe714937ae5207638ebd4ca56f945bfb',
    'robocasa365-pretrain-composite': '0c6b47aeeeff4ec9eb2b58b166352e74f29576d34bc82f28f9a570f373e9845e'
}
FILES = ('episodes.json', 'slots.npy', 'keep.npy', 'state.npy', 'action.npy', 'lang.npy', 'text.json')


def read(file):
    return json.loads(Path(file).read_bytes())


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fingerprint(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def dump(path, v):
    with path.open('x', encoding='utf8') as f:
        json.dump(v, f, sort_keys=True, allow_nan=False, ensure_ascii=False)


def mapping(rows, n):
    # Use the native per-slot RNG. A four-demo *smoke* has a restricted population.
    from experiments import exp011_v1_human300  # registers the frozen EXP-010 scripts
    from windows import WindowDataset, native_sample_step
    ds = WindowDataset(dict(seed=SEED, resources={'data_root': '.'}))
    ds.bind_sampler(rows)
    draw = native_sample_step()
    ids = {(row['dataset_name'], row['episode_index']): i for i, row in enumerate(rows)}
    require(len(ids) == len(rows) <= 65535 and max(r['length'] for r in rows) < 65536, 'index range')
    slots = np.empty((n, 2), dtype='<u2')
    for i in range(n):
        d, e, t = draw(ds, i)
        slots[i] = ids[d.name, int(e)], int(t)
    return slots


def pin(data, dest, smoke):
    import pyarrow.parquet as pq
    from experiments import exp011_v1_human300
    from scope import selected, groups
    rows, meta_hash = selected(data)
    require(fingerprint(rows) == SOURCE_ID, 'not the pinned Human300 population')
    require(meta_hash == read(ELEVEN/'stats_v1_300.json')['metadata_sha256'], 'episode file mismatch')
    if smoke:
        rows = [rows[i] for i in SMOKE_ROWS]
    count = SMOKE_STEPS if smoke else STEPS
    slots = mapping(rows, count * BATCH)
    slot_id = hashlib.sha256(slots.tobytes()).hexdigest()
    if not smoke:
        require(slot_id == SLOT_ID, 'native sampler drift: check revisions and NumPy')
    starts = np.r_[0, np.cumsum([x['length'] for x in rows], dtype=np.int64)]
    n = int(starts[-1])
    keep = np.zeros(n, dtype=np.bool_)
    idx, frame = slots.T
    require(np.all(frame < np.diff(starts)[idx]), 'frame outside trajectory')
    keep[starts[idx] + frame] = True
    total = int(keep.sum())
    if not smoke:
        require(n == 27815381 and total == 1838392, 'wrong sampling horizon')
    for j, row in enumerate(rows):
        row.update(row=j, start=int(starts[j]), n_keep=int(keep[starts[j]:starts[j+1]].sum()))
        require(row['n_keep'] > 0, 'demo omitted')
    dump(dest/'episodes.json', rows)
    np.save(dest/'slots.npy', slots, allow_pickle=False)
    np.save(dest/'keep.npy', keep, allow_pickle=False)
    locks = read(TEN/'assets/numeric_sources.json')
    text = []
    lookup = {}
    for name, expected in TASK_FILES.items():
        f = data/name/'meta/tasks.parquet'
        require(sha(f) == expected, 'task text table changed')
        lookup[name] = {}
        for t in pq.read_table(f).to_pylist():
            lookup[name][t['task_index']] = len(text)
            text.append(t['task'])
    dump(dest/'text.json', text)
    def mm(name, dtype, shape):
        return np.lib.format.open_memmap(dest/(name+'.npy'), mode='w+', dtype=dtype, shape=shape)
    state, action, lang = mm('state', '<f4', (n, 16)), mm('action', '<f4', (n, 12)), mm('lang', '<i4', (n,))
    processed = 0
    for file, pieces in groups(rows):
        require(sha(data/file) == locks[file]['sha256'], 'numeric source changed: '+file)
        col = 'annotation.human.task_description'
        tab = pq.read_table(data/file, columns=['index','frame_index','timestamp','episode_index',
                                               'observation.state','action',col])
        require(not any(a.null_count for a in tab.columns), 'null in numeric columns')
        indices, frames, ts, episodes = [tab[k].to_numpy() for k in tab.column_names[:4]]
        require(np.all(np.diff(indices) == 1), 'noncontiguous dataset indexes')
        obs, act = [tab[k].combine_chunks().flatten().to_numpy().reshape(len(tab), dim)
                    for k, dim in [('observation.state',16), ('action',12)]]
        labels = np.asarray(tab[col].to_pylist()).reshape(len(tab))
        for row in pieces:
            j, m = row['start'], row['length']
            i = row['dataset_from_index'] - int(indices[0])
            s = slice(i, i+m)
            require(i >= 0 and i+m <= len(tab) and row['dataset_to_index'] == row['dataset_from_index']+m
                    and np.all(episodes[s] == row['episode_index']) and np.array_equal(frames[s], np.arange(m))
                    and np.max(np.abs(ts[s].astype('f8')-np.arange(m)/20)) < .0001, 'time misalignment')
            require(np.isfinite(obs[s]).all() and np.isfinite(act[s]).all(), 'nonfinite action or state')
            state[j:j+m], action[j:j+m] = obs[s], act[s]
            words = lookup[row['dataset_name']]
            uniques, inverse = np.unique(labels[s], return_inverse=True)
            lang[j:j+m] = np.array([words[int(z)] for z in uniques])[inverse.reshape(-1)]
            processed += m
    require(processed == n, 'incomplete numeric table')
    for a in [state, action, lang]:
        a.flush()
    return dict(schema=1, source=SOURCE_ID, smoke=smoke, steps=count, seed=SEED,
                slots_sha256=slot_id, episodes=len(rows), timepoints=n, selected=total,
                files={k:sha(dest/k) for k in FILES})


def verify(folder, deep=False):
    plan = read(folder/'PLAN.json')
    smoke = plan['smoke']
    require(isinstance(smoke, bool) and plan['schema'] == 1 and plan['seed'] == SEED
            and plan['source'] == SOURCE_ID and set(plan['files']) == set(FILES), 'plan header')
    require((plan['episodes'], plan['steps']) == ((4,SMOKE_STEPS) if smoke else (30000,STEPS)), 'scope')
    if not smoke:
        require(plan['slots_sha256'] == SLOT_ID and plan['selected'] == 1838392, 'full plan drift')
    for name, sig in plan['files'].items():
        if deep or name in ('episodes.json','slots.npy','keep.npy','text.json'):
            require(sha(folder/name) == sig, 'altered input: '+name)
    return plan


def main():
    import tempfile
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    folder = a.cache.resolve()
    if not folder.exists():
        folder.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=folder.parent, prefix='prepare-') as temp:
            out = Path(temp)/'data'
            out.mkdir()
            info = pin(a.data.resolve(), out, a.smoke)
            dump(out/'PLAN.json', info)
            out.rename(folder)
    plan = verify(folder, deep=True)
    require(plan['smoke'] == a.smoke, 'use separate smoke and formal directories')
    print('PLAN_OK', json.dumps(plan, sort_keys=True))


if __name__ == '__main__':
    main()
