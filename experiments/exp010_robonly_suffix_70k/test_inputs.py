"""Exercise the public H/E configuration and the real short-episode boundary."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from contract import EXP, ROOT, ASSET, sha
from prepare import configure, verify
from scope import groups, read_states, selected, object_hash

sys.path.insert(0,str(ROOT/'runtimes'))
from robonly_suffix.kinematics import encode, window_xyz, NODES
from robot_eval.spec import load_spec


def mock_roots():
    with tempfile.TemporaryDirectory() as tmp:
        h=Path(tmp)/'H'
        e=Path(tmp)/'E'
        tokenizer=h/'cache/openpi/big_vision/paligemma_tokenizer.model'
        tokenizer.parent.mkdir(parents=True)
        tokenizer.write_bytes(b'path resolution fixture')
        cfg=configure(h,e,'r300',8,'formal')
        record=json.loads(cfg.read_bytes())
        preview=cfg.with_name('model_spec.json')
        resolved=load_spec(preview)
        hashes=[sha(cfg),sha(preview)]
        try:
            configure(h,e,'r300',8,'formal')
        except FileExistsError:
            pass
        else:
            raise AssertionError('Overwrote an occupied experiment')
        assert hashes==[sha(cfg),sha(preview)]
        assert record['steps']==70000 and record['accumulation']==1 and record['global_batch']==64
        from windows import loader
        slots = []
        for rank in range(8):
            data = loader(record, 0, 2, rank)
            assert (data.batch_size, data.num_workers, data.prefetch_factor) == (8, 4, 4)
            first, second = list(data.batch_sampler)
            assert second == [i + 64 for i in first]
            slots.extend(first)
        assert sorted(slots) == list(range(64))
        assert record['stats_sha256']==sha(ASSET) and resolved.factory=='robonly_suffix.adapter:create'
        assert resolved.checkpoint==e/'r300/exports/step_0070000/model.safetensors'
        assert resolved.assets['trajectory_stats']==ASSET and resolved.assets['source_tokenizer']==tokenizer
        scratch_copy=resolved.assets['tokenizer']
        assert scratch_copy.is_relative_to(e) and not scratch_copy.samefile(tokenizer)
        assert sha(scratch_copy)==sha(tokenizer)
        files=resolved.source_files()
        assert ROOT/'runtimes/robonly_suffix/adapter.py' in files.values()
        return dict(world=8,global_batch=64,stop=70000,factory=resolved.factory,
                    source_files=len(files),overwrite_rejected=True,occupied_files_preserved=True)


def short_episodes(data_root):
    rows,meta=selected(data_root)
    stats=json.loads(ASSET.read_bytes())
    assert object_hash(rows)==stats['selected_rows_sha256'] and meta==stats['metadata_sha256']
    short=[row for row in rows if row['length']<50]
    assert len(short)==4
    result=[]
    for shard,entries in groups(short):
        for row,states in read_states(data_root,shard,entries):
            xyz,valid=window_xyz(states)
            expected=np.arange(len(states))[:,None]+NODES<len(states)
            np.testing.assert_array_equal(valid,expected)
            y=encode(xyz,valid,stats)
            assert np.isfinite(y).all() and (y[~valid]==0).all()
            assert valid[-1].sum()==1 and np.all(valid[:,0])
            result.append(dict(task=row['task_name'],episode=row['source_episode_index'],
                               length=len(states),last_valid_scalars=12,encoded_finite=True))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-root',type=Path)
    args=parser.parse_args()
    evidence={'configure':mock_roots(),'stats':verify()}
    if args.data_root:
        evidence['short_episodes']=short_episodes(args.data_root)
    print(json.dumps(evidence))
