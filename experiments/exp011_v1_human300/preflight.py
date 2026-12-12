"""Run outside training, once per checkout and from the result checker."""
import json
from pathlib import Path

from . import EXP010, ROOT, HERE, STATS
from .config import CODE_ID, STATS_ID, RECIPE
from contract import code_hash as shared_hash, runtime_tokenizer, TOKENIZER_SHA
from scope import object_hash, sha


def code_hash():
    if shared_hash() != (EXP010/'assets/training_code.sha256').read_text().strip():
        raise ValueError('EXP-010 shared sources changed')
    paths = [HERE/x for x in ('__init__.py','worker.py','config.py','data.py','run.py','stats.py')] + list((ROOT/'runtimes/vlm_traj_v1').glob('*.py'))
    paths += [EXP010/'assets/training_code.sha256', ROOT/'scripts/robot_eval/pi05.py']
    return object_hash({p.relative_to(ROOT).as_posix():sha(p) for p in paths})


def verify_stats(rows):
    import numpy as np
    stats=json.loads(STATS.read_bytes())
    ref=EXP010/'assets/stats_R_300.json'
    selection=json.loads(ref.read_bytes())
    if (sha(STATS)!=STATS_ID
            or stats['selection_reference_sha256']!=sha(ref)
            or rows!=stats['selected_rows_sha256'] or rows!=selection['selected_rows_sha256']
            or stats['nodes']!=[0,1,2,3,4,5,10,25,50] or stats['episodes']!=30000
            or stats['valid_start_counts']!=selection['valid_start_counts']):
        raise ValueError('Wrong Human300 statistics')
    scale=np.asarray(stats['scale'])
    if scale.shape!=(9,16) or not np.isfinite(scale).all() or not (scale>0).all():
        raise ValueError('Invalid scale')


def verify(c):
    for field, value in RECIPE.items():
        if c.get(field) != value:
            raise ValueError('Recipe differs: '+field)
    if (c['arm'] not in ('base','v1') or c['world'] not in ((1,2,8) if c['smoke'] else (8,))
            or c['world']*c['accumulation']*c['micro_batch']!=64):
        raise ValueError('Invalid experiment or device topology')
    if c['code_sha256']!=code_hash() or Path(c['stats'])!=STATS or c['stats_sha256']!=sha(STATS):
        raise ValueError('Changed source or frozen data assets')
    verify_stats(c['rows_sha256'])
    for key in ('base_checkpoint','norm_stats','tokenizer'):
        path = Path(c['resources'][key])
        if path.stat().st_size!=c['resource_sizes'][key]:
            raise ValueError('Resource differs: '+key)
    if sha(runtime_tokenizer(c['run'])) != TOKENIZER_SHA:
        raise ValueError('Local tokenizer changed')


if __name__=='__main__':
    verify_stats(json.loads(STATS.read_bytes())['selected_rows_sha256'])
    if code_hash()!=CODE_ID:
        raise ValueError('EXP-011 source files differ from the release')
    print('Verified EXP-011 sources and 16D statistics')
