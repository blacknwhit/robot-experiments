"""Frozen experiment identity and native inference export descriptor."""
import json
import os
from pathlib import Path
import re
import sys

from . import ROOT, EXP010, HERE, STATS
from scope import object_hash, sha
from contract import code_hash as shared_hash
from contract import (BASE_SHA, NORM_SHA, TOKENIZER_SHA, resolved_resources, runtime_paths, runtime_tokenizer,
                      stage_tokenizer, write_json)

RECIPE = dict(seed=42, steps=70000, schedule_steps=100000, warmup_steps=1000, global_batch=64, micro_batch=8,
              learning_rates=[2.5e-5], min_learning_rates=[2.5e-6], betas=[.9,.95], eps=1e-8, weight_decay=1e-10,
              clip_grad_norm=1., trajectory_weight=.1, trajectory_ramp=1000, data_workers=4, prefetch_factor=4,
              gradient_checkpointing='full', rolling_steps=2000, keep_rolling=2, milestone_steps=5000, smoke_steps=10)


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
    if (sha(STATS)!='0323b84b9fd8c42391fe17e8e63f1c71c09245f8de533ba4ecb3b06792031159'
            or stats['selection_reference_sha256']!=sha(ref)
            or rows!=stats['selected_rows_sha256'] or rows!=selection['selected_rows_sha256']
            or stats['nodes']!=[0,1,2,3,4,5,10,25,50] or stats['episodes']!=30000
            or stats['valid_start_counts']!=selection['valid_start_counts']):
        raise ValueError('Wrong Human300 statistics')
    scale=np.asarray(stats['scale'])
    if scale.shape!=(9,16) or not np.isfinite(scale).all() or not (scale>0).all():
        raise ValueError('Invalid scale')


def verify(c, deep=False):
    for field, value in RECIPE.items():
        if c.get(field) != value:
            raise ValueError('Recipe differs: '+field)
    if (c['arm'] not in ('base','v1') or c['world'] not in ((1,8) if c['smoke'] else (8,))
            or c['world']*c['accumulation']*c['micro_batch']!=64):
        raise ValueError('Invalid experiment or device topology')
    if c['code_sha256']!=code_hash() or Path(c['stats'])!=STATS or c['stats_sha256']!=sha(STATS):
        raise ValueError('Changed source or frozen data assets')
    verify_stats(c['rows_sha256'])
    for key, expected in [('base_checkpoint',BASE_SHA),('norm_stats',NORM_SHA),('tokenizer',TOKENIZER_SHA)]:
        path = Path(c['resources'][key])
        if path.stat().st_size!=c['resource_sizes'][key] or (deep and sha(path)!=expected):
            raise ValueError('Resource differs: '+key)
    if sha(runtime_tokenizer(c['run'])) != TOKENIZER_SHA:
        raise ValueError('Local tokenizer changed')


def configure(home, run_root, run_id, arm, smoke, resources, world):
    import yaml
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}',run_id):
        raise ValueError('Invalid run ID')
    home, run = Path(home).resolve(), (Path(run_root)/run_id).resolve()
    if run.is_relative_to(home) or home.is_relative_to(run):
        raise ValueError('Read-only references and run directories must be separate')
    os.makedirs(run,exist_ok=True)
    dst = run/'config.json'
    res = resolved_resources(home,resources)
    framework = yaml.safe_load((ROOT/'configs/baseline.yaml').read_text(encoding='utf8'))['framework']
    framework['pi05'].update(init_checkpoint=res['base_checkpoint'],assets_dir=str(Path(res['norm_stats']).parent),
                             openpi_root=str(ROOT/'runtimes/baseline/playground/Code/openpi_robocasa365'),gradient_checkpointing=False)
    c = dict(RECIPE, schema='exp011_v1_human300', run=str(run), run_id=run_id, arm=arm, smoke=smoke, world=world,
             accumulation=8//world, resources=res, stats=str(STATS),
             rows_sha256=json.loads(STATS.read_bytes())['selected_rows_sha256'],
             stats_sha256=sha(STATS), code_sha256=code_hash(), policy_python=str(Path(sys.executable).absolute()),
             resource_sizes={k:Path(res[k]).stat().st_size for k in ('base_checkpoint','norm_stats','tokenizer')},
             framework_config={'framework':framework})
    if dst.exists():
        if json.loads(dst.read_bytes())!=c:
            raise ValueError('Existing run has a different configuration')
        verify(c)
        return dst
    if any(run.iterdir()):
        raise FileExistsError('Invalid nonempty run root: '+str(run))
    stage_tokenizer(c,run)
    verify(c,deep=True)
    write_json(dst,c,exclusive=True)
    return dst


def model_spec(c, step, python, export_dir):
    tokenizer = runtime_tokenizer(export_dir)
    return dict(format='robot_eval_model_spec_v1',model_id=f"human300-{c['arm']}-{step}",factory='robot_eval.pi05:create',
                config='inference.yaml',checkpoint='model.safetensors',policy_python=python,
                python_paths=[str(ROOT/'scripts'),*map(str,runtime_paths())],
                source_roots=[dict(path=str(ROOT/'runtimes'),include=['baseline/**/*.py']),
                              dict(path=str(ROOT/'scripts'),include=['robot_eval/**/*.py','strict_state_loader.py'])],
                assets=dict(norm_stats=c['resources']['norm_stats'],tokenizer=str(tokenizer)),
                options={},environment={'OPENPI_DATA_HOME':str(tokenizer.parents[1])},
                backend='native',backend_version='model_native_v1',state_mode='stateless',rng_mode='explicit_per_request',max_concurrency=1)
