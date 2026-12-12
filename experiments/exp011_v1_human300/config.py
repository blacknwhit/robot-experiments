"""Frozen experiment identity and native inference export descriptor."""
import json
import os
from pathlib import Path
import re
import sys

from . import ROOT, EXP010, HERE, STATS
from contract import (resolved_resources, runtime_paths, runtime_tokenizer,
                      stage_tokenizer, write_json)

RECIPE = dict(seed=42, steps=70000, schedule_steps=100000, warmup_steps=1000, global_batch=64, micro_batch=8,
              learning_rates=[2.5e-5], min_learning_rates=[2.5e-6], betas=[.9,.95], eps=1e-8, weight_decay=1e-10,
              clip_grad_norm=1., trajectory_weight=.1, trajectory_ramp=1000, data_workers=4, prefetch_factor=4,
              gradient_checkpointing='full', rolling_steps=2000, keep_rolling=2, milestone_steps=5000, smoke_steps=10)


# These release identifiers are built and verified offline, never by scanning
# model or source files in the launcher or the training ranks.
STATS_ID = "0323b84b9fd8c42391fe17e8e63f1c71c09245f8de533ba4ecb3b06792031159"
CODE_ID = (HERE / 'training_code.sha256').read_text().strip()


def configure(home, run_root, run_id, arm, smoke, resources, world):
    import yaml
    if world not in ((1,2,8) if smoke else (8,)) or arm not in ('v1','base'):
        raise ValueError('Expected 8 training GPUs, or 1/2/8 smoke GPUs')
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
             stats_sha256=STATS_ID, code_sha256=CODE_ID, policy_python=str(Path(sys.executable).absolute()),
             resource_sizes={k:Path(res[k]).stat().st_size for k in ('base_checkpoint','norm_stats','tokenizer')},
             framework_config={'framework':framework})
    if dst.exists():
        if json.loads(dst.read_bytes())!=c:
            raise ValueError('Existing run has a different configuration')
        return dst
    if any(run.iterdir()):
        raise FileExistsError('Invalid nonempty run root: '+str(run))
    stage_tokenizer(c,run)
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
