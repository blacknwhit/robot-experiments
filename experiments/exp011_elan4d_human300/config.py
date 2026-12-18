"""Frozen experiment identity and native inference export descriptor."""

import json
import os
from pathlib import Path
import re
import sys

from . import ROOT, HERE, STATS
from contract import resolved_resources, runtime_paths, runtime_tokenizer, stage_tokenizer, write_json

ARMS = ("ours_ELAN4D", "ELAN4D")
FACTORY = "elan4d.adapter:create"
# Use the same bucket layout on the first update after resume as on later updates.
# With PyTorch 2.7, automatic bucket rebuilding changed Adam moments in our
# eight-rank replay. The dynamic traversal is intentional even if all grads exist.
DDP_OPTIONS = dict(
    broadcast_buffers=False,
    gradient_as_bucket_view=True,
    bucket_cap_mb=64,
    find_unused_parameters=True,
)
RECIPE = dict(
    seed=42,
    steps=75000,
    ema_start=0,
    ema_decay=0.999,
    schedule_steps=100000,
    warmup_steps=1000,
    global_batch=64,
    micro_batch=8,
    learning_rates=[3.75e-6, 6.25e-6, 2.5e-5, 2.5e-5],
    min_learning_rates=[3.75e-7, 6.25e-7, 2.5e-6, 2.5e-6],
    betas=[0.9, 0.95],
    eps=1e-8,
    weight_decay=1e-10,
    clip_grad_norm=1.0,
    decay_start=50000,
    prefetch_factor=4,
    gradient_checkpointing="full",
    rolling_steps=500,
    export_steps=[10000, 20000, 35000, 50000, 70000, 75000],
    keep_rolling=2,
    milestone_steps=5000,
    smoke_steps=10,
)


# These release identifiers are built and verified offline, never by scanning
# model or source files in the launcher or the training ranks.
STATS_ID = "e3d39bd4cbfbd97567cddd9487a7a3755d27e7e7d7b5405116059f125f2e0fac"
CODE_ID = (HERE / "training_code.sha256").read_text().strip()


def recipe(arm, world):
    if arm not in ARMS or world not in (1, 2, 4, 8):
        raise ValueError("Expected ours_ELAN4D or ELAN4D on 1/2/4/8 GPUs")
    ours = arm == "ours_ELAN4D"
    return dict(
        RECIPE,
        arm=arm,
        world=world,
        accumulation=8 // world,
        data_workers=8 if world == 1 else 4,
        trajectory_frame="instant_arm_initial_base" if ours else "instant_arm_dense_m",
        trajectory_weight=0.08 if ours else 0.1,
        end_weight=0.04 if ours else 0.1,
        trajectory_ramp=1000 if ours else 1,
    )


def configure(home, run_root, run_id, arm, smoke, resources, world):
    import yaml

    settings = recipe(arm, world)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", run_id):
        raise ValueError("Invalid run ID")
    home, run = Path(home).resolve(), (Path(run_root) / run_id).resolve()
    if run.is_relative_to(home) or home.is_relative_to(run):
        raise ValueError("Read-only references and run directories must be separate")
    os.makedirs(run, exist_ok=True)
    dst = run / "config.json"
    res = resolved_resources(home, resources)
    framework = yaml.safe_load((ROOT / "configs/baseline.yaml").read_text(encoding="utf8"))["framework"]
    framework["pi05"].update(
        init_checkpoint=res["base_checkpoint"],
        assets_dir=str(Path(res["norm_stats"]).parent),
        openpi_root=str(ROOT / "runtimes/baseline/playground/Code/openpi_robocasa365"),
        gradient_checkpointing=False,
    )
    c = dict(
        settings,
        schema="exp011_elan4d_human300",
        run=str(run),
        run_id=run_id,
        smoke=smoke,
        resources=res,
        stats=str(STATS),
        rows_sha256=json.loads(STATS.read_bytes())["selected_rows_sha256"],
        stats_sha256=STATS_ID,
        code_sha256=CODE_ID,
        policy_python=str(Path(sys.executable).absolute()),
        resource_sizes={
            k: Path(res[k]).stat().st_size for k in ("base_checkpoint", "norm_stats", "tokenizer")
        },
        framework_config={"framework": framework},
    )
    if dst.exists():
        if json.loads(dst.read_bytes()) != c:
            raise ValueError("Existing run has a different configuration")
        return dst
    if any(run.iterdir()):
        raise FileExistsError("Invalid nonempty run root: " + str(run))
    stage_tokenizer(c, run)
    write_json(dst, c, exclusive=True)
    return dst


def model_spec(c, step, python, export_dir, version):
    tokenizer = runtime_tokenizer(export_dir)
    return dict(
        format="robot_eval_model_spec_v1",
        model_id=f"human300-{c['arm']}-{step}-{version}",
        factory=FACTORY,
        config="inference.yaml",
        checkpoint="model.safetensors",
        policy_python=python,
        python_paths=[str(ROOT / "scripts"), *map(str, runtime_paths())],
        source_roots=[
            dict(path=str(ROOT / "runtimes"), include=["baseline/**/*.py", "elan4d/**/*.py"]),
            dict(path=str(ROOT / "scripts"), include=["robot_eval/**/*.py", "strict_state_loader.py"]),
        ],
        assets=dict(norm_stats=c["resources"]["norm_stats"], tokenizer=str(tokenizer)),
        options={},
        environment={"OPENPI_DATA_HOME": str(tokenizer.parents[1])},
        backend="native",
        backend_version="model_native_v1",
        state_mode="stateless",
        rng_mode="explicit_per_request",
        max_concurrency=1,
    )


def draw_seed(seed, iteration, rank, accumulation, micro):
    """Preserve the original two-rank streams for eight consecutive microbatches."""
    group, index = divmod(rank * accumulation + micro, 4)
    return seed + iteration * 8192 + group * 256 + index
