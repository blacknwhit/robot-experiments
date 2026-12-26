"""One JAX process per Linux node. No cluster-specific scheduler or credentials."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from fetch import TASKS
from materialize import ROOT, verify

MODES = {
    "base": (),
    "appearance": ("--appearance",),
    "change": ("--change",),
    "both": ("--appearance", "--change"),
}
STAGES = {"gate": 2, "gate-resume": 3, "train": 100_000, "resume": 100_000}


def plan(mode, stage, *, gpus, workers, root, cache, base, run):
    if gpus not in (1, 2, 4, 8) or workers < 0 or not run or not run.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Expected 1/2/4/8 devices, nonnegative workers and a unique simple run name")
    gate = stage.startswith("gate")
    output = root / ("gate" if gate else "train")
    name = "cvpr_multitask_arx5_rtc" + "".join("_" + x[2:] for x in MODES[mode])
    cmd = [
        "--base-params",
        str(base),
        "--cache",
        str(cache),
        "--output",
        str(output),
        "--exp-name",
        run,
        "--batch-size",
        "64",
        "--fsdp-devices",
        str(gpus),
        "--num-workers",
        str(workers),
        "--num-train-steps",
        str(STAGES[stage]),
        "--log-interval",
        "1" if gate else "100",
        "--save-interval",
        "2" if gate else "1000",
        *MODES[mode],
    ]
    if stage in ("gate-resume", "resume"):
        cmd.append("--resume")
    return {
        "mode": mode,
        "stage": stage,
        "config": name,
        "batch": 64,
        "gpus": gpus,
        "batch_per_gpu": 64 // gpus,
        "seed": 42,
        "rtc_copies": 5,
        "steps": STAGES[stage],
        "next_slot": 64 * STAGES[stage],
        "destination": str(output / name / run),
        "args": cmd,
    }


def audit_cache(cache):
    doc = json.loads((cache / "index.json").read_bytes())
    if doc["views"] != ["cam_global", "cam_arm", "cam_side"] or doc["fps"] != 30:
        raise ValueError("Camera/FPS mismatch")
    by_task = {}
    keys = set()
    for entry in doc["episodes"]:
        key = entry["key"]
        if key in keys or not entry["train"] or entry["frames"] < 2:
            raise ValueError(f"Review entry {key}: full training uses each demonstration once in the index")
        keys.add(key)
        task = key.split("/")[0]
        by_task[task] = by_task.get(task, 0) + 1
    if set(by_task) != set(TASKS):
        raise ValueError(f"Not the seven-task ARX5 panel: {by_task}")
    if not (cache / "cvpr_multitask_arx5" / "norm_stats.json").is_file():
        raise FileNotFoundError("Training statistics missing")
    return by_task


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=MODES)
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--run", default="arx7-s42")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    root, base = args.root.resolve(), args.base.resolve()
    cache = (args.cache or root / "cache").resolve()
    job = plan(
        args.mode, args.stage, gpus=args.gpus, workers=args.workers, root=root, cache=cache, base=base, run=args.run
    )
    print(json.dumps(job, indent=2), flush=True)
    if args.dry_run:
        return
    runtime = root / "openpi"
    verify(runtime)
    job["episodes"] = audit_cache(cache)
    if not (base / "_METADATA").is_file():
        raise ValueError("Supply the directory containing the original JAX pi05_base/params tree")
    os.chdir(runtime)
    paths = [str(runtime / "src"), str(runtime / "packages/openpi-client/src"), str(runtime)]
    sys.path[:0] = paths
    os.environ["PYTHONPATH"] = os.pathsep.join(paths)
    os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENPI_DATA_HOME", str(root / "assets"))
    if "xla_gpu_exclude_nondeterministic_ops" not in os.environ.get("XLA_FLAGS", ""):
        os.environ["XLA_FLAGS"] = (
            os.environ.get("XLA_FLAGS", "") + " --xla_gpu_exclude_nondeterministic_ops=true"
        ).strip()
    import jax
    from scripts import train_table30 as trainer

    devices = jax.local_devices()
    if jax.process_count() != 1 or len(devices) != args.gpus or any(d.platform != "gpu" for d in devices):
        raise RuntimeError(f"Expected one process with {args.gpus} visible GPUs, got {devices}")
    job["devices"] = [d.device_kind for d in devices]
    job["commit"] = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    job["allocator"] = os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"]
    job["xla_flags"] = os.environ["XLA_FLAGS"]
    import fcntl

    logs = root / "records" / job["config"] / args.run
    logs.mkdir(exist_ok=True, parents=True)
    with (logs / "writer.lock").open("a") as writer:
        fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record = logs / f"{args.stage}-{time.time_ns()}.json"
        record.write_text(json.dumps(job, indent=2), encoding="utf8")
        print("RUN_RECORD", record, flush=True)
        sys.argv = ["train_table30", *job["args"]]
        trainer.main()
        print("COMPLETE", job["destination"], job["steps"], job["next_slot"], flush=True)


if __name__ == "__main__":
    main()
