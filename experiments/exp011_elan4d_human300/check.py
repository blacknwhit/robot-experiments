"""Audit a sealed run, optionally replay steps 6–10 of the dedicated smoke."""

import argparse
import fcntl
import json
import math
from pathlib import Path
from statistics import median

from .preflight import verify
from .run import launch
from .config import FACTORY
from contract import write_json
from scope import object_hash


def read(path):
    return json.loads(path.read_bytes())


def state_hashes(directory):
    import torch
    from check_cold import leaves

    marker = read(directory / "COMPLETE.json")
    proof = dict(leaves(marker["state"], "schedule"))
    for name, entry in marker["files"].items():
        file = directory / name
        if file.stat().st_size != entry["bytes"]:
            raise ValueError("Truncated state")
        value = torch.load(file, map_location="cpu", mmap=True, weights_only=not name.startswith("rng-"))
        if name == "adam.pt":
            if len(value["param_groups"]) != 4 or not value["state"]:
                raise ValueError("Missing optimizer state")
            for slot in value["state"].values():
                if slot["exp_avg"].dtype != torch.float32 or slot["exp_avg_sq"].dtype != torch.float32:
                    raise ValueError("Expected FP32 moments")
        proof.update(leaves(value, name))
        del value
    return proof


def audit(run, c, version="raw"):
    from .full_state import inspect_checkpoint
    from robot_eval.spec import load_spec
    from safetensors import safe_open

    stop = c["smoke_steps"] if c["smoke"] else c["steps"]
    fp = object_hash(c)
    checkpoint = run / f"checkpoints/step_{stop:07d}"
    export = (run / "ema" if version == "ema" else run) / f"exports/step_{stop:07d}"
    finished = read(run / "FINISHED.json")
    marker = inspect_checkpoint(checkpoint, fp, c["world"])
    ready = read(export / "COMPLETE.json")
    if (
        finished != dict(arm=c["arm"], step=stop, next_sample=stop * 64, config_sha256=fp)
        or marker["state"]["next_sample"] != stop * 64
        or marker["stats_sha256"] != c["stats_sha256"]
        or ready["config_sha256"] != fp
        or ready["cursor"] != stop * 64
        or ready["step"] != stop
        or ready["full_state_keys"] != 921
        or ready["factory"] != FACTORY
    ):
        raise ValueError("Inconsistent final state")
    for f, n in ready["files"].items():
        if (export / f).stat().st_size != n:
            raise ValueError("Truncated export " + f)
    spec = load_spec(export / "model_spec.json")
    spec.source_files()
    spec.asset_files()
    expected_id = f"human300-{c['arm']}-{stop}-{version}"
    if (
        spec.data["model_id"] != expected_id
        or spec.checkpoint != export / "model.safetensors"
        or spec.factory != ready["factory"]
    ):
        raise ValueError("Model spec is not bound to this export")
    # The clean 812-tensor OpenPI file elides the tied embedding. Compare the
    # native framework's 813-key name/dtype/shape signature instead.
    with safe_open(str(spec.checkpoint), framework="pt", device="cpu") as out:
        signature = {k: [out.get_slice(k).get_dtype(), out.get_slice(k).get_shape()] for k in out.keys()}
        ctrl = {k: x for k, x in signature.items() if k.startswith("policy_model.motion_control.")}
        shapes = {
            "down.weight": [256, 1024],
            "norm.weight": [256],
            "norm.bias": [256],
            "qkv.weight": [768, 256],
            "mix.weight": [256, 256],
            "inject.weight": [1024, 256],
        }
        if ctrl != {
            f"policy_model.motion_control.{i}.{k}": ["F32", s]
            for i in range(18)
            for k, s in shapes.items()
        }:
            raise ValueError("Expected 18 complete FP32 control layers")
        native = {k: x for k, x in signature.items() if k not in ctrl}
        if (
            len(native) != 813
            or object_hash(native) != "ec96afcd0a1e442e78c5b64bf50b3a3a2bdfd24ba44c5e056111ca37a6b9497d"
        ):
            raise ValueError("Export differs from the native 813-key signature")
    rows = [json.loads(s) for s in (run / "metrics.jsonl").read_text().splitlines()]
    if rows[-1]["step"] != stop or any(
        r["next_sample"] != 64 * r["step"]
        or not all(math.isfinite(x) for x in (r["action_loss"], r["grad_norm"], *r["lrs"]))
        for r in rows
    ):
        raise ValueError("Invalid metrics")
    if c["smoke"] and [r["step"] for r in rows] != list(range(1, stop + 1)):
        raise ValueError("Incomplete smoke metrics")
    if c["smoke"] and not read(run / "isolation.json")["accepted"]:
        raise ValueError("Isolation probe incomplete")
    if not all(math.isfinite(r["trajectory_loss"]) and r["trajectory_loss"] >= 0 for r in rows):
        raise ValueError("Unexpected trajectory branch")
    report = dict(
        arm=c["arm"],
        world=c["world"],
        smoke=c["smoke"],
        step=stop,
        cursor=stop * 64,
        stats_sha256=c["stats_sha256"],
        code_sha256=c["code_sha256"],
        native_signature_keys=813,
        deployed_keys=921,
        model_spec_checked=True,
        checkpoint_bytes=marker["bytes"],
        rng_files=c["world"],
        peak_allocated_gib=max(r["peak_allocated_gib"] for r in rows),
        median_logged_step_s=median(r["sec_per_step"] for r in rows[1:]),
        action_first_last=[rows[j]["action_loss"] for j in (0, -1)],
        trajectory_first_last=[rows[j]["trajectory_loss"] for j in (0, -1)],
    )
    return report, rows


def replay(run, c):
    if not c["smoke"] or c["smoke_steps"] != 10:
        raise ValueError("Cold verification is restricted to a dedicated 10-step smoke")
    held = run / "continuous"
    if held.exists():
        raise FileExistsError(
            "This smoke already has a retained reference. Inspect it or use a fresh smoke root."
        )
    _, reference = audit(run, c)
    from .full_state import inspect_checkpoint

    inspect_checkpoint(run / "checkpoints/step_0000005", object_hash(c), c["world"])
    held.mkdir()
    ranks = [f"last_start_rank{i}.json" for i in range(c["world"])]
    for f in (
        "checkpoints/step_0000010",
        "exports/step_0000010",
        "ema/exports/step_0000010",
        "FINISHED.json",
        *ranks,
        "metrics.jsonl",
    ):
        dest = held / f
        dest.parent.mkdir(parents=True, exist_ok=True)
        (run / f).rename(dest)
    lines = (held / "metrics.jsonl").read_bytes().splitlines(keepends=True)
    (run / "metrics.jsonl").write_bytes(b"".join(lines[:5]))
    launch(run / "config.json")
    result, actual = audit(run, c)
    audit(run, c, "ema")
    starts = [read(held / name) for name in ranks]
    resumes = [read(run / name) for name in ranks]
    if (
        any(r["step"] != 0 for r in starts)
        or any(r["step"] != 5 or r["next_sample"] != 320 for r in resumes)
        or len({r["pid"] for r in starts + resumes}) != 2 * c["world"]
    ):
        raise ValueError("Missing cross-process resume")
    result["verified_resume_ranks"] = len(resumes)
    first, cold = starts[0], resumes[0]
    for a, b in zip(reference[5:], actual[5:]):
        if any(
            a[k] != b[k]
            for k in ("action_loss", "trajectory_loss", "grad_norm", "lrs", "next_sample", "norms")
        ):
            raise ValueError(f"Replay mismatch at {a['step']}")
    hashes = state_hashes(held / "checkpoints/step_0000010")
    if hashes != state_hashes(run / "checkpoints/step_0000010"):
        raise ValueError("Final logical state mismatch")
    result.update(
        restore_step=5,
        continuous_pid=first["pid"],
        resumed_pid=cold["pid"],
        identical_metrics_steps=[6, 7, 8, 9, 10],
        equal_leaves=len(hashes),
        logical_sha256=object_hash(hashes),
        continuous_median_s=median(r["sec_per_step"] for r in reference[1:]),
        continuous_peak_allocated_gib=max(r["peak_allocated_gib"] for r in reference),
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--cold", action="store_true")
    a = p.parse_args()
    run = a.run.resolve()
    c = read(run / "config.json")
    if run != Path(c["run"]):
        raise ValueError("Use the original run path")
    with (run.parent / (run.name + ".launcher.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify(c)
        result = {key: audit(run, c, key)[0] for key in ("raw", "ema")}
        if a.cold:
            result["cold"] = replay(run, c)
        result["accepted"] = True
        write_json(run / ("COLD.json" if a.cold else "CHECKED.json"), result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
