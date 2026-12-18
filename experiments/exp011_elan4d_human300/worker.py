"""Train ours_ELAN4D or ELAN4D with the EXP-010 full-state commit protocol."""

import argparse
from contextlib import nullcontext
import fcntl
import json
import os
from pathlib import Path
import random
import time
import uuid

import numpy as np
import pyarrow
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel

from .config import model_spec, FACTORY, recipe, draw_seed, DDP_OPTIONS

from .ema import Average
from elan4d.recipe import optimizer, coefficient
from .data import loader
from window_index import ensure_index
from scope import object_hash
from contract import executable_for_spec, stage_tokenizer, write_json
from resume_metrics import reconcile_metrics
from .full_state import barrier, broadcast, load, prune, save, select
from worker import learning_rates
from robonly_suffix.train_inputs import to_device
from robonly_suffix.training import configure_compute
from elan4d.training import Objective, make_framework, prepare_parameters


def export(framework, native_dtypes, c, step, fingerprint, avg=None):
    import yaml
    from safetensors.torch import save_file

    root = Path(c["run"]) / "exports"
    root.mkdir(parents=True, exist_ok=True)
    out = root / f"step_{step:07d}"
    if out.exists():
        old = json.loads((out / "COMPLETE.json").read_bytes())
        if old["config_sha256"] != fingerprint or any(
            (out / k).stat().st_size != v for k, v in old["files"].items()
        ):
            raise ValueError("Incomplete or incompatible export")
        return out
    temp = root / (out.name + ".tmp." + uuid.uuid4().hex)
    temp.mkdir()
    payload = {
        k: (avg.get(k, v) if avg is not None else v)
        .detach()
        .to(device="cpu", dtype=native_dtypes[k], copy=True)
        .contiguous()
        for k, v in framework.state_dict().items()
        if k in native_dtypes
    }
    if payload.keys() != native_dtypes.keys() or len(payload) != 921:
        raise ValueError("Invalid native export")
    save_file(payload, str(temp / "model.safetensors"))
    del payload
    cfg = json.loads(json.dumps(c["framework_config"]))
    cfg["framework"]["pi05"]["init_checkpoint"] = None
    (temp / "inference.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf8")
    stage_tokenizer(c, temp)
    write_json(
        temp / "model_spec.json",
        model_spec(c, step, executable_for_spec(c, temp), out, "ema" if avg is not None else "raw"),
    )
    files = {p.relative_to(temp).as_posix(): p.stat().st_size for p in temp.rglob("*") if p.is_file()}
    write_json(
        temp / "COMPLETE.json",
        dict(
            config_sha256=fingerprint,
            step=step,
            cursor=step * 64,
            files=files,
            full_state_keys=len(native_dtypes),
            factory=FACTORY,
        ),
    )
    os.replace(temp, out)
    return out


def snapshot(model, types, c, step, fp, path, world):
    export(model, types, c, step, fp)
    # Use the CPU EMA shards for intermediate exports. Never overwrite the live model.
    from .ema import partitions, values

    avg = {}
    for rank, shard in enumerate(partitions(model, world)):
        avg.update(values(path, rank, shard))
    for key, value in model.named_parameters(remove_duplicate=False):
        if key in types and key not in avg and value.requires_grad:
            avg[key] = avg[next(n for n, p in model.named_parameters() if p is value)]
    export(model, types, dict(c, run=str(Path(c["run"]) / "ema")), step, fp, avg)
    del avg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--stop", type=int, required=True)
    a = p.parse_args()
    c = json.loads(a.config.read_bytes())
    if a.stop != (c["smoke_steps"] if c["smoke"] else c["steps"]):
        raise ValueError("Wrong selected stop")
    run = Path(c["run"])
    if any(c.get(k) != v for k, v in recipe(c["arm"], c["world"]).items()):
        raise ValueError("Unexpected training configuration")
    ours = c["arm"] == "ours_ELAN4D"
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    from datetime import timedelta

    dist.init_process_group("nccl", timeout=timedelta(minutes=40))
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != c["world"] or torch.cuda.device_count() != world:
        raise ValueError("Unexpected DDP topology")
    configure_compute(False)
    random.seed(c["seed"] + rank)
    np.random.seed(c["seed"] + rank)
    torch.manual_seed(c["seed"])
    ck = run / "checkpoints"
    fingerprint = object_hash(c) if rank == 0 else None  # resume identity only
    if rank == 0:
        lock = (run / "worker.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        claim = run / "CLAIM.json"
        if claim.exists() and json.loads(claim.read_bytes())["config_sha256"] != fingerprint:
            raise ValueError("Incompatible run")
        path, manifest = select(ck, fingerprint, world, claim.exists())
        if path:
            reconcile_metrics(run, manifest["state"]["step"])
        index = ensure_index(c)
        receipt = json.loads((index / "COMPLETE.json").read_bytes())
        if (receipt["episodes"], receipt["frames"], receipt["rows_sha256"]) != (
            30000,
            27815381,
            c["rows_sha256"],
        ):
            raise ValueError("Window index identity differs")
        if not claim.exists():
            write_json(
                claim, dict(config_sha256=fingerprint, world=world, run_id=c["run_id"]), exclusive=True
            )
    else:
        path = manifest = index = None
    path, manifest, index = broadcast((str(path) if path else None, manifest, str(index)))
    c["window_index"] = index
    start = manifest["state"]["step"] if path else 0
    if start == 0 and path:
        raise RuntimeError("Invalid checkpoint")
    if start > a.stop:
        raise ValueError("Resume is after selected stop")
    batches = iter(loader(c, start, a.stop, rank)) if start < a.stop else None
    cfg = OmegaConf.create(c["framework_config"])
    if path:
        cfg.framework.pi05.init_checkpoint = None
    model = make_framework(cfg, ours, c["seed"])
    native_dtypes = prepare_parameters(model)
    vision = model.policy_model.paligemma_with_expert.paligemma.vision_tower
    vision.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    wrapped = Objective(model, ours).train()
    if c["smoke"] and start == 0 and rank == 0:
        from elan4d.aux_probe import verify

        # The probe uses no optimizer state or global randomness and reuses batch 0 below.
        from itertools import chain

        first = next(batches)
        gate = verify(wrapped, to_device(first, device))
        print("ISOLATION", gate, flush=True)
        write_json(run / "isolation.json", gate)
        batches = chain([first], batches)
    if world > 1:
        wrapped = DistributedDataParallel(wrapped, device_ids=[local_rank], **DDP_OPTIONS)
    opt = optimizer(model, c)
    if path:
        restored = load(Path(path), manifest, model, opt, rank)
        if restored["next_sample"] != start * 64 or restored["lrs"] != learning_rates(start - 1, c):
            raise ValueError("Optimizer/cursor differs after resume")
    if rank == 0:
        print(
            "READY",
            json.dumps(
                dict(
                    start=start,
                    cursor=start * 64,
                    world=world,
                    arm=c["arm"],
                    gpu=torch.cuda.get_device_name(device),
                    native_keys=len(native_dtypes),
                    model_keys=len(model.state_dict()),
                    optimizer_parameters=len(trainable),
                )
            ),
            flush=True,
        )
    if rank == 0 and (start in c["export_steps"] or start == a.stop):
        snapshot(model, native_dtypes, c, start, fingerprint, Path(path), world)
    barrier()
    write_json(
        run / f"last_start_rank{rank}.json",
        dict(
            step=start,
            next_sample=start * 64,
            checkpoint=path,
            pid=os.getpid(),
            gpu=torch.cuda.get_device_name(),
            active_parameters=len(trainable),
        ),
    )
    torch.cuda.reset_peak_memory_stats()
    avg = Average(model, rank, world, path)
    first_log_step = start + 1
    mark = time.perf_counter()
    wait = 0.0
    for iteration in range(start, a.stop):
        step = iteration + 1
        begin = time.perf_counter()
        chunks = [next(batches) for _ in range(c["accumulation"])]
        wait += time.perf_counter() - begin
        for batch in chunks:
            batch["valid"] = batch["valid"].to(device, non_blocking=True)
        valid = sum(b["valid"].sum() for b in chunks).float()
        nonblocking = dist.all_reduce(valid, async_op=True)
        log_step = c["smoke"] or step <= start + 3 or step % 50 == 0 or step == a.stop
        if log_step:
            metrics = torch.zeros(2, device=device)
        if c["smoke"]:
            slots = torch.cat([b["index"] for b in chunks]).tolist()
            first = iteration * 64 + rank * (64 // world)
            if slots != list(range(first, first + 64 // world)):
                raise ValueError("Sampler cursor mismatch")
        for micro, batch in enumerate(chunks):
            with wrapped.no_sync() if world > 1 and micro + 1 < len(chunks) else nullcontext():
                action, numerator = wrapped(
                    to_device(batch, device), draw_seed(c["seed"], iteration, rank, len(chunks), micro)
                )
                loss = action / len(chunks)
                if nonblocking is not None:
                    nonblocking.wait()
                    nonblocking = None
                # DDP averages rank gradients. Undo that average only for
                # the globally normalized sum of valid trajectory elements.
                loss = loss + coefficient(step, c) * world * numerator / valid.clamp_min(1.0)
                if log_step:
                    metrics[1] += numerator.detach()
                loss.backward()
                if log_step:
                    metrics[0] += action.detach() / len(chunks)
        if c["smoke"]:
            norms = {
                g["name"]: float(
                    torch.stack([v.grad.norm() for v in g["params"] if v.grad is not None]).norm()
                )
                for g in opt.param_groups
            }
            assert all(0 < x < float("inf") for x in norms.values())
        grad = torch.nn.utils.clip_grad_norm_(
            trainable, c["clip_grad_norm"], error_if_nonfinite=True, foreach=True
        )
        lrs = learning_rates(iteration, c)
        for group, lr in zip(opt.param_groups, lrs, strict=True):
            group["lr"] = lr
        opt.step()
        avg.update()
        opt.zero_grad(set_to_none=True)
        if log_step:
            dist.all_reduce(metrics)
            if rank == 0:
                action_loss, traj_sum = metrics.tolist()
                entry = dict(
                    step=step,
                    next_sample=step * 64,
                    first_step=first_log_step,
                    interval_steps=step - first_log_step + 1,
                    action_loss=action_loss / world,
                    trajectory_loss=traj_sum / max(1.0, float(valid)),
                    grad_norm=float(grad),
                    loader_wait_s=wait,
                    interval_wall_s=time.perf_counter() - mark,
                    trajectory_coef=coefficient(step, c),
                    lrs=lrs,
                    sec_per_step=time.perf_counter() - begin,
                    pid=os.getpid(),
                    peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                    peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                )
                if c["smoke"]:
                    entry["norms"] = norms
                with (run / "metrics.jsonl").open("a") as log:
                    log.write(json.dumps(entry, allow_nan=False) + "\n")
                print("UPDATE", json.dumps(entry, allow_nan=False), flush=True)
            first_log_step = step + 1
            mark = time.perf_counter()
            wait = 0.0
        milestone = step in c["export_steps"]
        smoke_checkpoint = c["smoke"] and step in (a.stop // 2, a.stop)
        if smoke_checkpoint or (
            not c["smoke"]
            and (
                step == 1
                or milestone
                or step % c["rolling_steps"] == 0
                or step % c["milestone_steps"] == 0
            )
        ):
            state = dict(
                step=step,
                next_sample=step * 64,
                lrs=lrs,
                global_batch=64,
                schedule_steps=c["schedule_steps"],
                warmup_steps=c["warmup_steps"],
            )
            saved = save(ck, model, opt, state, c, fingerprint, rank, world, avg)
            if rank == 0:
                prune(ck, c)
        if rank == 0 and (milestone or c["smoke"] and step == a.stop):
            snapshot(model, native_dtypes, c, step, fingerprint, saved, world)
        if milestone or c["smoke"] and step == a.stop:
            barrier()
    if rank == 0:
        write_json(
            run / "FINISHED.json",
            dict(step=a.stop, next_sample=a.stop * 64, config_sha256=fingerprint, arm=c["arm"]),
        )
    barrier()
    dist.destroy_process_group()
    if rank == 0:
        lock.close()


if __name__ == "__main__":
    main()
