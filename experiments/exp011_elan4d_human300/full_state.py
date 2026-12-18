"""Single-writer full-state checkpoints. A committed cursor is always an optimizer step."""

import json, os, random, re, shutil, time, uuid, warnings

from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from contract import write_json


class Incompatible(RuntimeError):
    pass


def rng_state():
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    )


def set_rng(r):
    random.setstate(r["python"])
    np.random.set_state(r["numpy"])
    torch.set_rng_state(r["cpu"])
    if r["cuda"] is not None:
        torch.cuda.set_rng_state(r["cuda"])


def barrier():
    if dist.is_initialized():
        dist.barrier()


def broadcast(v):
    values = [v]
    if dist.is_initialized():
        dist.broadcast_object_list(values, src=0)
    return values[0]


def inspect_checkpoint(path, fp, world):
    m = json.loads((path / "COMPLETE.json").read_bytes())
    if m["config_sha256"] != fp or m["world"] != world:
        raise Incompatible("incompatible checkpoint: " + path.name)
    state = m["state"]
    if (
        path.name != f"step_{state['step']:07d}"
        or state["next_sample"] != state["step"] * state["global_batch"]
    ):
        raise ValueError("checkpoint cursor")
    wanted = {"model.pt", "adam.pt", *[f"rng-{i}.pt" for i in range(world)]}
    if state["step"] > 0:
        wanted.update(f"ema-{i}.pt" for i in range(world))
    if not m["complete"] or set(m["files"]) != wanted:
        raise ValueError("incomplete checkpoint inventory")
    for name, proof in m["files"].items():
        file = path / name
        if not file.is_file() or file.stat().st_size != proof["bytes"]:
            raise ValueError("checkpoint payload mismatch: " + name)
    return m


def select(root, fp, world, claimed=False):
    root = Path(root)
    candidates = sorted(root.glob("step_*"), reverse=True)
    for partial in sorted(root.glob(".partial-*")):
        warnings.warn("Skipping uncommitted directory " + partial.name)
    # Even a lower sealed incompatible checkpoint means this run root was mixed.
    for path in candidates:
        if re.fullmatch(r"step_\d{7}", path.name) and (path / "COMPLETE.json").is_file():
            try:
                m = json.loads((path / "COMPLETE.json").read_bytes())
            except (OSError, ValueError):
                continue
            if m.get("config_sha256", fp) != fp or m.get("world", world) != world:
                raise Incompatible("foreign configuration, source, statistics or world: " + path.name)
    for path in candidates:
        if not re.fullmatch(r"step_\d{7}", path.name):
            warnings.warn("Skipping uncommitted directory " + path.name)
            continue
        try:
            return path, inspect_checkpoint(path, fp, world)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            warnings.warn(f"Skipping damaged {path.name}: {exc}")
    if claimed or candidates or (root.is_dir() and any(root.iterdir())):
        raise RuntimeError("prior run has no recoverable checkpoint")
    return None, None


def save(root, model, optimizer, state, c, fp, rank, world, ema):
    root = Path(root)
    started = time.perf_counter()
    tempname = broadcast(f".partial-{state['step']:07d}-{uuid.uuid4().hex}" if rank == 0 else None)
    tmp = root / tempname
    dst = root / f"step_{state['step']:07d}"
    if rank == 0:
        root.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            try:
                inspect_checkpoint(dst, fp, world)
            except (FileNotFoundError, ValueError, KeyError, OSError):
                dst.rename(root / (".damaged-" + dst.name + "-" + uuid.uuid4().hex))
            else:
                raise FileExistsError("checkpoint already sealed " + str(dst))
        tmp.mkdir()
    barrier()
    torch.save(rng_state(), tmp / f"rng-{rank}.pt")
    if state["step"] > 0:
        ema.save(tmp / f"ema-{rank}.pt")
    barrier()
    if rank == 0:
        torch.save(model.state_dict(), tmp / "model.pt")
        torch.save(optimizer.state_dict(), tmp / "adam.pt")
        files = {f.name: dict(bytes=f.stat().st_size) for f in tmp.iterdir()}
        m = dict(
            complete=True,
            format_version=2,
            world=world,
            state=state,
            config_sha256=fp,
            stats_sha256=c["stats_sha256"],
            code_sha256=c["code_sha256"],
            files=files,
            bytes=sum(item["bytes"] for item in files.values()),
            write_seconds=time.perf_counter() - started,
        )
        write_json(tmp / "COMPLETE.json", m)
        os.replace(tmp, dst)
    barrier()
    return dst


@torch.no_grad()
def load(path, manifest, model, optimizer, rank):
    read = lambda n: torch.load(path / n, map_location="cpu", mmap=True, weights_only=True)
    weights = read("model.pt")
    model.load_state_dict(weights, strict=True)
    del weights
    optimizer.load_state_dict(read("adam.pt"))
    if [g["lr"] for g in optimizer.param_groups] != manifest["state"]["lrs"]:
        raise ValueError("Optimizer and learning-rate state differ")
    set_rng(torch.load(path / f"rng-{rank}.pt", map_location="cpu", weights_only=False))
    return manifest["state"]


def prune(root, c):
    root = Path(root).resolve()
    roll = [
        p
        for p in sorted(root.glob("step_*"))
        if re.fullmatch(r"step_\d{7}", p.name)
        and int(p.name[5:]) % c["rolling_steps"] == 0
        and int(p.name[5:]) % c["milestone_steps"] != 0
        and (p / "COMPLETE.json").is_file()
    ]
    for p in roll[: -c["keep_rolling"]]:
        if p.is_symlink() or p.resolve().parent != root:
            raise ValueError("unsafe rollover target")
        shutil.rmtree(p)
