"""Two processes per rank in succession. Exercises Gloo, not NCCL or GPU throughput."""

import json
from pathlib import Path
import random
import tempfile
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel
from .config import recipe, ARMS, draw_seed, DDP_OPTIONS
from .full_state import save, select, load, rng_state
from .ema import Average, values, partitions
from experiments.c3_action.data import RankIndices
from check_cold import leaves

WORLD = 8


def process(rank, root, replay):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=(root / ("init2" if replay else "init1")).as_uri(),
        world_size=WORLD,
        rank=rank,
    )
    try:
        for arm in ARMS:
            run(rank, root, arm, replay)
    finally:
        dist.destroy_process_group()


def run(rank, root, arm, replay):
    from elan4d.recipe import coefficient
    from elan4d.training import motion_errors

    ours = arm == "ours_ELAN4D"
    shape = (8, 16) if ours else (50, 12)
    c = dict(recipe(arm, WORLD), stats_sha256="tiny", code_sha256="tiny")
    ck = root / arm
    random.seed(42 + rank)
    np.random.seed(42 + rank)
    torch.manual_seed(42 + rank)
    model = torch.nn.Linear(1, 8, bias=False)
    # Exercise nonempty EMA shards on every rank.
    model = torch.nn.Sequential(
        model, torch.nn.Linear(8, 8), torch.nn.Linear(8, 8), torch.nn.Linear(8, 8), torch.nn.Linear(8, 1)
    )
    ddp = DistributedDataParallel(model, **DDP_OPTIONS)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-5)
    path = None
    if replay:
        path, marker = select(ck, arm, WORLD, True)
        state = load(path, marker, model, opt, rank)
        if state["next_sample"] != 64 or len(marker["files"]) != 2 + 2 * WORLD:
            raise RuntimeError("Wrong checkpoint inventory")
    avg = Average(model, rank, WORLD, path)
    for step in range(int(replay), 2):
        indices = list(RankIndices(step, step + 1, rank, WORLD))
        inp = torch.tensor(indices, dtype=torch.float32).reshape(-1, 1) / 128
        stream = torch.Generator().manual_seed(draw_seed(42, step, rank, 1, 0))
        target = (
            torch.randn((8, *shape), generator=stream)
            + random.random()
            + np.random.rand()
            + torch.rand(())
        )
        valid = (torch.arange(shape[0])[None, :, None] < rank + 1).expand_as(target)
        den = valid.sum().float()
        pending = dist.all_reduce(den, async_op=True)
        out = ddp(inp)
        pred = out[:, :, None].expand_as(target)
        tr = motion_errors(pred, target, ours)[valid].sum()
        pending.wait()
        loss = out.square().mean() + coefficient(step + 1, c) * WORLD * tr / den
        loss.backward()
        rows = [None] * WORLD
        dist.all_gather_object(rows, (indices, inp, target, valid))
        if [k for row in rows for k in row[0]] != list(range(64 * step, 64 * (step + 1))):
            raise RuntimeError("Invalid rank offsets")
        x, y, mask = [torch.cat([r[i] for r in rows]) for i in (1, 2, 3)]
        p = model(x)
        global_loss = (
            p.square().mean()
            + coefficient(step + 1, c) * motion_errors(p[:, :, None].expand_as(y), y, ours)[mask].mean()
        )
        ref = torch.autograd.grad(global_loss, tuple(model.parameters()))
        for param, g in zip(model.parameters(), ref, strict=True):
            torch.testing.assert_close(param.grad, g, rtol=1e-5, atol=1e-6)
        opt.step()
        avg.update()
        opt.zero_grad(set_to_none=True)
        if step == 0:
            path = save(
                ck,
                model,
                opt,
                dict(step=1, next_sample=64, global_batch=64, lrs=[2.5e-5]),
                c,
                arm,
                rank,
                WORLD,
                avg,
            )
            if not values(path, rank, partitions(model, WORLD)[rank]):
                raise RuntimeError("Empty EMA shard")
    proof = dict(leaves([model.state_dict(), opt.state_dict(), rng_state(), avg.shadow, 128], "after2"))
    ref = root / f"{arm}-rank{rank}.json"
    if not replay:
        ref.write_text(json.dumps(proof))
    elif json.loads(ref.read_bytes()) != proof:
        reference = json.loads(ref.read_bytes())
        changed = [k for k in proof if reference.get(k) != proof[k]]
        raise RuntimeError(f"{arm} rank {rank} resume mismatch {changed[:12]}")


if __name__ == "__main__":
    if torch.cuda.is_available():
        raise SystemExit("Hide GPUs for this CPU-only test")
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        for replay in (False, True):
            if replay:
                for arm in ARMS:
                    (root / arm / "step_0000002").mkdir()
            mp.start_processes(process, args=(root, replay), nprocs=WORLD, start_method="fork")
        print(
            json.dumps(
                dict(
                    arms=ARMS,
                    backend="gloo",
                    world=WORLD,
                    batch=64,
                    gradient_atol=1e-6,
                    gradient_rtol=1e-5,
                    identical_resume_ranks=WORLD,
                    ema=True,
                    unsealed_step_skipped=True,
                    cursor=128,
                )
            )
        )
