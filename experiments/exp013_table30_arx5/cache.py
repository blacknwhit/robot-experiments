"""Build the ARX5 cache with bounded parallelism. Decode once, reduce statistics in fixed order."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from fetch import INDEX, TASKS
from materialize import verify


def episode_job(spec):
    from scripts.prepare_table30 import read_episode

    path, dest, prompt, key = spec
    receipt = dest / "episode.json"
    if not receipt.exists():
        dest.mkdir(parents=True, exist_ok=True)
        _, result = read_episode(path, dest, prompt)
        (dest / "episode.tmp").write_text(json.dumps(dict(key=key, **result)), encoding="utf8")
        (dest / "episode.tmp").replace(receipt)
    record = json.loads(receipt.read_bytes())
    if record["key"] != key or record["prompt"] != prompt:
        raise ValueError(f"Source/cache mismatch: {key}")
    n = record["frames"]
    for name, shape in [("rgb", (n, 3, 224, 224, 3)), ("joints", (n, 7)), ("clocks", (n, 4))]:
        if np.load(dest / (name + ".npy"), mmap_mode="r").shape != shape:
            raise ValueError(f"Incomplete {key}/{name}")
    return record


def jobs(raw, cache, tasks):
    plan = []
    for task in sorted(tasks):
        folder = raw / task
        info = json.loads((folder / "meta/task_info.json").read_bytes())["task_desc"]
        if info["task_name"] != task or "ARX5" not in info["task_tag"] or not info["prompt"].strip():
            raise ValueError(task)
        episodes = sorted((folder / "data").glob("episode_*"))
        stamp = folder / "source.json"
        if stamp.exists():
            origin = json.loads(stamp.read_bytes())
            if origin["revision"] != INDEX["revision"] or origin["episodes"] != len(episodes):
                raise ValueError(f"Check source version/count of {task}")
        if not episodes:
            raise ValueError(f"No episodes for {task}")
        for path in episodes:
            key = task + "/" + path.name
            plan.append((path, cache / key, info["prompt"], key))
    return plan


def main():
    from openpi_rtc.shared import normalize
    from scripts.prepare_table30 import CAMERAS

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tasks", choices=TASKS, nargs="+", default=TASKS)
    args = ap.parse_args()
    verify(Path.cwd())
    if len(set(args.tasks)) != len(args.tasks):
        ap.error("Duplicate task")
    root = args.cache.resolve()
    plan = jobs(args.raw.resolve(), root, args.tasks)
    root.mkdir(exist_ok=True, parents=True)
    stamp = root / "source.json"
    identity = dict(revision=INDEX["revision"], raw=str(args.raw.resolve()), keys=[j[-1] for j in plan])
    if stamp.exists() and json.loads(stamp.read_bytes()) != identity:
        raise ValueError("Source changed. Use a fresh cache directory.")
    if not stamp.exists():
        if any(root.iterdir()):
            raise FileExistsError("Use a new output directory")
        stamp.write_text(json.dumps(identity), encoding="utf8")
    ready = root / "index.json"
    if ready.exists():
        print("REUSE", ready)
        return
    stats = {k: normalize.RunningStats() for k in ("state", "actions")}
    rows = []
    with ThreadPoolExecutor(args.workers) as pool:
        for rec in pool.map(episode_job, plan):
            q = np.load(root / rec["key"] / "joints.npy")
            stats["state"].update(q[:-1])
            for k in range(1, min(51, len(q))):
                delta = q[k:].copy()
                delta[:, :6] -= q[:-k, :6]
                stats["actions"].update(delta)
            rows.append(dict(train=True, **rec))
            print("READY", len(rows), "/", len(plan), rec["key"], rec["frames"], flush=True)
    normalize.save(root / "cvpr_multitask_arx5", {k: s.get_statistics() for k, s in stats.items()})
    doc = dict(views=CAMERAS, fps=30, action="future_measured_q_1_to_50", episodes=rows)
    (root / "index.tmp").write_text(json.dumps(doc, indent=2), encoding="utf8")
    (root / "index.tmp").replace(ready)
    print("FRAMES", sum(r["frames"] for r in rows))
    for k in ("max_clock_drift_ms", "max_state_gap_ms"):
        print(k, sorted(((r[k], r["key"]) for r in rows), reverse=True)[:5])


if __name__ == "__main__":
    main()
