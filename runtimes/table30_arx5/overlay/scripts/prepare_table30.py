"""Convert extracted Table30v2 ARX5 demonstrations, once. No lossy re-encoding."""

import argparse
import json
from pathlib import Path

import av
import numpy as np

from openpi_client.image_tools import resize_with_pad
from openpi_rtc.shared import normalize

CAMERAS = ("cam_global", "cam_arm", "cam_side")


def read_episode(src, out, prompt):
    meta = json.loads((src / "meta/episode_meta.json").read_bytes())
    if "arx5" not in meta["robot_id"].lower():
        raise ValueError(f"Not ARX5: {src}")
    states = [json.loads(row) for row in (src / "states/states.jsonl").read_bytes().splitlines() if row.strip()]
    q = np.array([s["joint_positions"] + [s["gripper_width"]] for s in states], np.float32)
    ts = np.array([s["timestamp"] for s in states], np.float64)
    n = len(ts)
    if n < 2 or n != meta["frames"] or q.shape != (n, 7) or not np.isfinite(q).all():
        raise ValueError(f"State records inconsistent: {src}")
    if not np.isfinite(ts).all() or (np.diff(ts) <= 0).any():
        raise ValueError(f"Nonmonotonic or missing state time: {src}")
    out.mkdir(parents=True, exist_ok=True)
    rgb = np.lib.format.open_memmap(out / "rgb.npy", mode="w+", dtype=np.uint8, shape=(n, 3, 224, 224, 3))
    pts = []
    for v, cam in enumerate(CAMERAS):
        with av.open(str(src / "videos" / (cam + "_rgb.mp4"))) as video:
            times = []
            for i, frame in enumerate(video.decode(video=0)):
                if i >= n or frame.time is None:
                    raise ValueError(f"Extra frame or missing PTS: {src}/{cam}")
                times.append(frame.time)
                rgb[i, v] = resize_with_pad(frame.to_ndarray(format="rgb24"), 224, 224)
        if len(times) != n or not np.allclose(np.diff(times), 1 / 30, atol=1e-5, rtol=0):
            raise ValueError(f"Expected one CFR 30 Hz image per record: {src}/{cam}")
        pts.append(times)
    if np.ptp(pts, axis=0).max() > 1e-5:
        raise ValueError(f"Camera PTS mismatch: {src}")
    rgb.flush()
    np.save(out / "joints.npy", q)
    np.save(out / "clocks.npy", np.column_stack([ts, *pts]))
    return q, dict(
        prompt=prompt,
        frames=n,
        robot_id=meta["robot_id"],
        max_state_gap_ms=float(np.diff(ts).max() * 1000),
        max_clock_drift_ms=float(np.abs(ts - ts[0] - np.arange(n) / 30).max() * 1000),
    )


def prepare(root, dest, tasks, heldout=()):
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("Specify unique tasks")
    if (dest / "index.json").exists():
        raise FileExistsError("Use a new cache directory")
    stats = {name: normalize.RunningStats() for name in ("state", "actions")}
    records = []
    for task in sorted(tasks):
        desc = json.loads((root / task / "meta/task_info.json").read_bytes())["task_desc"]
        if desc["task_name"] != task or "ARX5" not in desc["task_tag"] or not desc["prompt"].strip():
            raise ValueError(f"Expected ARX5 task and a prompt: {task}")
        episodes = sorted((root / task / "data").glob("episode_*"))
        if not episodes:
            raise ValueError(f"No episodes under {task}")
        for ep in episodes:
            key = task + "/" + ep.name
            q, rec = read_episode(ep, dest / key, desc["prompt"])
            train = key not in heldout
            records.append(dict(key=key, train=train, **rec))
            if train:
                # Valid targets only, six deltas vs current state; absolute gripper.
                stats["state"].update(q[:-1])
                for k in range(1, min(51, len(q))):
                    delta = q[k:].copy()
                    delta[:, :6] -= q[:-k, :6]
                    stats["actions"].update(delta)
            print(key, rec, flush=True)
    if set(heldout) - {e["key"] for e in records} or not any(e["train"] for e in records):
        raise ValueError("Review held-out episode keys")
    normalize.save(dest / "cvpr_multitask_arx5", {k: s.get_statistics() for k, s in stats.items()})
    manifest = dict(views=CAMERAS, fps=30, action="future_measured_q_1_to_50", episodes=records)
    (dest / "index.tmp").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (dest / "index.tmp").replace(dest / "index.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--heldout", type=Path, help="JSON list of task/episode_NNNNNN keys")
    args = ap.parse_args()
    prepare(args.root, args.dest, args.tasks, json.loads(args.heldout.read_bytes()) if args.heldout else [])
