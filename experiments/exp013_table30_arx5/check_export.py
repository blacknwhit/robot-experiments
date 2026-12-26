"""Load a saved policy and run one offline ten-step decode per ARX5 task."""

import argparse
import json
from pathlib import Path

import numpy as np

from fetch import TASKS
from launch import MODES
from materialize import verify
from openpi_rtc.policies import policy_config
from openpi_rtc.training import config
from openpi_rtc.training.table30_data import Table30, arrays


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=MODES)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True, help="Root containing gate/ or train/")
    ap.add_argument("--run", default="arx7-s42")
    ap.add_argument("--gate", action="store_true")
    args = ap.parse_args()
    verify(Path.cwd())
    cfg = config.table30_arx5(appearance="--appearance" in MODES[args.mode], change="--change" in MODES[args.mode])
    step = 3 if args.gate else 100000
    checkpoint = args.root / ("gate" if args.gate else "train") / cfg.name / args.run / str(step)
    if not (checkpoint / "_CHECKPOINT_METADATA").is_file() or not (checkpoint / "train_state/_METADATA").is_file():
        raise ValueError(f"Check Orbax completion at {checkpoint}")
    policy = policy_config.create_trained_policy(cfg, checkpoint, sample_kwargs={"num_steps": 10})
    data = Table30(cfg, args.cache)
    for task in TASKS:
        entry = next(x for x in data.episodes if x["key"].startswith(task + "/"))
        q, images = arrays(data.cache / entry["key"])
        obs = dict(state=q[0].copy(), prompt=entry["prompt"], adarms_knob=np.int32(0))
        for v, key in enumerate(("cam_high", "cam_wrist_left", "cam_wrist_right")):
            obs["observation/" + key] = images[0, v]
        actions = policy.infer(obs)["actions"]
        if actions.shape != (50, 7) or not np.isfinite(actions).all():
            raise ValueError(f"Invalid output on {task}")
        print(json.dumps(dict(mode=args.mode, step=step, episode=entry["key"], shape=actions.shape)), flush=True)


if __name__ == "__main__":
    main()
