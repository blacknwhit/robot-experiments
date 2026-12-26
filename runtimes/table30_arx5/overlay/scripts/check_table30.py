"""Offline end-to-end acceptance on a prepared cache. Does not talk to a robot."""

import argparse
import dataclasses
import json
from pathlib import Path
from unittest import mock

import jax
import numpy as np
from flax import nnx

from openpi_rtc.models import model, siglip
from openpi_rtc.policies import policy_config
from openpi_rtc.training import config, sharding, weight_loaders
from openpi_rtc.training.table30_data import Table30, arrays
from scripts import train_table30 as train


def original_input(ds):
    entry = ds.episodes[0]
    q, views = arrays(ds.cache / entry["key"])
    return dict(
        state=q[0].copy(),
        prompt=entry["prompt"],
        adarms_knob=np.int32(0),
        **{
            "observation/cam_high": views[0, 0],
            "observation/cam_wrist_left": views[0, 1],
            "observation/cam_wrist_right": views[0, 2],
        },
    )


def check(cfg, cache, steps, resume, workers):
    cfg = dataclasses.replace(
        cfg, num_train_steps=steps, resume=resume, num_workers=workers, log_interval=1, save_interval=steps
    )
    train.run(cfg, cache)
    ckpt = cfg.checkpoint_dir / str(steps)
    params = model.restore_params(ckpt / "params", restore_type=np.ndarray)
    names = sorted(params.get("foresight", {}))
    assert names == [k for k in ("appearance", "change") if getattr(cfg.model, k)]
    ds = Table30(cfg, cache)
    policy = policy_config.create_trained_policy(cfg, ckpt, sample_kwargs={"num_steps": 10})
    output = policy.infer(original_input(ds))["actions"]
    assert output.shape == (50, 7) and np.isfinite(output).all()
    print(
        json.dumps(
            dict(
                loaded=cfg.name,
                branches=names,
                shape=output.shape,
                first30=output[:30].shape,
                step=steps,
                leaves=len(jax.tree.leaves(params)),
            )
        ),
        flush=True,
    )


def trace(cfg, cache):
    mesh = sharding.make_mesh(1)
    state, _ = train.init_state(cfg, mesh, True)
    ds = Table30(cfg, cache)
    b = next(ds.batches(0, 1, 0))
    new, info = jax.eval_shape(lambda s, b: train.update(cfg, s, b), state, b)

    def infer(s, b):
        m = nnx.merge(s.model_def, s.params)
        ob = b[0]
        obs = ob.replace(
            tokenized_prompt=ob.tokenized_prompt[:, 0],
            tokenized_prompt_mask=ob.tokenized_prompt_mask[:, 0],
            action_is_pad=None,
            action_prefill_len=None,
            state=ob.state[:, 0],
        )
        return m.sample_actions(jax.random.key(42), obs)

    pred = jax.eval_shape(infer, new, b)
    assert pred.shape == (cfg.batch_size, 50, 32)
    print(
        json.dumps(
            dict(
                full_shape_only=cfg.name,
                action=pred.shape,
                losses=list(info),
                params=sum(x.size for x in jax.tree.leaves(new.params)),
            )
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["trace", "small", "full"], required=True)
    parser.add_argument(
        "--branches",
        nargs="+",
        default=["base", "appearance", "change", "both"],
        choices=["base", "appearance", "change", "both"],
    )
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--base-params")
    args = parser.parse_args()
    if args.mode == "full" and not args.base_params:
        parser.error("Provide pi05_base/params for full smoke")
    for branch in args.branches:
        cfg = config.table30_arx5(appearance=branch in ("appearance", "both"), change=branch in ("change", "both"))
        cfg = dataclasses.replace(
            cfg, batch_size=1, exp_name="check_" + args.mode, checkpoint_base_dir=str(args.output)
        )
        print("Checking", branch, args.mode, flush=True)
        if args.mode == "trace":
            trace(cfg, args.cache)
        elif args.mode == "small":
            # Official reduced Gemma and SigLIP architectures; keep the actual camera, time,
            # grid, tokenizer, 5 RTC copies, attention topology, optimizer and export path.
            small = dataclasses.replace(
                cfg.model, paligemma_variant="dummy", action_expert_variant="dummy", max_token_len=96
            )
            cfg = dataclasses.replace(cfg, model=small, weight_loader=weight_loaders.NoOpWeightLoader())
            with mock.patch.object(siglip, "decode_variant", return_value=siglip.decode_variant("mu/14")):
                check(cfg, args.cache, args.steps, args.resume, args.num_workers)
        else:
            cfg = dataclasses.replace(cfg, weight_loader=weight_loaders.CheckpointWeightLoader(args.base_params))
            check(cfg, args.cache, args.steps, args.resume, args.num_workers)
        jax.clear_caches()


if __name__ == "__main__":
    main()
