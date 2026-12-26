"""Compare the unmodified upstream Pi0 file and the port on exactly the same ARX5 example."""

import argparse
import dataclasses
import importlib.util
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from openpi_rtc.models import siglip
from openpi_rtc.training import config, weight_loaders
from openpi_rtc.training.table30_data import Table30
from scripts.train_table30 import init_state, sharding


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("upstream_pi0", type=Path)
    ap.add_argument("cache")
    ap.add_argument("base_params")
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("original_pi0", args.upstream_pi0)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    cfg = config.table30_arx5()
    cfg = dataclasses.replace(
        cfg,
        batch_size=1,
        model=dataclasses.replace(
            cfg.model, paligemma_variant="dummy", action_expert_variant="dummy", max_token_len=96
        ),
    )
    ds = Table30(cfg, args.cache)
    obs, a, _ = jax.tree.map(jnp.asarray, next(ds.batches(0, 1, 0)))
    single = obs.replace(
        tokenized_prompt=obs.tokenized_prompt[:, 0],
        tokenized_prompt_mask=obs.tokenized_prompt_mask[:, 0],
        action_is_pad=None,
        action_prefill_len=None,
        state=obs.state[:, 0],
    )
    r = jax.random.key(23)
    with patch.object(siglip, "decode_variant", return_value=siglip.decode_variant("mu/14")):
        before = old.Pi0(cfg.model, nnx.Rngs(r))
        after = cfg.model.create(r)

        def check(m):
            return m.compute_loss(r, obs, a, train=True), m.sample_actions(r, single, num_steps=10)

        ref = nnx.jit(check)(before)
        port = nnx.jit(check)(after)
        for name, x, y in zip(("rtc_flow", "cached10"), ref, port, strict=True):
            delta = float(jnp.max(jnp.abs(x - y)))
            print(name, x.shape, delta, flush=True)
            assert delta == 0 and np.isfinite(x).all()
        warm = dataclasses.replace(
            cfg,
            model=dataclasses.replace(cfg.model, appearance=True, change=True),
            weight_loader=weight_loaders.CheckpointWeightLoader(args.base_params),
        )
        state, _ = init_state(warm, sharding.make_mesh(1), False)
        model = nnx.merge(state.model_def, state.params)
        assert set(model.foresight) == {"appearance", "change"}
        assert all(
            np.array_equal(x, y)
            for x, y in zip(
                jax.tree.leaves(state.frozen_vision), jax.tree.leaves(nnx.state(model.PaliGemma.img)), strict=True
            )
        )
        print("Non-query initial checkpoint to dual-query state OK", flush=True)

        def check_leak(m, obs, a):
            flow, q = m._flow(r, obs, a, train=False)
            _, q2 = m._flow(r, obs, a + 10.0, train=False)
            return jnp.max(jnp.abs(q - q2)), flow

        diff, _ = nnx.jit(check_leak)(model, obs, a)
        print("action_to_query_leak", float(diff), flush=True)
        assert float(diff) == 0.0


if __name__ == "__main__":
    main()
