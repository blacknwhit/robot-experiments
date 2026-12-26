"""Full-size offline parity checks after --mode full on one GPU. No optimization."""

import argparse
import dataclasses
import importlib.util
import json
from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi_rtc.models import model
from openpi_rtc.training import config
from openpi_rtc.training.table30_data import Table30


def maxdiff(x, y):
    return float(jnp.max(jnp.abs(x.astype(jnp.float32) - y.astype(jnp.float32))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("upstream_pi0", type=Path)
    ap.add_argument("cache", type=Path)
    ap.add_argument("check_root", type=Path)
    ap.add_argument("--step", type=int, default=2)
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("original_pi0", args.upstream_pi0)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    key = jax.random.key(23)
    cfg = dataclasses.replace(config.table30_arx5(), batch_size=1)
    dataset = Table30(cfg, args.cache)
    obs, a, _ = jax.tree.map(jnp.asarray, next(dataset.batches(0, 1, 0)))
    single = obs.replace(
        tokenized_prompt=obs.tokenized_prompt[:, 0],
        tokenized_prompt_mask=obs.tokenized_prompt_mask[:, 0],
        action_is_pad=None,
        action_prefill_len=None,
        state=obs.state[:, 0],
    )

    def params(c):
        return model.restore_params(args.check_root / c.name / "check_full" / str(args.step) / "params")

    common = params(cfg)
    original = nnx.eval_shape(lambda: old.Pi0(cfg.model, nnx.Rngs(key)))
    graph, state = nnx.split(original)
    state.replace_by_pure_dict(common)
    original = nnx.merge(graph, state)
    port = cfg.model.load(common, remove_extra_params=False)

    @nnx.jit
    def check(m, obs, action, single, rng):
        return m.compute_loss(rng, obs, action, train=True), m.sample_actions(rng, single, num_steps=10)

    ref = check(original, obs, a, single, key)
    out = check(port, obs, a, single, key)
    report = {"rtc_flow_max": maxdiff(ref[0], out[0]), "cached10_max": maxdiff(ref[1], out[1])}
    print("BASE", report, flush=True)
    assert max(report.values()) == 0 and np.isfinite(out[1]).all()
    dual = config.table30_arx5(appearance=True, change=True)
    m = dual.model.load(params(dual), remove_extra_params=False)

    @nnx.jit
    def response(m, obs, a, single, rng):
        _, q = m._flow(rng, obs, a, train=False)
        return q, m.sample_actions(rng, single, num_steps=10)

    q, actions = response(m, obs, a, single, key)
    other, _ = response(m, obs, a + 10.0, single, key)
    report["actions_to_queries_max"] = maxdiff(q, other)
    assert report["actions_to_queries_max"] == 0
    for i, name in enumerate(("appearance", "change")):
        var = m.foresight[name].queries
        saved = var.value
        var.value = saved + 0.05 * jax.random.normal(jax.random.fold_in(key, i), saved.shape)
        q_new, a_new = response(m, obs, a, single, key)
        var.value = saved
        own = slice(i * 64, i * 64 + 64)
        peer = slice((1 - i) * 64, (1 - i) * 64 + 64)
        diffs = {
            "own_query_max": maxdiff(q[:, own], q_new[:, own]),
            "other_query_max": maxdiff(q[:, peer], q_new[:, peer]),
            "action_first30x7_max": maxdiff(actions[:, :30, :7], a_new[:, :30, :7]),
        }
        report[name] = diffs
        assert np.isfinite(list(diffs.values())).all()
        assert diffs["own_query_max"] > 0 and diffs["other_query_max"] == 0 and diffs["action_first30x7_max"] > 0
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
