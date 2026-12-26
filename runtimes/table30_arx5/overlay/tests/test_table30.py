"""CPU tests; no network or robot necessary. Run from checkout root."""

import dataclasses
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi_rtc.models import foresight as fs
from openpi_rtc.models.pi0 import Pi0, make_attn_mask
from openpi_rtc.training import config
from openpi_rtc.training.table30_data import Table30, window


@pytest.mark.parametrize("appearance,change", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("copies", [1, 5])
def test_visibility_and_positions(appearance, change, copies):
    cfg = config.table30_arx5(appearance=appearance, change=change)
    assert config.get_config(cfg.name).model == cfg.model
    assert dataclasses.replace(cfg.model, appearance=False, change=False) == config.table30_arx5().model
    branches = {
        n: SimpleNamespace(queries=SimpleNamespace(value=jnp.ones((1, 64, 2))))
        for n in ("appearance", "change")
        if getattr(cfg.model, n)
    }
    p = 4 + copies * 3
    valid = jnp.array([[True] * 4 + [True, True, False] * copies])
    tokens = jnp.zeros((1, p, 2))
    if copies == 5:
        mask, pos = Pi0._build_multi_offset_masks(
            None, valid, jnp.ones((1, 50 * copies), bool), num_chunks=copies, prompt_len=3
        )
    else:
        full = jnp.concatenate([valid, jnp.ones((1, 50), bool)], 1)
        mask = make_attn_mask(full, jnp.arange(p + 50) == p)
        pos = jnp.cumsum(full, 1) - 1
    n = len(branches) * 64
    _, _, m, r = fs.insert(branches, tokens, valid, mask, pos)
    assert not m[:, :p, p:].any() and not m[:, p : p + n, p + n :].any()
    assert m[:, p + n :, p : p + n].all()
    np.testing.assert_array_equal(m[:, p + n :, p + n :], mask[:, p:, p:])
    np.testing.assert_array_equal(m[:, p + n :, :p], mask[:, p:, :p])
    np.testing.assert_array_equal(m[:, p : p + n, :p], jnp.broadcast_to(valid[:, None], (1, n, p)))
    np.testing.assert_array_equal(r[:, p + n :], pos[:, p:] + 64)
    if change:
        assert r[0, p + n - 64] == valid.sum() + 114
    if appearance:
        assert r[0, p] == valid.sum()
    if n == 128:
        assert not m[:, p : p + 64, p + 64 : p + n].any() and not m[:, p + 64 : p + n, p : p + 64].any()
    _, _, cache_mask, cache_pos = fs.insert(branches, tokens, valid, mask[:, :p, :p], pos[:, :p])
    np.testing.assert_array_equal(cache_mask, m[:, : p + n, : p + n])
    np.testing.assert_array_equal(cache_pos, r[:, : p + n])


def test_labels_and_last_frame():
    q = np.arange(52 * 7, dtype=np.float32).reshape(52, 7)
    images = np.broadcast_to(np.arange(52, dtype=np.uint8)[:, None, None, None, None], (52, 3, 224, 224, 3))
    raw, pair = window(q, images, 1, "test", True)
    np.testing.assert_array_equal(raw["action"], q[2:])
    assert pair.valid.all() and (pair.rgb[:, 0, 0, 0, 0] == [26, 51]).all()
    raw, pair = window(q, images, 2, "test", True)
    assert raw["action_is_pad"].sum() == 1 and pair.valid[0].all() and not pair.valid[1].any()
    assert not pair.rgb[1].any()
    raw, pair = window(q, images, 50, "test", True)
    assert not pair.valid.any() and raw["action_is_pad"].sum() == 49
    assert window(q, images, 1, "test", False)[1] is None


def test_signed_difference_mask_and_grad():
    x = jnp.array([[-1.0, 0.25, 0.5], [1.0, -0.25, 0.0]])[None, :, :, None, None, None]
    v = jnp.array([[[True, False, True], [True, True, False]]])
    rgb, valid = fs.targets(x, v, "change")
    np.testing.assert_array_equal(rgb.reshape(-1), [1, -0.25, -0.25])
    np.testing.assert_array_equal(valid, [[True, False, False]])
    p = jnp.ones((1, 3, 1, 2))
    target = jnp.broadcast_to(jnp.array([1.0, 0.0]), p.shape)
    grad = jax.grad(fs.cosine)(p, target, valid)
    assert jnp.linalg.norm(grad[:, 0]) > 0 and not grad[:, 1:].any()
    assert not jax.grad(fs.cosine)(p, target, ~jnp.ones_like(valid)).any()


def test_prefill_and_padding():
    from openpi_rtc.transforms import RandomOffsetStateActions

    raw = {"actions": np.ones((50, 7)), "state": np.ones((1, 7)), "action_is_pad": np.arange(50) >= 20}
    rc = RandomOffsetStateActions(50, 15, 5)(raw)
    assert rc["actions"].shape == (5, 50, 7)
    assert rc["action_is_pad"].sum() == 150
    assert ((rc["action_prefill_len"] >= 0) & (rc["action_prefill_len"] <= 15)).all()


def test_cursor():
    ds = object.__new__(Table30)
    ds.ends = np.array([17, 26])
    ds.seed = 42
    ds.batch_size = 8
    assert list(ds.order(0, 8))[40:] == list(ds.order(5, 8))
