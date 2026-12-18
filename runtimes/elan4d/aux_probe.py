"""CI on the actual first batch, never in formal updates."""

import torch
from .training import motion_errors


def verify(obj, b):
    p = obj.framework.policy_model
    pair = p.paligemma_with_expert
    layers = p.motion_control
    with torch.no_grad():
        a, _, y = obj.predict(b, 42)
        a0 = obj.predict(b, 42, bypass=True)[0]
        z = dict(zero_action_max=float((a - a0).abs().max()))
        assert z["zero_action_max"] == 0.0
        w = layers[-1].inject.weight
        assert all(l.inject.weight.count_nonzero() == 0 for l in layers)
        w.diagonal().fill_(0.25)
        try:
            z["open_action_max"] = float((a - obj.predict(b, 42)[0]).abs().max())
        finally:
            w.zero_()
        assert z["open_action_max"] > 0
    a, t, y = obj.predict(b, 42)
    assert y.shape == b["traj"].shape == ((8, 8, 16) if obj.ours else (8, 50, 12))
    mask = b["valid"].clone()
    mask[:, -1] = False
    loss = torch.where(mask, motion_errors(y, b["traj"], obj.ours), 0.0).sum() / mask.sum().clamp_min(1)
    selected = [
        p.motion_decoder.head.weight,
        layers[0].down.weight,
        layers[-1].down.weight,
        pair.gemma_expert.model.layers[0].self_attn.v_proj.weight,
        pair.paligemma.language_model.layers[0].self_attn.v_proj.weight,
        y,
    ]
    grads = torch.autograd.grad(loss, selected, retain_graph=True, allow_unused=True)
    assert grads[3] is grads[4] is None
    z.update(expert_from_geom=0.0, vlm_from_geom=0.0, invalid_grad=float(grads[-1][~mask].abs().max()))
    assert z["invalid_grad"] == 0.0
    ga = torch.autograd.grad((a - t).square().mean(), [layers[0].inject.weight, layers[-1].inject.weight])
    for name, g in zip(
        ("decoder", "early_control", "last_control", "early_action_injection", "last_action_injection"),
        (*grads[:3], *ga),
    ):
        z[name] = float(g.norm())
        assert 0.0 < z[name] < float("inf")
    z.update(accepted=True, formal_updates=0)
    return z
