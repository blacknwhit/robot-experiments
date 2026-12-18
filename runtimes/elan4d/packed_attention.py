"""Native two-stream attention plus per-layer control. No geometry tokens."""

from vlm_traj_v1.packed_attention import ACTION_TOKENS
import torch
from torch.utils.checkpoint import checkpoint


def hidden_states(policy, prefix, action, condition, packing, recompute, bypass=False):
    from flash_attn import flash_attn_varlen_func
    from transformers.models.gemma import modeling_gemma as gemma

    backbone = policy.paligemma_with_expert
    vlm, expert = backbone.paligemma.language_model, backbone.gemma_expert.model
    pre = prefix.flatten(0, 1).index_select(0, packing["prefix_index"]).to(torch.bfloat16)
    action = action.to(torch.bfloat16)
    prefix_count, action_count = len(pre), action.shape[0] * ACTION_TOKENS
    rotary = vlm.rotary_emb(pre, packing["positions"][None])

    def layer_call(index, pre, action, condition, control):
        v_layer, a_layer = vlm.layers[index], expert.layers[index]
        streams = [(v_layer, pre, None), (a_layer, action, condition)]
        gates, queries, keys, values = [], [], [], []
        for layer, residual, clock in streams:
            h, gate = layer.input_layernorm(residual, cond=clock)
            if layer is a_layer:
                expert_input = h
            att = layer.self_attn
            shape = (h.numel() // h.shape[-1], -1, att.head_dim)
            queries.append(att.q_proj(h).reshape(shape))
            keys.append(att.k_proj(h).reshape(shape))
            values.append(att.v_proj(h).reshape(shape))
            gates.append(gate)
        q, k = gemma.apply_rotary_pos_emb(
            torch.cat(queries)[None], torch.cat(keys)[None], *rotary, unsqueeze_dim=2
        )
        copies = len(streams)

        def gather(t):
            return torch.cat([t] * copies).index_select(0, packing["kv_indices"])

        out = flash_attn_varlen_func(
            q[0].contiguous(),
            gather(k[0]),
            gather(torch.cat(values)),
            packing["q_cu"],
            packing["kv_cu"],
            packing["max_q"],
            packing["max_k"],
            dropout_p=0.0,
            softmax_scale=v_layer.self_attn.scaling,
            causal=False,
            deterministic=True,
        ).flatten(1)
        sections = [out[:prefix_count], out[prefix_count : prefix_count + action_count]]
        updated = []
        for (layer, residual, clock), gate, value in zip(streams, gates, sections, strict=True):
            value = layer.self_attn.o_proj(value.reshape(*residual.shape[:-1], -1))
            if layer is a_layer and not bypass:
                control, delta = policy.motion_control[index](expert_input, control)
                value = value + delta.to(value.dtype)
            residual = gemma._gated_residual(residual, value, gate)
            h, gate = layer.post_attention_layernorm(residual, cond=clock)
            updated.append(gemma._gated_residual(residual, layer.mlp(h), gate))
        return (*updated, control)

    control = None
    for index in range(len(vlm.layers)):
        args = (index, pre, action, condition, control)
        if recompute:
            pre, action, control = checkpoint(
                layer_call, *args, use_reentrant=False, preserve_rng_state=False
            )
        else:
            pre, action, control = layer_call(*args)
    return expert.norm(action, cond=condition)[0], control
