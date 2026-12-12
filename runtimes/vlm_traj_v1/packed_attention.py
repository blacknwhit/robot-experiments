"""Exact visibility partition for native two-stream pi0.5, with optional VLM queries."""
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

ACTION_TOKENS = 50
TRAJ_TOKENS = 9


def packing_indices(pad, trajectory):
    """Pack each query segment with exactly the K/V tokens it may attend to."""
    lengths = np.asarray(pad, dtype=bool).sum(axis=1, dtype=np.int32)
    ends = np.r_[np.int32(0), lengths.cumsum(dtype=np.int32)]
    n = int(ends[-1])
    batch = len(lengths)
    a = n + batch*ACTION_TOKENS
    total = a + batch*TRAJ_TOKENS*trajectory
    prefix = [np.arange(lo, hi) for lo, hi in zip(ends[:-1], ends[1:])]
    action = [n + i*ACTION_TOKENS + np.arange(ACTION_TOKENS) for i in range(batch)]
    query = [a + i*TRAJ_TOKENS + np.arange(TRAJ_TOKENS) for i in range(batch)] if trajectory else []
    # Three disjoint index ranges keep each gather's backward scatter collision-free.
    views = [np.arange(n), *(total+np.r_[p,s] for p,s in zip(prefix,action))]
    views.extend(2*total + np.r_[p,q] for p,q in zip(prefix,query))
    q_lengths = np.r_[lengths, np.full(batch, ACTION_TOKENS), np.full(len(query), TRAJ_TOKENS)]
    k_lengths = np.r_[lengths, lengths+ACTION_TOKENS, lengths+TRAJ_TOKENS] if trajectory else np.r_[lengths, lengths+ACTION_TOKENS]
    positions = [np.arange(k) for k in lengths]
    for size in (ACTION_TOKENS, TRAJ_TOKENS) if trajectory else (ACTION_TOKENS,):
        positions.extend(k+np.arange(size) for k in lengths)

    def cumulative(values):
        return torch.from_numpy(np.r_[np.int32(0), values.cumsum(dtype=np.int32)])

    return dict(prefix_index=torch.from_numpy(np.flatnonzero(pad.reshape(-1))),
                kv_indices=torch.from_numpy(np.concatenate(views)),
                q_cu=cumulative(q_lengths), kv_cu=cumulative(k_lengths),
                positions=torch.from_numpy(np.concatenate(positions)), max_q=int(q_lengths.max()), max_k=int(k_lengths.max()))


def eager_layout(pad, trajectory):
    """Native two-stream layout, with VLM [Prefix, Query] before Action."""
    b, width = pad.shape
    n_query = TRAJ_TOKENS if trajectory else 0
    total = width+n_query+ACTION_TOKENS
    visible = torch.zeros((b, total, total), dtype=torch.bool, device=pad.device)
    visible[:, :, :width] = pad[:, None, :]
    visible[:, :width, :] &= pad[:, :, None]
    end = width+n_query
    visible[:, width:end, width:end] = True
    visible[:, end:, end:] = True
    origin = pad.sum(dim=1, keepdim=True)
    positions = torch.cat((pad.cumsum(dim=1)-1, origin+torch.arange(n_query, device=pad.device),
                           origin+torch.arange(ACTION_TOKENS, device=pad.device)), dim=1)
    return visible, positions


def hidden_states(policy, prefix, action, query, condition, packing, recompute):
    from flash_attn import flash_attn_varlen_func
    from transformers.models.gemma import modeling_gemma as gemma

    backbone = policy.paligemma_with_expert
    vlm, expert = backbone.paligemma.language_model, backbone.gemma_expert.model
    pre = prefix.flatten(0, 1).index_select(0, packing['prefix_index']).to(torch.bfloat16)
    action = action.to(torch.bfloat16)
    query = query.to(torch.bfloat16) if query is not None else None
    prefix_count, action_count = len(pre), action.shape[0]*ACTION_TOKENS
    rotary = vlm.rotary_emb(pre, packing['positions'][None])

    def layer_call(index, pre, action, query, condition):
        v_layer, a_layer = vlm.layers[index], expert.layers[index]
        streams = [(v_layer, pre, None), (a_layer, action, condition)]
        if query is not None:
            streams.append((v_layer, query, None))
        gates, queries, keys, values = [], [], [], []
        for layer, residual, clock in streams:
            h, gate = layer.input_layernorm(residual, cond=clock)
            att = layer.self_attn
            shape = (h.numel()//h.shape[-1], -1, att.head_dim)
            queries.append(att.q_proj(h).reshape(shape))
            keys.append(att.k_proj(h).reshape(shape))
            values.append(att.v_proj(h).reshape(shape))
            gates.append(gate)
        q, k = gemma.apply_rotary_pos_emb(torch.cat(queries)[None], torch.cat(keys)[None], *rotary, unsqueeze_dim=2)
        copies = len(streams)

        def gather(t):
            return torch.cat([t]*copies).index_select(0, packing['kv_indices'])

        out = flash_attn_varlen_func(q[0].contiguous(), gather(k[0]), gather(torch.cat(values)),
                                    packing['q_cu'], packing['kv_cu'], packing['max_q'], packing['max_k'],
                                    dropout_p=0., softmax_scale=v_layer.self_attn.scaling, causal=False,
                                    deterministic=True).flatten(1)
        sections = [out[:prefix_count], out[prefix_count:prefix_count+action_count]]
        if query is not None:
            sections.append(out[prefix_count+action_count:])
        updated = []
        for (layer, residual, clock), gate, value in zip(streams, gates, sections, strict=True):
            value = layer.self_attn.o_proj(value.reshape(*residual.shape[:-1], -1))
            residual = gemma._gated_residual(residual, value, gate)
            h, gate = layer.post_attention_layernorm(residual, cond=clock)
            updated.append(gemma._gated_residual(residual, layer.mlp(h), gate))
        return (*updated, None) if query is None else tuple(updated)

    for index in range(len(vlm.layers)):
        args = (index, pre, action, query, condition)
        if recompute:
            pre, action, query = checkpoint(layer_call, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            pre, action, query = layer_call(*args)
    query_out = vlm.norm(query, cond=None)[0] if query is not None else None
    return expert.norm(action, cond=condition)[0], query_out
