"""PointPref v2: full last-layer liveness (query, output projection, norm and MLP run on the final rows only)."""
from __future__ import annotations
import sys

TERMINAL_LAYER = 63
R_ROWS = 64
STATE = dict(on=False, mode="slice", R=R_ROWS, skipped_chunks=0, last_chunks=0, rows_last=0, orig=None, trace=[])


def _rope_one(x, cos, sin, rotate_half):
    cos = cos.unsqueeze(1); sin = sin.unsqueeze(1)
    rd = cos.shape[-1]
    xr, xp = x[..., :rd], x[..., rd:]
    import torch
    return torch.cat([(xr * cos) + (rotate_half(xr) * sin), xp], dim=-1)


def _make_forward(layer, orig):
    import torch
    from pinpoint.engine import qwen_decode as qd
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    mod = sys.modules[type(layer.self_attn).__module__]
    rotate_half = mod.rotate_half
    eager = mod.eager_attention_forward

    def fwd(hidden_states, position_embeddings=None, attention_mask=None, position_ids=None, past_key_values=None, **kwargs):
        n = hidden_states.shape[1]
        if (not STATE["on"]) or n <= 2 or past_key_values is None:
            return orig(hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask, position_ids=position_ids,
                        past_key_values=past_key_values, **kwargs)
        attn = layer.self_attn
        hd = attn.head_dim
        last = bool(qd.CHUNK["last"])
        R = min(int(STATE["R"]), n)
        h = layer.input_layernorm(hidden_states)
        cos, sin = position_embeddings
        shp = (1, n, -1, hd)
        k = attn.k_norm(attn.k_proj(h).view(shp)).transpose(1, 2)
        v = attn.v_proj(h).view(shp).transpose(1, 2)
        k = _rope_one(k, cos, sin, rotate_half)
        if not last:
            past_key_values.update(k, v, layer.self_attn.layer_idx)
            STATE["skipped_chunks"] += 1
            return hidden_states[:, -1:]
        STATE["last_chunks"] += 1; STATE["rows_last"] += R
        qg = attn.q_proj(h[:, n - R:]).view(1, R, -1, hd * 2)
        q, gate = torch.chunk(qg, 2, dim=-1)
        gate = gate.reshape(1, R, -1)
        q = attn.q_norm(q.reshape(1, R, -1, hd)).transpose(1, 2)
        q = _rope_one(q, cos[:, n - R:], sin[:, n - R:], rotate_half)
        k, v = past_key_values.update(k, v, layer.self_attn.layer_idx)
        interface = ALL_ATTENTION_FUNCTIONS.get_interface(attn.config._attn_implementation, eager)
        out, _ = interface(attn, q, k, v, attention_mask, dropout=0.0, scaling=attn.scaling, **kwargs)
        out = out.reshape(1, R, -1).contiguous()
        out = out * torch.sigmoid(gate)
        out = attn.o_proj(out)
        x = hidden_states[:, n - R:] + out
        y = layer.mlp(layer.post_attention_layernorm(x))
        return x + y
    return fwd


def enable(G, on, mode="slice", R=R_ROWS):
    layer = G.layers[TERMINAL_LAYER]
    STATE.update(on=bool(on), mode=mode, R=int(R), skipped_chunks=0, last_chunks=0, rows_last=0)
    if not on:
        layer.__dict__.pop("forward", None)
        return "orig"
    orig = layer.__class__.forward.__get__(layer, layer.__class__)
    f = _make_forward(layer, orig)
    if mode == "full":
        from pinpoint.prefill import pointpref_v1 as PPF
        from pinpoint.engine import qwen_decode as qd
        PPF.install()
        inner = f

        def f(hidden_states, position_embeddings=None, attention_mask=None, position_ids=None, past_key_values=None, **kw):
            n = hidden_states.shape[1]
            if n > 2 and past_key_values is not None and qd.CHUNK["last"]:
                PPF.STATE.update(active=True, R=int(R), verify=False)
                try:
                    return orig(hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask, position_ids=position_ids,
                                past_key_values=past_key_values, **kw)
                finally:
                    PPF.STATE["active"] = False
            return inner(hidden_states, position_embeddings, attention_mask, position_ids, past_key_values, **kw)
    layer.forward = f
    return "v2-" + mode


def summary():
    return dict(mode=STATE["mode"], R=STATE["R"], skipped_chunks=STATE["skipped_chunks"], last_chunks=STATE["last_chunks"], rows_last=STATE["rows_last"])
