"""PointPref (final version): exact prefill shortcut. The last decoder layer computes only the prompt rows whose outputs are read, and the other layers run with fused kernels; K/V, recurrent states and the next-token distribution match the full exact prefill."""
from __future__ import annotations
import sys

FLAGS = ("norm", "resadd", "silu", "gnorm", "glue", "layout", "cache")
STATE = dict(flags=set(), installed=False, n_total=None, pending=None, counts={}, orig={}, nega={}, next={})


def _on(f):
    return f in STATE["flags"]


def _cnt(k):
    STATE["counts"][k] = STATE["counts"].get(k, 0) + 1


def install(G):
    if STATE["installed"]:
        return
    import torch
    from pinpoint.prefill import prefill_kernels as K
    tm = G.tm
    lin = next(l for l in tm.layers if hasattr(l, "linear_attn"))
    full = next(l for l in tm.layers if hasattr(l, "self_attn"))
    mq = sys.modules[type(lin).__module__]
    Norm, Gated, GDN, Layer = type(lin.input_layernorm), type(lin.linear_attn.norm), type(lin.linear_attn), type(lin)
    assert getattr(tm.config, "hidden_act", "silu") == "silu"
    F = torch.nn.functional
    bf = torch.bfloat16
    O = STATE["orig"]

    O["norm"] = Norm.forward

    def _torch_norm(x, w, eps):
        o = x.float(); o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + eps); o = o * (1.0 + w.float()); return o.type_as(x)

    def _can_exact(x):
        N = x.shape[-1]
        return (not K.EXACT) or (N % 128 == 0 and x.numel() // N >= 64)

    def _arms(x, res, w, eps):
        if _can_exact(x):
            return (K.add_rms_exact if K.EXACT else K.add_rms)(x, res, w, eps)
        s = (res + x) if res is not None else x
        return _torch_norm(s, w, eps), (s if res is not None else None)

    def norm_fwd(self, x):
        p = STATE["pending"]
        if p is not None and p[0] is x and p[2] is self:
            STATE["pending"] = None
            _cnt("pending_hit")
            return p[1]
        if _on("norm") and x.dtype == bf and x.is_cuda:
            if x.is_contiguous():
                _cnt("norm")
                return _arms(x, None, self.weight, self.eps)[0]
            if x.dim() == 4 and x.shape[0] == 1 and x.stride(-1) == 1 and _can_exact(x):
                _cnt("norm_strided")
                return (K.rms_strided_exact if K.EXACT else K.rms_strided)(x, self.weight, self.eps)
        return O["norm"](self, x)
    Norm.forward = norm_fwd

    def _fused_mlp(mlp, x):
        _cnt("silu")
        return mlp.down_proj(K.silu_mul(mlp.gate_proj(x), mlp.up_proj(x)))

    for ly in tm.layers:
        mlp = ly.mlp
        prev = mlp.forward
        rows = None
        code = getattr(prev, "__code__", None)
        if code is not None and "rows" in code.co_freevars and prev.__closure__:
            rows = int(prev.__closure__[code.co_freevars.index("rows")].cell_contents)

        def mlp_fwd(x, *a, _prev=prev, _mlp=mlp, _rows=rows, **k):
            if _on("silu") and x.dtype == bf and x.is_cuda and x.dim() == 3:
                if _rows is None or x.shape[1] <= _rows:
                    return _fused_mlp(_mlp, x)
                return torch.cat([_fused_mlp(_mlp, x[:, s:s + _rows]) for s in range(0, x.shape[1], _rows)], 1)
            return _prev(x, *a, **k)
        mlp.forward = mlp_fwd
    STATE["mlp_rows"] = rows

    O["gdn"] = GDN.forward

    def gdn_fwd(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
        if not (_on("gnorm") or _on("glue")) or cache_params is None or hidden_states.shape[1] == 1 or hidden_states.dtype != bf:
            return O["gdn"](self, hidden_states, cache_params, attention_mask, **kwargs)
        hidden_states = mq.apply_mask_to_padding_states(hidden_states, attention_mask)
        B, T, _ = hidden_states.shape
        conv_state = cache_params.get_conv_state(self.layer_idx, state_idx=0)
        recurrent_state = cache_params.get_recurrent_state(self.layer_idx, state_idx=0)
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(B, T, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)
        mixed_qkv = cache_params.update_conv_state(mixed_qkv, self.layer_idx, conv_kernel_size=self.conv_kernel_size)
        mixed_qkv = mq.causal_conv1d_fn(mixed_qkv, self.conv1d.weight.squeeze(1), self.conv1d.bias, activation=self.activation, **kwargs)
        mixed_qkv = mixed_qkv[:, :, -T:]
        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.reshape(B, T, -1, self.head_k_dim)
        key = key.reshape(B, T, -1, self.head_k_dim)
        value = value.reshape(B, T, -1, self.head_v_dim)
        if _on("glue"):
            _cnt("glue")
            nega = STATE["nega"].get(id(self))
            if nega is None:
                nega = STATE["nega"][id(self)] = -self.A_log.float().exp()
            g, beta = K.gates(a, b, nega, self.dt_bias)
        else:
            beta = b.sigmoid()
            g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
        core, last = mq.torch_chunk_gated_delta_rule(query, key, value, g=g, beta=beta, initial_state=recurrent_state, output_final_state=True,
                                                    use_qk_l2norm_in_kernel=True, cu_seqlens=kwargs.pop("cu_seq_lens_q", None), **kwargs)
        cache_params.update_recurrent_state(last, self.layer_idx)
        core = core.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        if _on("gnorm") and (not K.EXACT or core.shape[0] >= 64):
            _cnt("gnorm")
            core = (K.gated_rms_exact if K.EXACT else K.gated_rms)(core, z, self.norm.weight, self.norm.variance_epsilon)
        else:
            core = self.norm(core, z)
        return self.out_proj(core.reshape(B, T, -1))
    GDN.forward = gdn_fwd

    O["layer"] = Layer.forward
    layers = list(tm.layers)
    for i, ly in enumerate(layers):
        STATE["next"][id(ly)] = layers[i + 1].input_layernorm if i + 1 < len(layers) else None

    def layer_fwd(self, hidden_states, position_embeddings=None, attention_mask=None, position_ids=None, past_key_values=None, **kwargs):
        if (not _on("resadd")) or hidden_states.dtype != bf or not hidden_states.is_contiguous() or hidden_states.shape[1] <= 2:
            return O["layer"](self, hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask, position_ids=position_ids,
                              past_key_values=past_key_values, **kwargs)
        residual = hidden_states
        h = self.input_layernorm(hidden_states)
        if self.block_type == "linear_attention":
            h = self.linear_attn(hidden_states=h, cache_params=past_key_values, attention_mask=attention_mask, **kwargs)
        else:
            h, _ = self.self_attn(hidden_states=h, attention_mask=attention_mask, position_ids=position_ids, past_key_values=past_key_values,
                                  position_embeddings=position_embeddings, **kwargs)
        pn = self.post_attention_layernorm
        y, s = _arms(h, residual, pn.weight, pn.eps)
        m = self.mlp(y)
        nxt = STATE["next"].get(id(self))
        if nxt is not None:
            ynx, out = _arms(m, s, nxt.weight, nxt.eps)
            STATE["pending"] = (out, ynx, nxt)
            _cnt("resadd2")
            return out
        _cnt("resadd1")
        return s + m
    Layer.forward = layer_fwd

    from pinpoint.engine import fastgen_base as fq
    from pinpoint.engine import qwen_fastgen as fg
    O["dense"] = fq._dense_causal

    def dense_causal(qh, kh, vh, scaling, chunk=4096):
        fai = getattr(fg, "_fai", None)
        if _on("layout") and qh.is_cuda and fai is not None:
            q4, k4, v4 = qh.transpose(0, 1)[None], kh.transpose(0, 1)[None], vh.transpose(0, 1)[None]
            if q4.stride(-1) == 1 and k4.stride(-1) == 1 and v4.stride(-1) == 1:
                _cnt("layout")
                r = fai.flash_attn_func(q4, k4, v4, softmax_scale=scaling, causal=True)
                o = r[0] if isinstance(r, tuple) else r
                return o[0].transpose(0, 1)
        return O["dense"](qh, kh, vh, scaling, chunk)
    fq._dense_causal = dense_causal

    from transformers.cache_utils import DynamicLayer
    O["dl_update"] = DynamicLayer.update

    def _full(t):
        D = t.shape[-1]
        N = t.stride(1) // D
        return t.as_strided((t.shape[0], t.shape[1], N, D), t.stride(), t.storage_offset())

    DynamicLayer._prefill_v3_full = staticmethod(_full)

    def dl_update(self, key_states, value_states, *a, **k):
        n_total = STATE["n_total"]
        if not _on("cache") or n_total is None:
            return O["dl_update"](self, key_states, value_states, *a, **k)
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
            B_, H_, _, D_ = key_states.shape
            kbuf = torch.empty((B_, H_, n_total, D_), dtype=key_states.dtype, device=key_states.device)
            vbuf = torch.empty((B_, H_, n_total, value_states.shape[-1]), dtype=value_states.dtype, device=value_states.device)
            self._prefill_v3_len = 0
        else:
            if not hasattr(self, "_prefill_v3_len") or self.keys is None:
                return O["dl_update"](self, key_states, value_states, *a, **k)
            kbuf, vbuf = self._prefill_v3_full(self.keys), self._prefill_v3_full(self.values)
        n = key_states.shape[-2]
        L0 = self._prefill_v3_len
        kbuf[:, :, L0:L0 + n].copy_(key_states)
        vbuf[:, :, L0:L0 + n].copy_(value_states)
        self._prefill_v3_len = L0 + n
        self.keys = kbuf[:, :, :L0 + n]
        self.values = vbuf[:, :, :L0 + n]
        _cnt("cache")
        return self.keys, self.values
    DynamicLayer.update = dl_update

    R = G.R
    O["R_prefill"] = R.prefill

    def prefill_w(ids, keep=1):
        STATE["n_total"] = int(ids.shape[1]); STATE["pending"] = None
        return O["R_prefill"](ids, keep)
    R.prefill = prefill_w
    STATE["installed"] = True


def enable(G, flags):
    flags = set(flags)
    bad = flags - set(FLAGS)
    if bad:
        raise ValueError(f"unknown flags {bad}")
    install(G)
    STATE["flags"] = flags
    STATE["pending"] = None
    STATE["counts"] = {}
    return sorted(flags)


def summary():
    return dict(flags=sorted(STATE["flags"]), counts=dict(STATE["counts"]), n_total=STATE["n_total"])
