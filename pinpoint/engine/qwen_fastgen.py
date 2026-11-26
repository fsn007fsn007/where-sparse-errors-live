from __future__ import annotations

import os

import torch

from pinpoint.engine import qwen_decode as qd

try:
    import flash_attn_interface as _fai
except Exception:
    _fai = None


class BState:
    """Per-layer decode-state container (batch Bt); the decode step is installed by the arm modules."""

    def __init__(self, Bt, Hq, Hkv, dh, dv, *, B, R, sink, scaling, device):
        self.Bt, self.Hq, self.Hkv, self.G, self.dh, self.dv = Bt, Hq, Hkv, Hq // Hkv, dh, dv
        self.B, self.R, self.sink, self.scaling = B, R, sink, float(scaling)
        self.dev = torch.device(device)
        self.ar = torch.arange(Bt, device=self.dev)


class _LinCache:

    def __init__(self):
        self.conv, self.rec = {}, {}

    def get_conv_state(self, l, state_idx=0):
        return self.conv[l]

    def get_recurrent_state(self, l, state_idx=0):
        return self.rec[l]

    def is_recording_past(self, l):
        return False

    def update_recurrent_state(self, x, l, state_idx=0, **kw):
        self.rec[l].copy_(x)
        return self.rec[l]


def sample(logits, temperature, top_p, top_k, gen=None):
    if temperature <= 0:
        return logits.argmax(-1)
    x = logits / temperature
    if top_k and top_k > 0:
        v, i = x.topk(top_k, -1)
    else:
        v, i = x.sort(-1, descending=True)
    p = torch.softmax(v, -1)
    if top_p < 1.0:
        cs = p.cumsum(-1)
        p = torch.where(cs - p > top_p, torch.zeros_like(p), p)
    e = torch.empty_like(p).exponential_(generator=gen)
    j = (p / e).argmax(-1, keepdim=True)
    return i.gather(-1, j)[:, 0]


class FastGen:
    def __init__(self, runner: qd.DecodeRunner, mode="exact", Bt=16, check_every=16, compile=False):
        if mode != "exact":
            raise ValueError(f"unknown mode {mode!r}")
        self.compile = compile
        self._fn = None
        self.R, self.mode, self.Bt, self.K = runner, mode, Bt, check_every
        runner.set_mode(mode)
        self.model = runner.model
        from pinpoint.engine.qwen_probe import text_model
        self.tm = text_model(self.model)
        self.head = self.model.lm_head
        self.layers = list(self.tm.layers)
        self.dev = runner.dev
        cfg = self.model.config.text_config
        self.lin_ids = [i for i, l in enumerate(self.layers) if hasattr(l, "linear_attn")]
        self.att_ids = [i for i, l in enumerate(self.layers) if hasattr(l, "self_attn")]
        self.Hq, self.Hkv, self.dh = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.st = {}
        for l in self.att_ids:
            a = self.layers[l].self_attn
            self.st[l] = BState(Bt, self.Hq, self.Hkv, self.dh, self.dh, B=runner.B, R=runner.R, sink=runner.sink,
                                scaling=a.scaling, device=self.dev)
        for layer in self.layers:
            mlp = layer.mlp
            if getattr(mlp, "_eng_gu", None) is None:
                I = mlp.gate_proj.weight.shape[0]
                w = torch.cat([mlp.gate_proj.weight.data, mlp.up_proj.weight.data], 0)
                mlp.gate_proj.weight.data = w[:I]
                mlp.up_proj.weight.data = w[I:]
                mlp._eng_gu = w
                torch.cuda.empty_cache()
        self.lin = _LinCache()
        self.tok = torch.zeros(Bt, dtype=torch.long, device=self.dev)
        self.pos = torch.zeros(Bt, dtype=torch.long, device=self.dev)
        self.hist = torch.zeros(Bt, check_every, dtype=torch.long, device=self.dev)
        self.n = [0] * Bt; self.nrem = [0] * Bt; self.nsink = [0] * Bt
        self.graph, self.samp = None, None
        self.gen = torch.Generator(device=self.dev)

    @torch.inference_mode()
    def prefill_into(self, b, ids):
        ids = ids.view(1, -1)
        if os.environ.get("ENGINE_LEAN"):
            self.graph = None
            for st in self.st.values():
                if hasattr(st, "release"):
                    st.release()
            torch.cuda.empty_cache()
        logits, cache = self.R.prefill(ids)
        n = ids.shape[1]
        for l in self.lin_ids:
            c, r = cache.get_conv_state(l), cache.get_recurrent_state(l)
            if l not in self.lin.conv:
                self.lin.conv[l] = torch.zeros((self.Bt,) + tuple(c.shape[1:]), dtype=c.dtype, device=self.dev)
                self.lin.rec[l] = torch.zeros((self.Bt,) + tuple(r.shape[1:]), dtype=r.dtype, device=self.dev)
            self.lin.conv[l][b].copy_(c[0]); self.lin.rec[l][b].copy_(r[0])
        for l in self.att_ids:
            self.st[l].load(b)
            if os.environ.get("ENGINE_LEAN"):
                h = self.R.layers[l]
                h.state = None; h.stash = None
                cache.layers[l].keys = cache.layers[l].values = None
                torch.cuda.empty_cache()
        Bk, Rr, sink = self.R.B, self.R.R, self.R.sink
        start = max(0, ((n - 1) // Bk - Rr) * Bk)
        self.n[b], self.nrem[b], self.nsink[b] = n, max(0, min(start, n) - sink), min(n, sink)
        self.pos[b] = n
        self.R.reset()
        del cache
        return logits[0, -1].float()

    def _attn(self, l, a, h, cos, sin):
        Bt, dh = self.Bt, self.dh
        q, gate = torch.chunk(a.q_proj(h).view(Bt, 1, -1, dh * 2), 2, dim=-1)
        gate = gate.reshape(Bt, 1, -1)
        q = a.q_norm(q.reshape(Bt, 1, -1, dh)).transpose(1, 2)
        k = a.k_norm(a.k_proj(h).view(Bt, 1, -1, dh)).transpose(1, 2)
        v = a.v_proj(h).view(Bt, 1, -1, dh).transpose(1, 2)
        q, k = _rope(q, k, cos, sin)
        o = self.st[l].step(q[:, :, 0].contiguous(), k[:, :, 0].contiguous(), v[:, :, 0].contiguous())
        o = o.to(h.dtype).reshape(Bt, 1, -1) * torch.sigmoid(gate)
        return a.o_proj(o)

    def _mlp(self, mlp, x):
        w = mlp._eng_gu
        gu = torch.nn.functional.linear(x, w)
        g, u = gu.chunk(2, -1)
        return mlp.down_proj(torch.nn.functional.silu(g) * u)

    def _body(self):
        x = self.tm.embed_tokens(self.tok)[:, None, :]
        cos, sin = self.tm.rotary_emb(x, self.pos.view(1, self.Bt, 1).expand(3, self.Bt, 1))
        for i, layer in enumerate(self.layers):
            r = x
            h = layer.input_layernorm(x)
            if i in self.st:
                h = self._attn(i, layer.self_attn, h, cos, sin)
            else:
                h = layer.linear_attn(hidden_states=h, cache_params=self.lin, attention_mask=None)
            x = r + h
            x = x + self._mlp(layer.mlp, layer.post_attention_layernorm(x))
        x = self.tm.norm(x)
        logits = self.head(x[:, 0]).float()
        nxt = sample(logits, *self.samp)
        self.logits_out = logits
        self.tok.copy_(nxt)
        self.pos.add_(1)

    @torch.inference_mode()
    def _capture(self):
        snap = self._snapshot()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        if self._fn is None:
            self._fn = torch.compile(self._body, dynamic=False) if self.compile else self._body
        with torch.cuda.stream(s):
            for _ in range(3):
                self._fn()
                self._restore(snap)
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._fn()
        self._restore(snap)

    def _snapshot(self):
        t = [self.tok, self.pos]
        t += list(self.lin.conv.values()) + list(self.lin.rec.values())
        return [(x, x.clone()) for x in t]

    @staticmethod
    def _restore(snap):
        for x, c in snap:
            x.copy_(c)

    def step(self):
        self._pre_step()
        if self.graph is None:
            self._body()
        else:
            self.graph.replay()

    def set_sampling(self, temperature=0.0, top_p=1.0, top_k=0, seed=0):
        new = (float(temperature), float(top_p), int(top_k))
        if new != self.samp:
            self.samp, self.graph = new, None
        torch.cuda.manual_seed(seed)


@torch.compiler.disable
def _fa3(q, kc, vc, cl, scaling):
    r = _fai.flash_attn_with_kvcache(q, kc, vc, cache_seqlens=cl, softmax_scale=scaling, causal=False,
                                     return_softmax_lse=True)
    return r[0], r[1]


def _rope(q, k, cos, sin):
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
    return apply_rotary_pos_emb(q, k, cos, sin)
