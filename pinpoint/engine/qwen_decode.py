from __future__ import annotations

import os

import torch

from pinpoint.engine import attn_hook

FULL_LAYERS = tuple(range(3, 64, 4))
LAST_CACHE = {"cache": None}


CHUNK = {"last": True}


class DecLayer:
    """Attention hook of one full-attention layer (prefill only; decode steps are installed by the arm modules)."""

    def __init__(self, layer, B=2048, R=1, sink=64):
        self.layer = layer
        self.B, self.R, self.sink = B, R, sink
        self.stash = None
        self.cfg = dict(mode="exact", params=dict(engdec=self))

    def reset(self):
        pass


def _eos_ids(model, tok):
    ids = set()
    for src in (getattr(model, "generation_config", None), model.config, getattr(model.config, "text_config", None)):
        e = getattr(src, "eos_token_id", None) if src is not None else None
        if e is not None:
            ids.update(e if isinstance(e, (list, tuple)) else [e])
    if tok is not None and tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    return ids


class DecodeRunner:
    def __init__(self, model, tok, B=2048, R=1, sink=64, mlp_chunk=16384):
        self.model, self.tok = model, tok
        self.dev = next(model.parameters()).device
        self.B, self.R, self.sink = B, R, sink
        self.eos = _eos_ids(model, tok)
        self.mods = attn_hook.attention_modules(model)
        assert sorted(self.mods) == list(FULL_LAYERS), sorted(self.mods)
        attn_hook.register(model)
        self.real_impl = attn_hook._S["orig"]
        self.cfgs = [c for c in {id(c): c for c in
                                 [model.config, getattr(model.config, "text_config", None)]
                                 + [getattr(m, "config", None) for m in self.mods.values()] if c is not None}.values()]
        if mlp_chunk:
            chunk_mlps(model, mlp_chunk)
        self.layers, self.mode = {}, "native"
        self.set_mode("native")

    def _impl(self, name):
        for c in self.cfgs:
            c._attn_implementation = name

    def set_mode(self, mode):
        if mode not in ("native", "exact"):
            raise ValueError(f"unknown mode {mode!r}")
        attn_hook.reset_modes()
        self.layers = {}
        if mode == "native":
            self._impl(self.real_impl)
        else:
            self._impl(attn_hook.IMPL_NAME)
            for l in FULL_LAYERS:
                h = DecLayer(l, self.B, self.R, self.sink)
                self.layers[l] = h
                attn_hook._S["modes"][l] = h.cfg
        self.mode = mode

    def reset(self):
        for h in self.layers.values():
            h.reset()

    @torch.inference_mode()
    def prefill(self, ids, keep=1):
        self.reset()
        ch = int(os.environ.get("ENGINE_PREFILL_CHUNK", "0"))
        if ch and ids.shape[1] > ch:
            cache = None
            for s in range(0, ids.shape[1], ch):
                CHUNK["last"] = s + ch >= ids.shape[1]
                out = self.model(input_ids=ids[:, s:s + ch].to(self.dev), past_key_values=cache, use_cache=True, logits_to_keep=keep)
                cache = out.past_key_values
            CHUNK["last"] = True
            LAST_CACHE["cache"] = cache
            return out.logits, cache
        out = self.model(input_ids=ids.to(self.dev), use_cache=True, logits_to_keep=keep)
        LAST_CACHE["cache"] = out.past_key_values
        return out.logits, out.past_key_values


def chunk_mlps(model, rows):
    from pinpoint.engine.qwen_probe import text_model
    n = 0
    for layer in text_model(model).layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is None or getattr(mlp, "_eng_chunked", False):
            continue
        fwd = mlp.forward

        def f(x, *a, _fwd=fwd, **k):
            if x.dim() != 3 or x.shape[1] <= rows:
                return _fwd(x, *a, **k)
            return torch.cat([_fwd(x[:, s:s + rows], *a, **k) for s in range(0, x.shape[1], rows)], 1)

        mlp.forward, mlp._eng_chunked = f, True
        n += 1
    return n


def load_runner(config=None, **kw):
    from pinpoint.engine import qwen_probe
    cfg = qwen_probe.load_cfg(config)
    cfg["model"]["attn_impl_preference"] = ["flash_attention_3"]
    model, tok = qwen_probe.load_model(cfg)
    return DecodeRunner(model, tok, **kw), model, tok
