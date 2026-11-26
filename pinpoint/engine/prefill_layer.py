import hashlib
import time

import torch

from pinpoint.engine import fastgen_base as fb

STATS = {}


def _record(h, kh, vh, dt):
    s = STATS.setdefault(h.layer, dict(prefill_calls=0, attn_s=0.0))
    s["prefill_calls"] += 1
    s["attn_s"] += dt
    if h.layer in (3, 63):
        s[f"k_absmean_L{h.layer}"] = float(kh.float().abs().mean())
        s[f"k_sha_L{h.layer}"] = hashlib.sha256(kh[:, :256].float().cpu().numpy().tobytes()).hexdigest()[:16]


class ExactPrefillLayer(fb.PrefillLayer):
    impl = "fastgen_base._dense_causal (FA3 flash_attn_func causal, chunked SDPA fallback)"

    @torch.no_grad()
    def __call__(self, q, k, v, scaling):
        if q.shape[2] == 1:
            raise RuntimeError("single-token attention call outside the decode loop")
        torch.cuda.synchronize(); t = time.time()
        out = super().__call__(q, k, v, scaling)
        torch.cuda.synchronize()
        _record(self, k[0], v[0], time.time() - t)
        return out


def switch(G, kind="exact"):
    if kind != "exact":
        raise ValueError(f"unknown prefill kind {kind!r}")
    for l, h in G.R.layers.items():
        h.__class__ = ExactPrefillLayer
        h.stash = None
    return ExactPrefillLayer
