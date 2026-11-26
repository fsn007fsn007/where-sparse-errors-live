from __future__ import annotations

import torch

from pinpoint.engine import qwen_decode as qd
from pinpoint.engine import qwen_fastgen as fg


class BStateHybrid(fg.BState):
    """Per-layer decode state: a dense bf16 K/V cache (Kd, Vd) and the steps that read it.

    Decode steps are installed by wrapping `step`; a mode that no wrapper handles is an error.
    """

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.nr = torch.zeros(self.Bt, dtype=torch.int64, device=self.dev)
        self.mode = "prefill"
        self.handler = None
        self.lid = None
        self.qtail = None
        self.my = None

    def release(self):
        pass

    def load(self, b):
        s = self.handler.stash
        self.nr[b] = 0
        if getattr(self, "dense_on", False) and s is not None:
            n = int(s["k"].shape[1])
            _dense_alloc(self, self.cap_d)
            assert n < self.cap_d, (n, self.cap_d)
            self.Kd[0, :n] = s["k"].transpose(0, 1).to(torch.bfloat16)
            self.Vd[0, :n] = s["v"].transpose(0, 1).to(torch.bfloat16)
            self.cld[0] = n
        h = self.handler
        if h is not None:
            h.stash = None
        c = qd.LAST_CACHE["cache"]
        if c is not None and self.lid is not None:
            try:
                lay = c.layers[self.lid]
                lay.keys = lay.values = None
            except Exception:
                pass
        torch.cuda.empty_cache()
        self.qtail = s.get("qtail") if s is not None else None
        self.my = None

    def step(self, q, k, v):
        raise ValueError(f"unknown decode mode {self.mode!r}")


def _dense_alloc(self, cap_d):
    self.cap_d = cap_d
    if getattr(self, "Kd", None) is None:
        self.Kd = torch.zeros(1, cap_d, self.Hkv, self.dh, dtype=torch.bfloat16, device=self.dev)
        self.Vd = torch.zeros(1, cap_d, self.Hkv, self.dv, dtype=torch.bfloat16, device=self.dev)
    if getattr(self, "cld", None) is None:
        self.cld = torch.zeros(1, dtype=torch.int32, device=self.dev)
