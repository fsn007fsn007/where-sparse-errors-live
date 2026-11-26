from __future__ import annotations

from pinpoint.engine import hybrid_engine as ch
from pinpoint.engine import engine_run as pir
from pinpoint.engine import qwen_fastgen as fg

MODE = "packpack"
pir.STATE_T = tuple(pir.STATE_T) + ("clp",)

_orig_snapshot = fg.FastGen._snapshot


def _snapshot(self):
    snap = _orig_snapshot(self)
    for st in self.st.values():
        if getattr(st, "clp", None) is not None:
            snap.append((st.clp, st.clp.clone()))
    return snap


fg.FastGen._snapshot = _snapshot

_prev_step = ch.BStateHybrid.step


def _step(self, q, k, v):
    if self.mode != MODE:
        return _prev_step(self, q, k, v)
    slot = self.cld.long()
    self.Kd[self.ar, slot] = k
    self.Vd[self.ar, slot] = v
    self.cld.add_(1)
    G = self.G
    s = self.clp.long()
    self.Kp[self.arh, s, 0] = k[0].repeat_interleave(G, 0)
    self.Vp[self.arh, s, 0] = v[0].repeat_interleave(G, 0)
    self.clp.add_(1)
    o = fg._fai.flash_attn_with_kvcache(q[0][:, None, None, :].contiguous(), self.Kp, self.Vp, cache_seqlens=self.clp,
                                        softmax_scale=self.scaling, causal=False)
    o = o[0] if isinstance(o, (tuple, list)) else o
    return o.view(self.Bt, self.Hq, self.dv).float()


ch.BStateHybrid.step = _step
