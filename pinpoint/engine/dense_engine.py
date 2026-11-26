from __future__ import annotations

from pinpoint.engine import hybrid_engine as ch
from pinpoint.engine import qwen_fastgen as fg


def _release(self):
    _orig_release(self)
    self.Kd = self.Vd = None


def _step_dense(self, q, k, v):
    slot = self.cld.long()
    self.Kd[self.ar, slot] = k
    self.Vd[self.ar, slot] = v
    self.cld.add_(1)
    o, _ = fg._fa3(q[:, None], self.Kd, self.Vd, self.cld, self.scaling)
    return o.view(self.Bt, self.Hq, self.dv).float()


_orig_release = ch.BStateHybrid.release
_orig_step = ch.BStateHybrid.step


def _step(self, q, k, v):
    if self.mode == "fa3dense":
        return _step_dense(self, q, k, v)
    return _orig_step(self, q, k, v)


ch.BStateHybrid.release = _release
ch.BStateHybrid.step = _step

_orig_snapshot = fg.FastGen._snapshot


def _snapshot(self):
    snap = _orig_snapshot(self)
    for st in self.st.values():
        if getattr(st, "cld", None) is not None:
            snap.append((st.cld, st.cld.clone()))
    return snap


fg.FastGen._snapshot = _snapshot


def install(G, dense_cap=0):
    for lid, st in G.st.items():
        st.lid = lid
        if dense_cap:
            st.dense_on, st.cap_d = True, dense_cap
            st.Kd = st.Vd = st.cld = None
