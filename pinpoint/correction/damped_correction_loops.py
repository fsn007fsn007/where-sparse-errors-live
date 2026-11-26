"""Damped correction: out = SP + w * (blend - SP) with the fixed weight w = 0.5, where SP is the packed sparse output and blend = alpha * SP + (1 - alpha) * u."""
from __future__ import annotations

from pinpoint.correction import correction_loops as PC

PC_CORR = "dcorr_corr"
DAMP = 0.5
KEYS = {"Corr": {"pin": "dcorr_corr_pin", "refresh": "corr_ev"}}


def blend_corr(sp, alpha, u, damp=DAMP):
    v1 = PC.blend_v1(sp, alpha, u)
    return sp + damp * (v1 - sp)


def install(ch, pack_mode, GA, FASTREF, FAST, torch, sink, block):
    if getattr(ch.BStateHybrid, "_dcorr_on", False):
        return
    if not getattr(ch.BStateHybrid, "_corr_on", False):
        raise RuntimeError("damped_correction_loops.install must run after correction_loops.install")
    prev = ch.BStateHybrid.step

    def _dispatch(self, q, k, v):
        m = self.mode
        if m == PC_CORR:
            qn = (q[0].float() * self.scaling)[:, None, :]
            self._gq_qring.copy_(torch.cat([self._gq_qring[:, 1:], qn], 1))
            self.mode = pack_mode
            try:
                sp = prev(self, q, k, v)
            finally:
                self.mode = m
            return blend_corr(sp, self._pc_alpha, self._pc_u)
        return prev(self, q, k, v)

    ch.BStateHybrid.step = _dispatch
    ch.BStateHybrid._dcorr_on = True
