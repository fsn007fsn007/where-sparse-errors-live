"""Variant of the correction that estimates alpha from the dynamic log-sum-exp of the packed step."""
from __future__ import annotations

import torch

PCA_MODE = "MASSCORRa_a"
PCA_KEY_PIN = "MASSCORRa_pin"
DAMP = 0.5
_ORIG_ATTEND = None


def ensure_lse(G, torch_mod):
    for st in G.st.values():
        if getattr(st, "_MASSCORR_lse", None) is None:
            st._MASSCORR_lse = torch_mod.zeros(st.Hq, dtype=torch_mod.float32, device=st.Kd.device)
        st._MASSCORR_on = False


def set_arm(G, on: bool):
    for st in G.st.values():
        st._MASSCORR_on = bool(on)


def blend_a(sp, lse_s, zu, u):
    a = torch.sigmoid(lse_s - zu).reshape(1, -1, 1)
    return sp + DAMP * (1.0 - a) * (u.reshape(1, *u.shape) - sp)


def install_attend(GA, FG_dict_getter):
    global _ORIG_ATTEND
    if getattr(GA, "_MASSCORR_attend_on", False):
        return
    _ORIG_ATTEND = GA._attend

    def _attend_lse(st, q):
        if not getattr(st, "_MASSCORR_on", False):
            return _ORIG_ATTEND(st, q)
        r = FG_dict_getter()["fg"]._fai.flash_attn_with_kvcache(q[0][:, None, None, :].contiguous(), st.Kp, st.Vp, cache_seqlens=st.clp,
                                                                softmax_scale=st.scaling, causal=False, return_softmax_lse=True)
        st._MASSCORR_lse.copy_(r[1].reshape(st.Hq).float())
        return r[0].view(st.Bt, st.Hq, st.dv).float()

    GA._attend = _attend_lse
    GA._MASSCORR_attend_on = True


def install(ch, pack_mode):
    if getattr(ch.BStateHybrid, "_MASSCORRa_on", False):
        return
    prev = ch.BStateHybrid.step

    def _dispatch(self, q, k, v):
        m = self.mode
        if m == PCA_MODE:
            qn = (q[0].float() * self.scaling)[:, None, :]
            self._gq_qring.copy_(torch.cat([self._gq_qring[:, 1:], qn], 1))
            self.mode = pack_mode
            try:
                sp = prev(self, q, k, v)
            finally:
                self.mode = m
            return blend_a(sp, self._MASSCORR_lse, self._pc_zu, self._pc_u)
        return prev(self, q, k, v)

    ch.BStateHybrid.step = _dispatch
    ch.BStateHybrid._MASSCORRa_on = True


def lse_check(GA, st, q, torch_mod, pack_lse_fn):
    flag = getattr(st, "_MASSCORR_on", False)
    st._MASSCORR_on = True
    try:
        GA._attend(st, q)
        ref = pack_lse_fn(q[0], st.Kp, st.clp, st.scaling)
        return float((st._MASSCORR_lse - ref).abs().max())
    finally:
        st._MASSCORR_on = flag
