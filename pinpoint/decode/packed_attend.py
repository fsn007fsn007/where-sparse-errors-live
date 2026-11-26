"""Attention of one query over the packed buffer of a layer, returning the output and the log-sum-exp (FlashAttention-3 kvcache kernel)."""
from __future__ import annotations

from pinpoint.decode import graph_arms as GA


def attend_lse(st, q):
    r = GA._FG["fg"]._fai.flash_attn_with_kvcache(q[0][:, None, None, :].contiguous(), st.Kp, st.Vp, cache_seqlens=st.clp,
                                                  softmax_scale=st.scaling, causal=False, return_softmax_lse=True)
    o, lse = r[0], r[1]
    return o.view(st.Bt, st.Hq, st.dv).float()[0], lse.reshape(st.Hq).float()
