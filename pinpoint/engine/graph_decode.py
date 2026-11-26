from __future__ import annotations

import torch

from pinpoint.engine import pack as pk
from pinpoint.engine import qtail_cache as sa


def fill_pack(G, sel, n0, cap_new):
    for lid, st in G.st.items():
        n = int(st.cld[0]); K = st.Kd[0].permute(1, 0, 2); V = st.Vd[0].permute(1, 0, 2)
        nb, lo = sa.lo_of(n0 - 1)
        R = st.Hq
        pos = sel[lid].long()
        pos = torch.where(pos >= lo, torch.full_like(pos, -1), pos)
        sinks = torch.arange(sa.SINK, device=st.dev)[None].expand(R, -1)
        tail = torch.arange(lo, n, device=st.dev)[None].expand(R, -1)
        pos = torch.cat([sinks, tail, pos], 1)
        valid = pos >= 0
        L0 = int(valid.sum(1).max())
        order = torch.argsort(valid.int(), dim=1, descending=True, stable=True)
        pos = pos.gather(1, order)[:, :L0]; valid = valid.gather(1, order)[:, :L0]
        lens = valid.sum(1).int()
        gidx = (torch.arange(R, device=st.dev) // st.G)[:, None]
        Lcap = L0 + cap_new
        if getattr(st, "Kp", None) is None or st.Kp.shape[1] < Lcap or st.Kp.shape[0] != R:
            st.Kp = torch.zeros(R, Lcap, 1, st.dh, dtype=st.Kd.dtype, device=st.dev)
            st.Vp = torch.zeros(R, Lcap, 1, st.dv, dtype=st.Vd.dtype, device=st.dev)
            st.clp = torch.zeros(R, dtype=torch.int32, device=st.dev)
            st.arh = torch.arange(R, device=st.dev)
        pc = pos.clamp_min(0)
        st.Kp[:, :L0, 0] = K[gidx, pc]; st.Vp[:, :L0, 0] = V[gidx, pc]
        st.clp.copy_(lens); st.mode = pk.MODE
