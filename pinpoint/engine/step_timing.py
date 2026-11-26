from __future__ import annotations

import torch

from pinpoint.engine import qtail_cache as sa

NSEL, BS = 64, 128


def _layer_inputs(st):
    n = int(st.cld[0]); K = st.Kd[0].permute(1, 0, 2)
    nb, lo = sa.lo_of(n - 1)
    Q = st.qtail[:, -64:].float() * st.scaling
    return n, K, nb, lo, Q


def block_mass_fast(Q, K, t, nblk, chunk=65536):
    Hq, M, D = Q.shape; Hkv = K.shape[0]; G = Hq // Hkv; dev = Q.device
    out = torch.empty(Hq, nblk, device=dev)
    sel_end = nblk * BS
    for g in range(Hkv):
        Qg = Q[g * G:(g + 1) * G].reshape(G * M, D).to(torch.bfloat16)
        blse = torch.full((G * M, nblk), -float("inf"), device=dev); parts = []
        for a0 in range(0, t + 1, chunk):
            a1 = min(t + 1, a0 + chunk)
            lg = (Qg @ K[g, a0:a1].T).float()
            parts.append(torch.logsumexp(lg, 1))
            b1 = min(a1, sel_end)
            if b1 > a0:
                lb = lg[:, :b1 - a0]
                if a0 < sa.SINK:
                    lb = lb.clone(); lb[:, :sa.SINK - a0] = -float("inf")
                blse[:, a0 // BS:b1 // BS] = torch.logsumexp(lb.reshape(G * M, -1, BS), 2)
            del lg
        lse = torch.logsumexp(torch.stack(parts, 1), 1)
        out[g * G:(g + 1) * G] = torch.exp(blse - lse[:, None]).reshape(G, M, nblk).sum(1)
    return out
