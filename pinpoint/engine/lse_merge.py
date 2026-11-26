from __future__ import annotations
import torch


def lse_merge(o1, l1, o2, l2):
    dt = torch.promote_types(torch.promote_types(o1.dtype, o2.dtype), torch.float32)
    l1 = l1.to(dt)
    l2 = l2.to(dt)
    lse = torch.logaddexp(l1, l2)
    safe = torch.where(torch.isfinite(lse), lse, torch.zeros_like(lse))
    w1 = torch.exp(l1 - safe)
    w2 = torch.exp(l2 - safe)
    w1 = torch.where(l1 == -float("inf"), torch.zeros_like(w1), w1)
    w2 = torch.where(l2 == -float("inf"), torch.zeros_like(w2), w2)
    a = torch.where(w1.unsqueeze(-1) == 0, torch.zeros((), dtype=dt, device=o1.device), o1.to(dt) * w1.unsqueeze(-1))
    b = torch.where(w2.unsqueeze(-1) == 0, torch.zeros((), dtype=dt, device=o2.device), o2.to(dt) * w2.unsqueeze(-1))
    return a + b, lse
