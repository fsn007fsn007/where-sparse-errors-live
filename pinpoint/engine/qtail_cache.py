"""Block layout constants and the capture of the last query rows of the prompt (kept for the decode state)."""
from __future__ import annotations

from pinpoint.engine import qwen_decode as qd
from pinpoint.engine import fastgen_base as fb

SINK, WIN, NTAIL = 4, 512, 64

_orig_call = fb.PrefillLayer.__call__


def _call(self, q, k, v, scaling):
    out = _orig_call(self, q, k, v, scaling)
    if q.shape[2] > 1 and qd.CHUNK["last"] and getattr(self, "stash", None) is not None:
        self.stash["qtail"] = q[0][:, -NTAIL:].detach().clone()
    return out


fb.PrefillLayer.__call__ = _call


def reset(G):
    for st in G.st.values():
        st.my = None


def lo_of(p):
    """(number of full 512-key blocks below the recent window, first key of the window) for a cache of p + 1 keys."""
    nb = max(0, (p - WIN + 1) // 512)
    return nb, max(nb * 512, SINK)
