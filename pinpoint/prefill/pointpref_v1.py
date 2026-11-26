"""PointPref v1: terminal-layer liveness. In the last layer only the final prompt rows need attention outputs; K/V are still written for all rows."""
from __future__ import annotations

R_MIN = 64
TERMINAL_LAYER = 63
STATE = dict(active=False, R=R_MIN, orig=None, calls=0, rows=0, verify=False, verify_max=None, verify_n=0, verify_ms=0.0, log=[])


def rows_needed(decode_rows: int = 1) -> int:
    return max(R_MIN, int(decode_rows))


def attn_rows(qh, kh, vh, scaling, R, full_fn):
    import torch
    Hq, n, _ = qh.shape
    R = min(int(R), n)
    out = torch.zeros(Hq, n, vh.shape[-1], dtype=qh.dtype, device=qh.device)
    out[:, n - R:] = full_fn(qh[:, n - R:], kh, vh, scaling)
    return out


def _wrap(orig):
    def _dense_causal(qh, kh, vh, scaling, chunk=4096):
        if not STATE["active"]:
            return orig(qh, kh, vh, scaling, chunk)
        R = STATE["R"]
        n = qh.shape[1]
        if n <= R:
            return orig(qh, kh, vh, scaling, chunk)
        out = attn_rows(qh, kh, vh, scaling, R, lambda q, k, v, s: orig(q, k, v, s, chunk))
        STATE["calls"] += 1; STATE["rows"] += R
        if STATE["verify"]:
            from pinpoint.engine import qwen_decode as qd
            if qd.CHUNK["last"]:
                import time, torch
                if qh.is_cuda:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                full = orig(qh, kh, vh, scaling, chunk)
                if qh.is_cuda:
                    torch.cuda.synchronize()
                STATE["verify_ms"] += (time.perf_counter() - t0) * 1e3
                d = float((full[:, n - R:].float() - out[:, n - R:].float()).abs().max())
                STATE["verify_max"] = d if STATE["verify_max"] is None else max(STATE["verify_max"], d)
                STATE["verify_n"] += 1
                del full
        return out
    return _dense_causal


def install():
    from pinpoint.engine import fastgen_base as fq
    if STATE["orig"] is not None:
        return
    STATE["orig"] = fq._dense_causal
    fq._dense_causal = _wrap(fq._dense_causal)


_CLS = {}


def layer_class():
    if "cls" in _CLS:
        return _CLS["cls"]
    from pinpoint.engine import prefill_layer as ea

    class PointPrefLayer(ea.ExactPrefillLayer):
        impl = "ExactPrefillLayer + PointPref (attention output of the terminal layer for the last R rows only)"

        def __call__(self, q, k, v, scaling):
            if q.shape[2] == 1:
                return super().__call__(q, k, v, scaling)
            STATE["active"] = True
            try:
                return super().__call__(q, k, v, scaling)
            finally:
                STATE["active"] = False

    _CLS["cls"] = PointPrefLayer
    return PointPrefLayer


def enable(G, on, R=None, verify=False):
    from pinpoint.engine import prefill_layer as ea
    install()
    STATE.update(R=rows_needed(1) if R is None else int(R), calls=0, rows=0, verify=bool(verify), verify_max=None, verify_n=0, verify_ms=0.0)
    h = G.R.layers[TERMINAL_LAYER]
    h.__class__ = layer_class() if on else ea.ExactPrefillLayer
    return type(h).__name__


def summary():
    return dict(R=STATE["R"], layer63_calls=STATE["calls"], rows_computed=STATE["rows"], verify_calls=STATE["verify_n"], verify_ms=STATE["verify_ms"],
                verify_max_abs_diff=STATE["verify_max"])
