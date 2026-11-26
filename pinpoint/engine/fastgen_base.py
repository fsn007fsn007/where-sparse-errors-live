from __future__ import annotations

import torch

from pinpoint.engine import hybrid_engine as ch
from pinpoint.engine import qwen_decode as qd
from pinpoint.engine import qwen_fastgen as fg


class PrefillLayer(qd.DecLayer):
    """Exact prefill attention of one full-attention layer; stashes K/V for the decode-state loader."""

    @torch.no_grad()
    def __call__(self, q, k, v, scaling):
        if q.shape[2] == 1:
            raise RuntimeError("single-token attention call outside the decode loop")
        qh, kh, vh = q[0], k[0], v[0]
        o = _dense_causal(qh, kh, vh, scaling)
        if not qd.CHUNK["last"]:
            return o.transpose(0, 1)[None].to(q.dtype).contiguous()
        self.stash = dict(k=kh, v=vh)
        return o.transpose(0, 1)[None].to(q.dtype).contiguous()


def _dense_causal(qh, kh, vh, scaling, chunk=4096):
    Hq, n, _ = qh.shape
    G = Hq // kh.shape[0]
    off = kh.shape[1] - n
    fai = getattr(fg, "_fai", None)
    if qh.is_cuda and fai is not None:
        try:
            r = fai.flash_attn_func(qh.transpose(0, 1)[None].contiguous(), kh.transpose(0, 1)[None].contiguous(),
                                    vh.transpose(0, 1)[None].contiguous(), softmax_scale=scaling, causal=True)
            o = r[0] if isinstance(r, tuple) else r
            return o[0].transpose(0, 1).contiguous()
        except Exception as e:
            print("FA3 prefill failed, using chunked SDPA:", type(e).__name__, str(e)[:100], flush=True)
    kk, vv = kh.repeat_interleave(G, 0), vh.repeat_interleave(G, 0)
    out = torch.empty(Hq, n, vh.shape[-1], dtype=qh.dtype, device=qh.device)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        mask = torch.arange(off + e, device=qh.device)[None, :] <= (off + torch.arange(s, e, device=qh.device))[:, None]
        out[:, s:e] = torch.nn.functional.scaled_dot_product_attention(qh[None, :, s:e], kk[None, :, :off + e], vv[None, :, :off + e], attn_mask=mask, scale=scaling)[0]
    return out


class FastGenBase(fg.FastGen):
    def __init__(self, runner, Bt=4, check_every=16):
        super().__init__(runner, "exact", Bt=Bt, check_every=check_every, compile=False)
        for l in self.att_ids:
            old = self.st[l]
            a = self.layers[l].self_attn
            self.st[l] = ch.BStateHybrid(Bt, self.Hq, self.Hkv, self.dh, self.dh, B=runner.B, R=runner.R, sink=runner.sink,
                                         scaling=a.scaling, device=self.dev)
            del old
            h = runner.layers[l]
            h.__class__ = PrefillLayer
            self.st[l].handler = h
            self.st[l].lid = l
        torch.cuda.empty_cache()

    def _pre_step(self):
        B, R, sink = self.R.B, self.R.R, self.R.sink
        for b in range(self.Bt):
            i = self.n[b]
            if i >= sink:
                start = max(0, (i // B - R) * B)
                wl = self.n[b] - self.nsink[b] - self.nrem[b]
                m = min(start - sink - self.nrem[b], wl)
                if m > 0:
                    self.nrem[b] += m
            else:
                self.nsink[b] += 1
            self.n[b] += 1
