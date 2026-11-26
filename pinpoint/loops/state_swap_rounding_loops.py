from __future__ import annotations

from pinpoint.loops import state_swap_loops as CL

CONTROL_C4S = "control_c4s"


def ensure_s_buffers(G, torch):
    CL.ensure_c4_buffers(G, torch)
    for st in G.st.values():
        if getattr(st, "_c4s_rnd", None) is None:
            st._c4s_rnd = torch.zeros(st.Hq * st.dv, dtype=torch.int32, device=st.Kd.device)


def make_refill_s(G, torch, seed):
    dev = next(iter(G.st.values())).Kd.device
    g = torch.Generator(device=dev)
    g.manual_seed(int(seed))

    def refill():
        for st in G.st.values():
            st._c4_noise.copy_(torch.randn(st._c4_noise.shape, generator=g, device=dev, dtype=torch.float32))
            st._c4s_rnd.copy_(torch.randint(0, 65536, st._c4s_rnd.shape, generator=g, device=dev, dtype=torch.int32))
    return refill


def stochastic_round_bf16_grid(y, rand_v, torch):
    yi = y.contiguous().view(torch.int32)
    return ((yi + rand_v) & -65536).view(torch.float32)


def install(ch, torch, dense_mode="fa3dense"):
    if getattr(ch.BStateHybrid, "_control2_on", False):
        return
    prev = ch.BStateHybrid.step

    def _dispatch(self, q, k, v):
        m = self.mode
        if m == CONTROL_C4S:
            self.mode = dense_mode
            try:
                o = prev(self, q, k, v)
            finally:
                self.mode = m
            CL.INFO["c4s_out_dtype"], CL.INFO["c4s_out_shape"] = str(o.dtype), list(o.shape)
            n = self._c4s_rnd.numel()
            y = o.float().reshape(-1, n) * (1.0 + self._c4_scale * self._c4_noise.reshape(-1))
            return stochastic_round_bf16_grid(y, self._c4s_rnd, torch).reshape(o.shape).to(o.dtype)
        return prev(self, q, k, v)

    ch.BStateHybrid.step = _dispatch
    ch.BStateHybrid._control2_on = True
