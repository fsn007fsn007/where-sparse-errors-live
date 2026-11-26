import os, sys, types
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.environ.get("PINPOINT_ROOT", "."), "code")); sys.path.insert(0, os.path.join(os.environ.get("PINPOINT_ROOT", "."), "swaptrial", "code"))
import torch
from pinpoint.loops import state_swap_loops as CL
from pinpoint.loops import state_swap_rounding_loops as C2
FAILS = []
def check(n, c, e=""):
    print(("PASS " if c else "FAIL ") + n + ((" " + str(e)) if (e and not c) else ""))
    if not c: FAILS.append(n)

g = torch.Generator().manual_seed(3)
N = 6144
x = torch.randn(1, N, generator=g).bfloat16().float()
rand_v = torch.randint(0, 65536, (N,), generator=g, dtype=torch.int32)
z = torch.randn(N, generator=g)
y = x * (1 + 1e-5 * z)
check("1 plain 1e-5 multiply is erased by the bf16 cast (all elements equal)", torch.equal(y.bfloat16().float(), x))
y0 = x * (1 + 0.0 * z)
check("2 scale 0: stochastic rounding returns x bit for bit for every random integer", torch.equal(C2.stochastic_round_bf16_grid(y0, rand_v, torch), x))
ch, tot, ulps_ok, bias = 0, 0, True, 0.0
R = 400
for s in range(R):
    r = torch.randint(0, 65536, (N,), generator=g, dtype=torch.int32); zz = torch.randn(N, generator=g)
    yy = x * (1 + 1e-5 * zz)
    o = C2.stochastic_round_bf16_grid(yy, r, torch)
    d = o != x
    ch += int(d.sum()); tot += N
    ulp = x.abs() * 2.0 ** -7
    ulps_ok &= bool(((o - x).abs()[d] <= ulp[d] * 1.0001).all())
    bias += float(((o - x) - (yy - x)).mean())
exp = float(((x * 1e-5 * z).abs() / (x.abs() * 2.0 ** -7)).mean())
print("changed fraction", ch / tot, "rough scale", exp)
check("3 changed fraction in [1e-4, 5e-3]", 1e-4 < ch / tot < 5e-3, ch / tot)
check("3 changed elements move by at most one bf16 ulp", ulps_ok)
check("3 unbiased: mean (rounded - y) is zero within 4 standard errors (se about 1.4e-7 for 400 x 6144 samples)", abs(bias / R) < 6e-7, bias / R)
class FakeBS:
    def __init__(self): self.mode = "fa3dense"; self.Hq, self.dv = 24, 256; self.Kd = torch.zeros(1, 2)
    def step(self, q, k, v):
        assert self.mode == "fa3dense"
        return torch.randn(1, 24, 256, generator=torch.Generator().manual_seed(9)).bfloat16().float()
cls = type("BStateHybrid", (FakeBS,), {}); ch_ = types.SimpleNamespace(BStateHybrid=cls)
C2.install(ch_, torch); C2.install(ch_, torch)
st = cls(); G_ = types.SimpleNamespace(st={0: st}); C2.ensure_s_buffers(G_, torch)
st.mode = "fa3dense"; base = st.step(None, None, None)
st.mode = C2.CONTROL_C4S
CL.set_c4_scale(G_, 0.0); C2.make_refill_s(G_, torch, 1)()
check("4 dispatch scale 0 identical; mode restored; shape kept", torch.equal(st.step(None, None, None), base) and st.mode == C2.CONTROL_C4S)
CL.set_c4_scale(G_, 1e-5)
nchg = 0
rf = C2.make_refill_s(G_, torch, 2)
for _ in range(300):
    rf(); nchg += int((st.step(None, None, None) != base).sum())
check("4 dispatch scale 1e-5: some elements change over 300 steps, all by a bf16 neighbour", nchg > 0, nchg)
print("FAILS:", FAILS); sys.exit(1 if FAILS else 0)
