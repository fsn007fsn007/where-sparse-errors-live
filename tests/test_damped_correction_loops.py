import copy, os, sys, types
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch
from pinpoint.correction import correction_loops as PC
from pinpoint.correction import damped_correction_loops as PV

FAILS = []


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + ((" " + str(extra)) if (extra and not cond) else ""))
    if not cond:
        FAILS.append(name)


torch.manual_seed(1)
Hq, dv = 6, 16
sp = torch.randn(1, Hq, dv)
u = torch.randn(Hq, dv)
alpha = torch.rand(Hq)
alpha1 = torch.ones(Hq)
check("Corr with alpha = 1 equals SP bit for bit", torch.equal(PV.blend_corr(sp, alpha1, u), sp))
v1 = PC.blend_v1(sp, alpha, u)
corr = PV.blend_corr(sp, alpha, u)
check("Corr == SP + 0.5 (V1 - SP) (midpoint)", torch.allclose(corr, sp + 0.5 * (v1 - sp), atol=1e-6))
check("Corr is exactly midway between SP and V1", torch.allclose(corr - sp, 0.5 * (v1 - sp), atol=1e-6) and torch.allclose(v1 - corr, corr - sp, atol=1e-6))
check("Corr == SP + 0.5 (1 - alpha)(u - SP)", torch.allclose(corr, sp + 0.5 * (1 - alpha).reshape(1, -1, 1) * (u.reshape(1, Hq, dv) - sp), atol=1e-6))
check("alpha = 0 gives (SP + u) / 2", torch.allclose(PV.blend_corr(sp, torch.zeros(Hq), u), 0.5 * (sp + u.reshape(1, Hq, dv)), atol=1e-6))
check("Corr differs from SP when alpha < 1", not torch.allclose(corr, sp, atol=1e-4))

Hkv, G, dh, CAP, BLOCK, SINK = 2, 3, 16, 304, 8, 4
assert Hq == Hkv * G
n_valid, lo, nsel = 250, 200, 5
SC = 0.25
K = (torch.randn(CAP, Hkv, dh) * 2).to(torch.bfloat16)
V = torch.randn(CAP, Hkv, dv).to(torch.bfloat16)
q = (torch.randn(Hq, dh) * 2).to(torch.bfloat16)
top = torch.stack([torch.sort(torch.randperm(lo // BLOCK)[:nsel]).values for _ in range(Hq)]).long()
top[0, 0] = 0


class FakeSt:
    pass


def make_st():
    st = FakeSt()
    st.Hq, st.Hkv, st.G, st.dh, st.dv, st.scaling = Hq, Hkv, G, dh, dv, SC
    st.Kd = K.clone()[None]; st.Vd = V.clone()[None]
    st.cld = torch.tensor([n_valid], dtype=torch.int32)
    st._gq_lo = torch.tensor([lo]); st._gq_nblk = torch.tensor([lo // BLOCK])
    st._gq_qring = torch.zeros(Hq, 64, dh)
    st._fast_ids = {nsel: torch.zeros(Hq, nsel, dtype=torch.long)}
    LCAP = 120
    st.Kp = torch.zeros(Hq, LCAP, 1, dh, dtype=torch.bfloat16); st.Vp = torch.zeros(Hq, LCAP, 1, dv, dtype=torch.bfloat16)
    st.clp = torch.zeros(Hq, dtype=torch.int32)
    st.mode = "x"
    return st


class FakeG:
    pass


def _attend(st, qq):
    out = []
    for h in range(Hq):
        L = int(st.clp[h]); kk = st.Kp[h, :L, 0].float(); vv = st.Vp[h, :L, 0].float()
        out.append(torch.softmax((kk @ qq[0][h].float()) * SC, 0) @ vv)
    return torch.stack(out)[None]


class Cls:
    def step(self, qq, k, v):
        assert self.mode == "pk", self.mode
        slot = int(self.cld[0]); self.Kd[0, slot] = k[0]; self.Vd[0, slot] = v[0]; self.cld.add_(1)
        s = self.clp.long()
        for h in range(Hq):
            self.Kp[h, int(s[h]), 0] = k[0][h // G]; self.Vp[h, int(s[h]), 0] = v[0][h // G]
        self.clp.add_(1)
        return _attend(self, qq)


GA = types.SimpleNamespace(_append=lambda st, k, v: None, _attend=_attend)
FAST = types.SimpleNamespace(last_rows=lambda spec: None, fused_select_fast=lambda *a, **k: top.clone())
FASTREF = types.SimpleNamespace(pack_exact=lambda st, tp, nsel=5: None)
ch = types.SimpleNamespace(BStateHybrid=Cls)

try:
    PV.install(ch, "pk", GA, FASTREF, FAST, torch, SINK, BLOCK)
    check("install refuses without correction_loops.install", False)
except RuntimeError:
    check("install refuses without correction_loops.install", True)
PC.install(ch, "pk", GA, FASTREF, FAST, torch, SINK, BLOCK)
PV.install(ch, "pk", GA, FASTREF, FAST, torch, SINK, BLOCK)
PV.install(ch, "pk", GA, FASTREF, FAST, torch, SINK, BLOCK)
check("install is idempotent (dispatch wrapped once)", getattr(ch.BStateHybrid, "_dcorr_on", False))
check("dcorr keys distinct from the corr keys", PV.KEYS["Corr"]["pin"] not in (PC.KEYS["V1"]["pin"], PC.KEYS["V2"]["pin"]) and PV.PC_CORR not in (PC.PC_EV, PC.PC_V1, PC.PC_V2))

Gs = FakeG(); Gs.st = {3: make_st()}
st = Gs.st[3]
PC.CFG["spec"] = dict(nblocks=nsel)
PC.ensure_state(Gs, torch)
st.cld[0] = n_valid
for h in range(Hq):
    pos = list(range(SINK)) + list(range(lo, n_valid))
    st.Kp[h, :len(pos), 0] = st.Kd[0, torch.tensor(pos), h // G]; st.Vp[h, :len(pos), 0] = st.Vd[0, torch.tensor(pos), h // G]
    st.clp[h] = len(pos)
kn = (torch.randn(1, Hkv, dh) * 2).to(torch.bfloat16); vn = torch.randn(1, Hkv, dv).to(torch.bfloat16)
qq = (torch.randn(Hq, dh) * 2).to(torch.bfloat16)[None]

def run_plain(s):
    s = copy.deepcopy(s); s.mode = "pk"
    return Cls.step(s, qq, kn, vn), s

sp_ref, _ = run_plain(st)
st.mode = PV.PC_CORR
st_before_ring = st._gq_qring.clone()
st._pc_alpha.fill_(1.0); st._pc_u.zero_()
out_a1 = ch.BStateHybrid.step(st, qq, kn, vn)
check("Corr dispatch before the first refresh (alpha=1) equals the plain pack step bit for bit", torch.equal(out_a1, sp_ref))
check("Corr dispatch restores the mode string", st.mode == PV.PC_CORR)
check("Corr dispatch updates the query ring", not torch.equal(st._gq_qring, st_before_ring))

st2 = make_st(); st2.cld[0] = n_valid
for h in range(Hq):
    pos = list(range(SINK)) + list(range(lo, n_valid))
    st2.Kp[h, :len(pos), 0] = st2.Kd[0, torch.tensor(pos), h // G]; st2.Vp[h, :len(pos), 0] = st2.Vd[0, torch.tensor(pos), h // G]
    st2.clp[h] = len(pos)
PC.ensure_state(Gs, torch)
Gs.st = {3: st2}; PC.ensure_state(Gs, torch)
st2._pc_alpha.copy_(torch.rand(Hq)); st2._pc_u.copy_(torch.randn(Hq, dv))
st2.mode = PV.PC_CORR
sp2, _ = run_plain(st2)
st_corr = copy.deepcopy(st2); st_corr.mode = PV.PC_CORR
st_v1 = copy.deepcopy(st2); st_v1.mode = PC.PC_V1
st_sp = copy.deepcopy(st2); st_sp.mode = "pk"
out_corr = ch.BStateHybrid.step(st_corr, qq, kn, vn)
out_v1 = ch.BStateHybrid.step(st_v1, qq, kn, vn)
out_sp = ch.BStateHybrid.step(st_sp, qq, kn, vn)
want = PV.blend_corr(sp2, st2._pc_alpha, st2._pc_u)
check("Corr dispatch == blend_corr(plain pack step) with a non-trivial alpha, u", torch.allclose(out_corr, want, atol=1e-6))
check("Corr dispatch differs from V1 dispatch", not torch.allclose(out_corr, out_v1, atol=1e-4))
check("Corr dispatch is midway: Corr - SP == 0.5 (V1 - SP), same state", torch.allclose(out_corr - out_sp, 0.5 * (out_v1 - out_sp), atol=1e-5))
check("plain pack mode passes through unchanged (equals run_plain)", torch.equal(out_sp, sp2))

print("FAILS:", FAILS if FAILS else "none")
sys.exit(1 if FAILS else 0)
