import math, os, sys, types
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch
from pinpoint.correction import correction_loops as PC

FAILS = []


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + ((" " + str(extra)) if (extra and not cond) else ""))
    if not cond:
        FAILS.append(name)


torch.manual_seed(0)
Hkv, G, dh, dv, CAP, BLOCK, SINK = 2, 3, 16, 16, 304, 8, 4
Hq = Hkv * G
n_valid, lo, nsel = 250, 200, 5
SC = 0.25
K = (torch.randn(CAP, Hkv, dh) * 2).to(torch.bfloat16)
V = torch.randn(CAP, Hkv, dv).to(torch.bfloat16)
q = (torch.randn(Hq, dh) * 2).to(torch.bfloat16)
top = torch.stack([torch.sort(torch.randperm(lo // BLOCK)[:nsel]).values for _ in range(Hq)]).long()
top[0, 0] = 0
n = torch.tensor([n_valid]); lot = torch.tensor([lo])


def brute(h):
    g = h // G
    pos = torch.arange(n_valid)
    sel = (pos < SINK) | (pos >= lo)
    for b in top[h].tolist():
        sel |= (pos // BLOCK) == b
    k = K[:n_valid, g].float(); v = V[:n_valid, g].float()
    s = (k @ q[h].float()) * SC
    Z = torch.logsumexp(s, 0)
    p = torch.softmax(s, 0)
    o = p @ v
    ps = torch.softmax(s[sel], 0)
    sp = ps @ v[sel]
    pu = torch.softmax(s[~sel], 0)
    u = pu @ v[~sel]
    return dict(o=o, sp=sp, u=u, Zs=torch.logsumexp(s[sel], 0), Zu=torch.logsumexp(s[~sel], 0), Z=Z, alpha=float(p[sel].sum()), sel=sel)


ex = PC.exact_pass(q, K, V, n, lot, top, SC, G, SINK, BLOCK, chunk=64)
okall = True
for h in range(Hq):
    b = brute(h)
    e = dict(o=(ex["o"][h] - b["o"]).abs().max(), u=(ex["u"][h] - b["u"]).abs().max(), Zu=abs(ex["Zu"][h] - b["Zu"]), Zs=abs(ex["Zs"][h] - b["Zs"]),
             Z=abs(ex["Z"][h] - b["Z"]), alpha=abs(ex["alpha"][h] - b["alpha"]), ab=abs(ex["alpha"][h] + ex["beta"][h] - 1))
    ident = (b["alpha"] * b["sp"] + (1 - b["alpha"]) * b["u"] - b["o"]).abs().max()
    if max(float(x) for x in e.values()) > 2e-4 or float(ident) > 2e-4:
        okall = False
        print("head", h, {k: float(v) for k, v in e.items()}, float(ident))
check("exact_pass matches brute force (o, u, Zu, Zs, Z, alpha, alpha+beta=1) for all heads", okall)
check("chunk size does not matter", torch.allclose(PC.exact_pass(q, K, V, n, lot, top, SC, G, SINK, BLOCK, chunk=CAP)["o"], ex["o"], atol=1e-5))
check("block 0 head selects sinks only once (alpha < 1, beta > 0)", bool((ex["beta"] > 0).all() and (ex["alpha"] < 1).all()))

sp = torch.randn(1, Hq, dv)
u = ex["u"]
v1 = PC.blend_v1(sp, torch.ones(Hq), u)
check("V1 with alpha = 1 equals SP exactly", torch.equal(v1, sp))
v2, w = PC.blend_v2(sp, torch.randn(Hq), torch.full((Hq,), float("-inf")), u)
check("V2 with Zu = -inf equals SP exactly", torch.equal(v2, sp) and bool((w == 1).all()))
spt = torch.stack([brute(h)["sp"] for h in range(Hq)])[None]
v1r = PC.blend_v1(spt, ex["alpha"], u)
v2r, w = PC.blend_v2(spt, ex["Zs"], ex["Zu"], u)
check("at the refresh logits V1 and V2 both equal the exact output", torch.allclose(v1r[0], ex["o"], atol=2e-4) and torch.allclose(v2r[0], ex["o"], atol=2e-4))
check("V2 weight at refresh == alpha", torch.allclose(w, ex["alpha"], atol=1e-5))

LC = 40
Kp = torch.randn(Hq, LC, 1, dh).to(torch.bfloat16)
clp = torch.tensor([10, 40, 1, 33, 7, 22], dtype=torch.int32)
zl = PC.pack_lse(q, Kp, clp, SC, chunk=16)
ref = torch.stack([torch.logsumexp((Kp[h, :int(clp[h]), 0].float() @ q[h].float()) * SC, 0) for h in range(Hq)])
check("pack_lse vs brute force (ragged clp, chunked)", torch.allclose(zl, ref, atol=1e-5), (zl - ref).abs().max())

class FakeSt:
    pass


def make_st():
    st = FakeSt()
    st.Hq, st.Hkv, st.G, st.dh, st.dv, st.scaling = Hq, Hkv, G, dh, dv, SC
    st.Kd = K.clone()[None]; st.Vd = V.clone()[None]
    st.cld = torch.tensor([n_valid - 1], dtype=torch.int32)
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


kn = (torch.randn(1, Hkv, dh) * 2).to(torch.bfloat16); vn = torch.randn(1, Hkv, dv).to(torch.bfloat16)
GA = types.SimpleNamespace()


def _append(st, k, v):
    slot = int(st.cld[0]); st.Kd[0, slot] = k[0]; st.Vd[0, slot] = v[0]; st.cld.add_(1)


def _attend(st, qq):
    out = []
    for h in range(Hq):
        L = int(st.clp[h]); kk = st.Kp[h, :L, 0].float(); vv = st.Vp[h, :L, 0].float()
        out.append(torch.softmax((kk @ qq[0][h].float()) * SC, 0) @ vv)
    return torch.stack(out)[None]


GA._append, GA._attend = _append, _attend
FAST = types.SimpleNamespace(last_rows=lambda spec: None, fused_select_fast=lambda Q, k0, ln, nb, nsel=5, last=None: top.clone())
FASTREF = types.SimpleNamespace()


def pack_exact(st, tp, nsel=5):
    n_ = int(st.cld[0]); lo_ = int(st._gq_lo[0])
    for h in range(Hq):
        g = h // G
        pos = list(range(SINK)) + list(range(lo_, n_))
        for b in tp[h].tolist():
            pos += [p for p in range(b * BLOCK, (b + 1) * BLOCK) if p >= SINK]
        st.Kp[h, :len(pos), 0] = st.Kd[0, torch.tensor(pos), g]; st.Vp[h, :len(pos), 0] = st.Vd[0, torch.tensor(pos), g]
        st.clp[h] = len(pos)


FASTREF.pack_exact = pack_exact
ch = types.SimpleNamespace()


class Cls:
    def step(self, qq, k, v):
        assert self.mode == "pk", self.mode
        slot = int(self.cld[0]); self.Kd[0, slot] = k[0]; self.Vd[0, slot] = v[0]; self.cld.add_(1)
        s = self.clp.long()
        for h in range(Hq):
            self.Kp[h, int(s[h]), 0] = k[0][h // G]; self.Vp[h, int(s[h]), 0] = v[0][h // G]
        self.clp.add_(1)
        return _attend(self, qq)


class Plain(Cls):
    pass


ch.BStateHybrid = Cls
PC.install(ch, "pk", GA, FASTREF, FAST, torch, SINK, BLOCK)
PC.CFG["spec"] = dict(nblocks=nsel)
Gs = FakeG(); Gs.st = {3: make_st()}
st = Gs.st[3]
PC.ensure_state(Gs, torch)
check("state starts at alpha=1, Zu=-inf", bool((st._pc_alpha == 1).all()) and bool(torch.isinf(st._pc_zu).all()))
qq = q[None]
st.mode = PC.PC_EV
out = ch.BStateHybrid.step(st, qq, kn, vn)
check("mode restored after the refresh step (untouched by the step)", st.mode == PC.PC_EV)
Kfull, Vfull = st.Kd, st.Vd
ex2 = PC.exact_pass(q, Kfull[0], Vfull[0], st.cld, st._gq_lo, top, SC, G, SINK, BLOCK)
check("refresh returns the exact output", torch.allclose(out[0], ex2["o"], atol=1e-5) and out.shape == (1, Hq, dv))
check("refresh stored alpha, u, Zu", torch.allclose(st._pc_alpha, ex2["alpha"]) and torch.allclose(st._pc_u, ex2["u"]) and torch.allclose(st._pc_zu, ex2["Zu"]))
check("pack lse check is ~0 (mask == pack)", float(st._pc_diag[3].max()) < 2e-4, float(st._pc_diag[3].max()))
check("diag[0] = 1 - alpha", torch.allclose(st._pc_diag[0], 1 - st._pc_alpha, atol=1e-6))
check("n valid keys after the refresh", int(st.cld[0]) == n_valid)
kn2 = (torch.randn(1, Hkv, dh) * 2).to(torch.bfloat16); vn2 = torch.randn(1, Hkv, dv).to(torch.bfloat16)
q2 = (torch.randn(Hq, dh) * 2).to(torch.bfloat16)[None]
import copy
for var, mode in (("V1", PC.PC_V1), ("V2", PC.PC_V2)):
    s2 = copy.deepcopy(st)
    s2.mode = mode
    out2 = ch.BStateHybrid.step(s2, q2, kn2, vn2)
    check(f"{var}: mode restored after the pin step", s2.mode == mode)
    s3 = copy.deepcopy(st); s3.mode = "pk"
    sp_ = Cls.step(s3, q2, kn2, vn2)
    if var == "V1":
        want = PC.blend_v1(sp_, st._pc_alpha, st._pc_u)
    else:
        zs = PC.pack_lse(q2[0], s3.Kp, s3.clp, SC)
        want, _ = PC.blend_v2(sp_, zs, st._pc_zu, st._pc_u)
    check(f"{var}: pin output = blend of the plain sparse output", torch.allclose(out2, want, atol=1e-6))
    check(f"{var}: differs from plain SP", not torch.allclose(out2, sp_, atol=1e-4))
    check(f"{var}: pack grew by one key and Kd by one key", int(s2.clp[0]) == int(st.clp[0]) + 1 and int(s2.cld[0]) == int(st.cld[0]) + 1)
fast_ = copy.deepcopy(st); fast_.mode = "pk"
o_plain = ch.BStateHybrid.step(fast_, q2, kn2, vn2)
check("other modes pass through to the previous step", o_plain.shape == (1, Hq, dv))
s5 = make_st(); s5.mode = PC.PC_V1
for t in (s5,):
    t.cld[0] = n_valid
    pack_exact(t, top)
Gs.st = {3: s5}; PC.ensure_state(Gs, torch); PC.reset_state(Gs)
sp5 = Cls.step(copy.deepcopy(s5).__class__ and (lambda c: (setattr(c, "mode", "pk"), c)[1])(copy.deepcopy(s5)), q2, kn2, vn2)
o5 = ch.BStateHybrid.step(s5, q2, kn2, vn2)
check("V1 before the first refresh (alpha=1) equals SP bit for bit through the dispatch", torch.equal(o5, sp5))
s5.mode = PC.PC_V2
s5b = make_st(); s5b.cld[0] = n_valid; pack_exact(s5b, top); s5b._pc_alpha = s5._pc_alpha; s5b._pc_u = s5._pc_u; s5b._pc_zu = s5._pc_zu; s5b._pc_w = s5._pc_w; s5b._pc_diag = s5._pc_diag
s5b.mode = PC.PC_V2
o5b = ch.BStateHybrid.step(s5b, q2, kn2, vn2)
check("V2 before the first refresh (Zu=-inf) equals SP bit for bit through the dispatch", torch.equal(o5b, sp5))

dg = [dict(j=0, mean=[[0.1 * (i + 1), 0.02, 3.0, 0.0] for i in range(2)]), dict(j=16, mean=[[0.3, 0.04, 2.0, 0.0] for i in range(2)])]
ls = PC.layer_summary(dg, [3, 7])
check("layer_summary mean over refreshes", abs(ls[0]["one_minus_alpha_mean"] - 0.2) < 1e-9 and ls[1]["n_refresh"] == 2 and ls[1]["layer"] == 7)
check("first_mismatch reused", PC.DQ.first_mismatch([1, 2, 3], [1, 2, 4]) == 2 and PC.DQ.first_mismatch([1, 2], [1, 2]) is None)

class FSess:
    pass
fs = FSess(); fs.eos = {99}; fs.graphs = {}
fg = FakeG(); fg.st = {3: make_st(), 7: make_st()}
PC.ensure_state(fg, torch)
fg.tok = torch.zeros(1, dtype=torch.long); cnt = {"i": 0}
def fstep():
    cnt["i"] += 1; fg.tok[0] = 99 if cnt["i"] >= 20 else int(fg.tok[0]) + 1
fg.step = fstep
fs.G = fg
def plan(spec_, j, last, cur, ntok):
    return ("refresh", "period") if j - last >= 16 or j == 0 else ("pin", "")
used = []
res = PC.pc_loop(fs, dict(R=16), dict(toksA=[1, 2], sw=2), {"pin": "kp", "refresh": "kr"}, 100, plan, lambda G_, gr, k: used.append(k), torch, False, "V2")
check("pc_loop runs to EOS with refresh at j=0 and 16", len(res["tokens"]) == 22 and [r["j"] for r in res["rows"] if r["kind"] == "refresh"] == [0, 16], res["kinds"])
check("pc_loop graph keys follow kinds", used[0] == "kr" and used[1] == "kp" and used[16] == "kr")
check("pc_loop diag read after each refresh, w after pin steps (V2)", len(res["diags"]) == 2 and "w_mean_layers" in res["rows"][1] and len(res["rows"][1]["w_mean_layers"]) == 2)
st_ = PC.DQ.step_stats(res["rows"], [1.0, 1.0])
check("step_stats works on pc_loop rows", st_["n_refresh"] == 2 and st_["n_pin"] == 18)

print("\nFAILS:", FAILS if FAILS else "none")
sys.exit(1 if FAILS else 0)
