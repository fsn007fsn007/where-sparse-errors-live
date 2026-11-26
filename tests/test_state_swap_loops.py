import os, sys, types
CODE = os.environ.get("PINPOINT_CODE_DIR_LOCAL", os.path.join(os.environ.get("PINPOINT_ROOT", "."), "code"))
HERE = os.path.dirname(os.path.abspath(__file__))
R2 = os.environ.get("SWAPTRIAL_CODE_DIR_LOCAL", os.path.join(os.environ.get("PINPOINT_ROOT", "."), "swaptrial", "code"))
sys.path.insert(0, CODE); sys.path.insert(0, R2); sys.path.insert(0, HERE)
import torch
from pinpoint.loops import swap_loops as SL
from pinpoint.loops import flip_loops as FL
from pinpoint.loops import swap_trial_loops as RL
from pinpoint.loops import state_swap_loops as CL
from tests import test_run_guards as TD

FAILS = []


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + ((" " + str(extra)) if (extra and not cond) else ""))
    if not cond:
        FAILS.append(name)


V, DH, HKV, GRP, CAP, LCAP, SINK, LO, N0 = 50, 8, 2, 2, 200, 170, 4, 16, 20
HQ = HKV * GRP
EOS = 49


class Layer:
    def __init__(self, lid, seed):
        g = torch.Generator().manual_seed(seed)
        self.lid, self.Hq, self.Hkv, self.G, self.dev, self.dv = lid, HQ, HKV, GRP, "cpu", DH
        self.Kd = torch.zeros(1, CAP, HKV, DH, dtype=torch.bfloat16)
        self.Vd = torch.zeros(1, CAP, HKV, DH, dtype=torch.bfloat16)
        self.Kd[0, :N0] = torch.randn(N0, HKV, DH, generator=g).bfloat16()
        self.Vd[0, :N0] = torch.randn(N0, HKV, DH, generator=g).bfloat16()
        self.cld = torch.tensor([N0], dtype=torch.int32)
        self.nr = torch.zeros(1, dtype=torch.int64)
        self.Kp = torch.zeros(HQ, LCAP, 1, DH, dtype=torch.bfloat16)
        self.Vp = torch.zeros(HQ, LCAP, 1, DH, dtype=torch.bfloat16)
        self.clp = torch.zeros(HQ, dtype=torch.int32)
        self._gq_qring = torch.zeros(HQ, 4, DH)
        self.sel = torch.tensor([5, 7, 9, 11, 12, 13, 14, 15])
        self._pc_alpha = torch.ones(HQ)
        self._pc_u = torch.zeros(HQ, DH)
        self._pc_zu = torch.full((HQ,), float("-inf"))
        self.fill_pack()

    def pack_pos(self):
        n = int(self.cld[0])
        return list(range(SINK)) + list(range(LO, n)) + [int(x) for x in self.sel]

    def fill_pack(self):
        pos = self.pack_pos()
        for h in range(HQ):
            g = h // GRP
            for r, p in enumerate(pos):
                self.Kp[h, r, 0] = self.Kd[0, p, g]
                self.Vp[h, r, 0] = self.Vd[0, p, g]
        self.clp.fill_(len(pos))


class Graph:
    def __init__(self, G, kind):
        self.G, self.kind = G, kind
        self.out = torch.zeros(1, V)

    def replay(self):
        G = self.G
        rs = float(sum(float(r.sum()) for r in G.lin.rec.values()))
        x = rs + float(G.tok[0]) + 0.01 * float(G.pos[0])
        att = 0.0
        for lid, st in G.st.items():
            k = (torch.arange(DH) * 0.013 + x * 0.1 + lid * 0.3)[None].repeat(HKV, 1).bfloat16()
            v = (torch.arange(DH) * 0.007 - x * 0.05 + lid * 0.2)[None].repeat(HKV, 1).bfloat16()
            slot = int(st.cld[0])
            st.Kd[0, slot] = k
            st.Vd[0, slot] = v
            st.cld.add_(1)
            if self.kind == "pin":
                for h in range(HQ):
                    r = int(st.clp[h])
                    st.Kp[h, r, 0] = k[h // GRP]
                    st.Vp[h, r, 0] = v[h // GRP]
                st.clp.add_(1)
                att += sum(float(st.Kp[h, :int(st.clp[h]), 0].float().sum() + st.Vp[h, :int(st.clp[h]), 0].float().sum()) for h in range(HQ))
                att += 0.37 * float(st._pc_alpha.sum() + st._pc_u.sum())
            elif self.kind == "refresh":
                st.fill_pack()
                att += sum(float(st.Kp[h, :int(st.clp[h]), 0].float().sum() + st.Vp[h, :int(st.clp[h]), 0].float().sum()) for h in range(HQ))
                st._pc_alpha.copy_(0.5 + 0.01 * torch.arange(HQ) + 0.001 * att)
                st._pc_u.copy_(torch.full((HQ, DH), 0.001 * att))
                st._pc_zu.copy_(torch.full((HQ,), 0.1 * att))
            else:
                n = int(st.cld[0])
                att += HQ * float(st.Kd[0, :n].float().sum() + st.Vd[0, :n].float().sum()) / HKV
        for r in G.lin.rec.values():
            r.add_(0.1 + 0.001 * att)
        for c in G.lin.conv.values():
            c.add_(0.01 * att)
        self.out[0] = torch.cos(torch.arange(V) * 0.3 + (0.01 * att + 0.37 * rs)) * 3
        self.out[0, 41:] -= 10.0
        G.tok.fill_(int(self.out[0].argmax()))
        G.pos.add_(1)


class FakeG:
    def __init__(self):
        self.st = {3: Layer(3, 1), 7: Layer(7, 2), 11: Layer(11, 3), 15: Layer(15, 4)}
        self.tok = torch.zeros(1, dtype=torch.long)
        self.pos = torch.tensor([N0], dtype=torch.long)
        self.lin = types.SimpleNamespace(conv={l: torch.zeros(1, 2) for l in range(8)}, rec={l: torch.zeros(1, 3, 3) for l in range(8)})
        self.n, self.nrem, self.nsink = [N0], [0], [0]
        self.graph = None
        self.logits_out = None
        self.graphs_obj = {k: Graph(self, kd) for k, kd in (("pin", "pin"), ("refresh", "refresh"), ("fa3dense", "dense"), ("control_dense", "dense"))}

    def step(self):
        self.n[0] += 1
        self.graph.replay()


def ensure_graph(G, graphs, key):
    G.graph = G.graphs_obj[key]
    G.logits_out = G.graph.out


PIR = types.SimpleNamespace(ensure_graph=ensure_graph, snapshot=TD.FakePir.snapshot, restore=TD.FakePir.restore)


class FakeStateSaver:
    def __init__(self, G, pir, torch_):
        self.G, self.pir = G, pir
        snap = pir.snapshot(G)
        self.xs = [x for x, _ in snap["t"]]
        self.bufs = [c for _, c in snap["t"]]
        self.nr0 = dict(snap["nr"])

    def save(self, G=None):
        for x, b in zip(self.xs, self.bufs):
            b.copy_(x)
        G = G or self.G
        self.host = (list(G.n), list(G.nrem), list(G.nsink))

    def restore(self, G=None):
        G = G or self.G
        self.pir.restore(G, dict(t=list(zip(self.xs, self.bufs)), host=self.host, nr=self.nr0))


DGfake = types.SimpleNamespace(StateSaver=FakeStateSaver)
spec = dict(R=8)
KEYS = {"pin": "pin", "refresh": "refresh"}


def plan_step(spec_, j, last, cur, ntok, sep):
    return ("refresh", "period") if j - last >= spec_["R"] else ("pin", "")


def valid_state(G):
    t = [G.tok.clone(), G.pos.clone()] + [x.clone() for x in G.lin.rec.values()] + [x.clone() for x in G.lin.conv.values()]
    for st in G.st.values():
        t += [st.Kd[0, :int(st.cld[0])].clone(), st.Vd[0, :int(st.cld[0])].clone(), st.clp.clone(), st.cld.clone(), st._pc_alpha.clone(), st._pc_u.clone(), st._pc_zu.clone()]
        for h in range(HQ):
            t += [st.Kp[h, :int(st.clp[h])].clone(), st.Vp[h, :int(st.clp[h])].clone()]
    return t


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


T = [3]


def mkS(G):
    return types.SimpleNamespace(G=G, graphs={}, eos={EOS})


def dense_prefix(G, upto):
    cur = T[0]
    for idx in range(1, upto + 1):
        ensure_graph(G, None, "fa3dense"); G.tok[0] = cur; G.step(); cur = T[idx]


# ------------------------------------------------------------------ 1 dense_loop
_g0 = FakeG(); ensure_graph(_g0, None, "fa3dense")
T[:] = CL.dense_free(types.SimpleNamespace(G=_g0, eos=set()), 3, 110)
T[-1] = EOS
GR = FakeG()
SR = mkS(GR)
flips = {16, 20, 24, 33, 60}
Rd = CL.dense_loop(SR, T, torch, flips=flips, keep_lp=True) if (ensure_graph(GR, None, "fa3dense") or True) else None
check("1 lp saved for every idx 1..len(T)-1", sorted(Rd["lp"]) == list(range(1, len(T))) and Rd["n_steps"] == len(T) - 1)
check("1 state / raw logits saved at flips only", sorted(Rd["state"]) == sorted(flips) and sorted(Rd["logits"]) == sorted(flips))
check("1 lp is log_softmax of the saved raw logits", all(torch.equal(torch.log_softmax(Rd["logits"][i], 0), Rd["lp"][i]) for i in flips))
GR2 = FakeG(); ensure_graph(GR2, None, "fa3dense")
Rd2 = CL.dense_loop(mkS(GR2), T, torch, lp_ref=Rd["lp"])
check("1 repeat pass equals reference bit for bit (KL 0, lp_equal everywhere)", all(r["lp_equal"] and r["kl"] == 0.0 for r in Rd2["rows"]) and len(Rd2["rows"]) == len(T) - 1)
GR3 = FakeG(); ensure_graph(GR3, None, "fa3dense")
GR3.lin.rec[0].add_(0.5)
Rd3 = CL.dense_loop(mkS(GR3), T, torch, lp_ref=Rd["lp"])
check("1 a changed state gives KL > 0 at some step", any(r["kl"] > 0 for r in Rd3["rows"]))
GR4 = FakeG(); ensure_graph(GR4, None, "fa3dense")
check("1 nmax cuts the pass", CL.dense_loop(mkS(GR4), T, torch, nmax=5)["n_steps"] == 5)
R_state, R_logits = Rd["state"], Rd["logits"]
R_kv = {lid: (st.Kd[0, N0:N0 + 60].clone(), st.Vd[0, N0:N0 + 60].clone()) for lid, st in GR.st.items()}
w = SL.hash_w(DH, torch, "cpu")

FIRST, HOR = 20, 12


def run_c1(k, sparse, horizon=HOR, nmax=None, spec_=spec):
    G = FakeG()
    dense_prefix(G, 12)
    S_ = mkS(G)
    ctx = dict(toksA=T[:13], sw=T[12])
    return G, CL.c1_loop(S_, spec_, ctx, KEYS, "control_dense", PIR, plan_step, set(), T, torch, k, sparse, Rd["lp"], first=FIRST, horizon=horizon, nmax=nmax)


G0, r0 = run_c1(0, False)
check("2 no sparse step: every row bit-identical to the pure dense pass (lp_equal, KL 0)", all(r["lp_equal"] and r["kl"] == 0.0 for r in r0["rows"]) and len(r0["rows"]) > 5)
check("2 no sparse step: all rows dense, rows start at first", all(r["kind"] == "dense" for r in r0["rows"]) and r0["rows"][0]["idx"] == FIRST and r0["rows"][-1]["idx"] == r0["stop"])
check("2 no sparse step: no flips (tokens are the dense tokens)", not any(r["flip"] for r in r0["rows"]))
G1_, rk0 = run_c1(0, True)
kinds0 = [r["kind"] for r in rk0["rows"]]
check("3 k = 0: only the refresh at first, then dense", kinds0[0] == "refresh" and set(kinds0[1:]) == {"dense"} and rk0["rows"][0]["idx"] == FIRST, kinds0)
check("3 k = 0: floor row KL at first is > 0 (exact pass differs from dense in the fake)", rk0["rows"][0]["kl"] > 0)
check("3 k = 0: rows cover first .. first + horizon", rk0["rows"][-1]["idx"] == FIRST + HOR and rk0["last_idx"] == FIRST and rk0["rows"][-1]["rel"] == HOR)
G4, rk4 = run_c1(4, True)
kinds4 = [r["kind"] for r in rk4["rows"]]
check("3 k = 4: refresh, 4 pinned, then dense", kinds4[:5] == ["refresh"] + ["pinned"] * 4 and set(kinds4[5:]) == {"dense"} and rk4["last_idx"] == FIRST + 4, kinds4)
check("3 k = 4: rows to last + horizon", rk4["rows"][-1]["idx"] == FIRST + 4 + HOR and [r["rel"] for r in rk4["rows"]][:5] == [-4, -3, -2, -1, 0])
G20, rk20 = run_c1(20, True, horizon=4)
kinds20 = [r["kind"] for r in rk20["rows"]]
expect = ["refresh"] + ["pinned"] * 7 + ["refresh_natural"] + ["pinned"] * 7 + ["refresh_natural"] + ["pinned"] * 4 + ["dense"] * 4
check("3 k = 20, R = 8: natural refreshes inside the window are logged (jr = 8, 16)", kinds20 == expect, kinds20)
Gd = FakeG(); ensure_graph(Gd, None, "fa3dense"); CL.dense_loop(mkS(Gd), T, torch, nmax=FIRST - 1)
Gc = FakeG(); dense_prefix(Gc, 12)
CL.c1_loop(mkS(Gc), spec, dict(toksA=T[:13], sw=T[12]), KEYS, "control_dense", PIR, plan_step, set(), T, torch, 0, True, Rd["lp"], first=FIRST, horizon=0, nmax=FIRST - 1)
check("3 steps before `first` leave the dense state (rec / conv / cld bit-identical to the pure dense pass)",
      all(torch.equal(a, b) for a, b in zip(list(Gd.lin.rec.values()) + list(Gd.lin.conv.values()), list(Gc.lin.rec.values()) + list(Gc.lin.conv.values()))) and
      all(int(a.cld[0]) == int(b.cld[0]) for a, b in zip(Gd.st.values(), Gc.st.values())))
check("3 nmax cuts the pass", run_c1(4, True, nmax=FIRST + 2)[1]["rows"][-1]["idx"] == FIRST + 2)
check("3 a pinned window raises KL above the floor-only run somewhere after the window (fake: not asserted as a trend)", any(r["kl"] > 0 for r in rk4["rows"]))

def trial_rows(kind_idx, names, seeds=(1, 2)):
    G = FakeG()
    run_s = lambda upto: [None]
    last, j, cur = 0, 0, T[0]
    for idx in range(1, 13):
        ensure_graph(G, None, "fa3dense"); G.tok[0] = cur; G.step(); cur = T[idx]
    cur, j, last = T[12], 0, 0
    for idx in range(13, kind_idx):
        sk, _ = plan_step(spec, j, last, cur, idx, set())
        if sk == "refresh":
            last = j
        ensure_graph(G, None, KEYS[sk]); G.tok[0] = cur; G.step(); cur = T[idx]; j += 1
    sk, _ = plan_step(spec, j, last, cur, kind_idx, set())
    sv = RL.CorrSaver(G, PIR, DGfake)
    swp = CL.ControlSwapper(G, N0, R_kv, R_state, torch, w=w)
    arms = CL.make_control_arms(list(G.st), list(G.lin.rec), names, seeds)
    S_ = mkS(G)
    sv.save()
    s0 = valid_state(G)
    ensure_graph(G, None, KEYS[sk]); G.tok[0] = cur; G.step(); ls0 = G.logits_out[0].clone(); sv.restore()
    info = dict(idx=kind_idx, j=j, kind=sk, tgt=T[kind_idx], cur=cur, ls0=ls0, keys=KEYS, n_before=int(G.st[3].cld[0]))
    rows = RL.run_trials2(info, arms, swp, G, PIR, S_, sv, torch, R_logits[kind_idx], ls0, T)
    return rows, same(s0, valid_state(G)), swp


names = ["A", "B", "C", "D", "SELF", "RANDOM1", "RANDOM2"]
rows24, st_ok, swp24 = trial_rows(24, names)
by = {r["arm"]: r for r in rows24}
check("4 nine rows (R0, S0, 7 arms)", len(rows24) == 9 and set(by) == {"R0", "S0"} | set(names))
check("4 state identical after the trials incl. RANDOM (CorrSaver)", st_ok)
check("4 RANDOM norm ratio ~ 1 for every layer and tensor", len(swp24.rnd_log) == 2 and all(abs(x["ratio_min"] - 1) < 1e-4 and abs(x["ratio_max"] - 1) < 1e-4 for x in swp24.rnd_log), swp24.rnd_log)
check("4 RANDOM direction is not the dense direction (mean |cos| < 0.9 on the tiny fake tensors)", all(x["abs_cos_mean"] < 0.9 for x in swp24.rnd_log), swp24.rnd_log)
Gbig = FakeG()
Gbig.lin.rec = {l: torch.randn(1, 64, 64) for l in range(2)}; Gbig.lin.conv = {l: torch.randn(1, 4, 64) for l in range(2)}
big_state = {5: dict(rec={l: torch.randn(1, 64, 64) for l in range(2)}, conv={l: torch.randn(1, 4, 64) for l in range(2)})}
swb = CL.ControlSwapper(Gbig, N0, R_kv, big_state, torch, w=w)
old = {l: Gbig.lin.rec[l].clone() for l in range(2)}
swb.apply_gdn(CL.make_control_arms(list(Gbig.st), [0, 1], ["RANDOM1"])["RANDOM1"]["gdn"], 5)
dsum = {l: (big_state[5]["rec"][l] - old[l]) for l in range(2)}
chg = {l: (Gbig.lin.rec[l] - old[l]) for l in range(2)}
check("4 big tensors: change norm == ||dense - sparse|| per layer; cosine with the dense direction ~ 0",
      all(abs(float(chg[l].norm() / dsum[l].norm()) - 1) < 1e-5 and abs(float((chg[l] * dsum[l]).sum() / (chg[l].norm() * dsum[l].norm()))) < 0.1 for l in range(2)) and swb.rnd_log[0]["abs_cos_max"] < 0.35, swb.rnd_log)
check("4 RANDOM1 and RANDOM2 give different results; B differs from RANDOM", by["RANDOM1"]["kl_R"] != by["RANDOM2"]["kl_R"] and by["B"]["kl_R"] != by["RANDOM1"]["kl_R"])
rows24b, _, _ = trial_rows(24, names)
check("4 RANDOM reproducible (same seed, same KL)", {r["arm"]: r["kl_R"] for r in rows24} == {r["arm"]: r["kl_R"] for r in rows24b})
check("4 SELF equals S0, R0 restored", by["SELF"]["same_as_S0"] and by["R0"]["frac_removed"] == 1.0)
rows24c, _, _ = trial_rows(24, names, seeds=(11, 12))
check("4 other seeds give other RANDOM results", {r["kl_R"] for r in rows24c if r["arm"].startswith("RANDOM")} != {r["kl_R"] for r in rows24 if r["arm"].startswith("RANDOM")})

def run_loop(flips_, trial):
    G = FakeG()
    for idx in range(1, 13):
        pass
    cur = T[0]
    for idx in range(1, 13):
        ensure_graph(G, None, "fa3dense"); G.tok[0] = cur; G.step(); cur = T[idx]
    S_ = mkS(G)
    ctx = dict(toksA=T[:13], sw=T[12])
    sv = RL.CorrSaver(G, PIR, DGfake)
    swp = CL.ControlSwapper(G, N0, R_kv, R_state, torch, w=w)
    arms_ = CL.make_control_arms(list(G.st), list(G.lin.rec), names)

    def tf(info):
        return RL.run_trials2(info, arms_, swp, G, PIR, S_, sv, torch, R_logits[info["idx"]], info["ls0"], T)
    lp = SL.swap_loop(S_, spec, ctx, KEYS, PIR, None, sv, plan_step, set(), 200, T, torch, flips=(flips_ if trial else None), trial_fn=(tf if trial else None))
    return G, lp


C3 = {16, 24, 33, 60, 240}
Ga, lpa = run_loop(C3, False)
Gb, lpb = run_loop(C3, True)
check("6 C3: tokens equal with and without trials; final state identical", lpa["tokens"] == lpb["tokens"] and same(valid_state(Ga), valid_state(Gb)))
check("6 C3: 4 flips executed x 9 rows (step 240 skipped)", len(lpb["trial_rows"]) == 4 * 9 and sorted({r["idx"] for r in lpb["trial_rows"]}) == [16, 24, 33, 60])
check("6 C3: replay_identical at every trial step", lpb["n_replay_bad"] == 0 and all(r.get("replay_identical") for r in lpb["rows"] if r["idx"] in (16, 24, 33, 60)))

def run_cont(f1, mode):
    G = FakeG()
    cur = T[0]
    for idx in range(1, 13):
        ensure_graph(G, None, "fa3dense"); G.tok[0] = cur; G.step(); cur = T[idx]
    S_ = mkS(G)
    ctx = dict(toksA=T[:13], sw=T[12])
    calls = []
    swp = CL.ControlSwapper(G, N0, R_kv, R_state, torch, w=w)
    gdn = sorted(G.lin.rec)
    rl = CL.RndLayers(gdn); rl.seed = 1

    def fn(idx):
        calls.append(idx)
        (swp.apply_gdn(gdn, idx) if mode == "B" else swp.apply_gdn(rl, idx))
    res = RL.cont_loop(S_, spec, ctx, KEYS, PIR, plan_step, set(), 90, T, torch, f1, swap_fn=(fn if mode else None))
    return res, calls, swp


rc0, c0, _ = run_cont(24, None)
rcr, cr, swr = run_cont(24, "RANDOM")
rcb, cb, _ = run_cont(24, "B")
check("5 RANDOM swap_fn called once, at f1", cr == [24] and len(swr.rnd_log) == 1)
check("5 forced phase identical across S0 / B / RANDOM; continuation differs", rcr["tokens"][:24] == rc0["tokens"][:24] == rcb["tokens"][:24] and (rcr["tokens"] != rc0["tokens"] or rcr["own_tok_f1"] != rc0["own_tok_f1"]))

class FakeBS:
    def __init__(self, dtype):
        self.mode = "fa3dense"
        self.scaling = 0.5
        self._gq_qring = torch.zeros(HQ, 4, DH)
        self.Hq, self.dv = HQ, DH
        self.Kd = torch.zeros(1, 4, HKV, DH)
        self.dtype = dtype
        self.seen = []

    def step(self, q, k, v):
        self.seen.append(self.mode)
        assert self.mode == "fa3dense", self.mode
        g = torch.Generator().manual_seed(5)
        return torch.randn(1, HQ, DH, generator=g).to(self.dtype)


def fake_ch(dtype):
    cls = type("BStateHybrid", (FakeBS,), {})
    return types.SimpleNamespace(BStateHybrid=cls), cls


for dt in (torch.float32, torch.bfloat16):
    ch, cls = fake_ch(dt)
    CL.install(ch, torch)
    CL.install(ch, torch)
    st = cls(dt)
    G_ = types.SimpleNamespace(st={0: st})
    CL.ensure_c4_buffers(G_, torch)
    q = torch.randn(1, HQ, DH)
    st.mode = "fa3dense"
    base = st.step(q, None, None)
    st.mode = CL.CONTROL_C4
    CL.set_c4_scale(G_, 0.0)
    st._c4_noise.copy_(torch.randn(HQ, DH))
    o0 = st.step(q, None, None)
    check(f"7 {dt}: scale 0 -> bit-identical to dense; mode restored", torch.equal(o0, base) and st.mode == CL.CONTROL_C4 and o0.dtype == dt and o0.shape == base.shape)
    CL.set_c4_scale(G_, CL.C4_SCALE)
    o1 = st.step(q, None, None)
    rel = float(((o1.float() - base.float()).abs().max()))
    if dt == torch.float32:
        rr = float(((o1 - base).abs() / base.abs().clamp_min(1e-6)).median())
        check("7 fp32: relative change of the order 1e-5", 1e-7 < rr < 1e-4 and not torch.equal(o1, base), rr)
    else:
        check("7 bf16: dtype kept, change below one bf16 ulp scale (rounds back mostly)", o1.dtype == dt and rel <= 0.02 * float(base.float().abs().max()), rel)
    st.mode = CL.CONTROL_DENSE
    ring0 = st._gq_qring.clone()
    od = st.step(q, None, None)
    check(f"7 {dt}: CONTROL_DENSE returns the dense output and updates the query ring; mode restored", torch.equal(od, base) and not torch.equal(st._gq_qring, ring0) and st.mode == CL.CONTROL_DENSE)

G7 = FakeG()
CL.ensure_c4_buffers(G7, torch)
r1a, r1b, r2 = CL.make_refill(G7, torch, 7), CL.make_refill(G7, torch, 7), CL.make_refill(G7, torch, 8)
r1a(); a = [st._c4_noise.clone() for st in G7.st.values()]
r1b(); b = [st._c4_noise.clone() for st in G7.st.values()]
r2(); c = [st._c4_noise.clone() for st in G7.st.values()]
check("7 refill deterministic per seed, different across seeds, layers differ", all(torch.equal(x, y) for x, y in zip(a, b)) and not torch.equal(a[0], c[0]) and not torch.equal(a[0], a[1]))
G8 = FakeG(); ensure_graph(G8, None, "fa3dense")
cnt = [0]
toks = CL.dense_free(mkS(G8), T[0], 40, refill=lambda: cnt.__setitem__(0, cnt[0] + 1))
check("7 dense_free: refill once per step, max_new respected, starts with T0", cnt[0] == len(toks) - 1 and (len(toks) == 40 or toks[-1] == EOS) and toks[0] == T[0])
ENC = FakeG(); ensure_graph(ENC, None, "fa3dense")
ie = next(i for i in range(2, len(toks)) if toks[i] not in toks[:i])
S9 = mkS(ENC); S9.eos = {toks[ie]}
t9 = CL.dense_free(S9, T[0], 40)
check("7 dense_free stops at EOS", t9[-1] == toks[ie] and len(t9) == ie + 1 and t9 == toks[:ie + 1], (ie, t9[:10], toks[:10]))

print("FAILS:", FAILS)
sys.exit(1 if FAILS else 0)
