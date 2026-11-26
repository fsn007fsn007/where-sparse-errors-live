import os, sys, types
CODE = os.environ.get("PINPOINT_CODE_DIR_LOCAL", os.path.join(os.environ.get("PINPOINT_ROOT", "."), "code"))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE); sys.path.insert(0, HERE)
import torch
from pinpoint.loops import swap_loops as SL
from pinpoint.loops import flip_loops as FL
from pinpoint.loops import swap_trial_loops as RL
from tests import test_run_guards as TD

FAILS = []


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + ((" " + str(extra)) if (extra and not cond) else ""))
    if not cond:
        FAILS.append(name)


V, DH, HKV, GRP, CAP, LCAP, SINK, LO, N0 = 50, 8, 2, 2, 160, 140, 4, 16, 20
HQ = HKV * GRP
EOS = 49


class Layer:
    def __init__(self, lid, seed):
        g = torch.Generator().manual_seed(seed)
        self.lid, self.Hq, self.Hkv, self.G, self.dev = lid, HQ, HKV, GRP, "cpu"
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
        self.out[0] = torch.cos(torch.arange(V) * (0.3 + 0.001 * att + 0.01 * rs)) * 3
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
        self.graphs_obj = {k: Graph(self, k) for k in ("pin", "refresh", "fa3dense")}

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


T = [3] + [int(i) for i in (torch.arange(1, 90) % 37 + 1)]
T = T[:70]
T[-1] = EOS


def run_stream(G, upto, dense=False):
    last, j, cur = 0, 0, T[0]
    for idx in range(1, upto + 1):
        sk, _ = plan_step(spec, j, last, cur, idx, set())
        if sk == "refresh":
            last = j
        ensure_graph(G, None, "fa3dense" if dense else sk)
        G.tok[0] = cur
        G.step()
        cur = T[idx]
        j += 1


GR = FakeG()
R_state, R_logits, cur = {}, {}, T[0]
for idx in range(1, 60):
    R_state[idx] = dict(rec={l: r.clone() for l, r in GR.lin.rec.items()}, conv={l: c.clone() for l, c in GR.lin.conv.items()})
    ensure_graph(GR, None, "fa3dense")
    GR.tok[0] = cur
    GR.step()
    R_logits[idx] = GR.logits_out[0].clone()
    cur = T[idx]
R_kv = {lid: (st.Kd[0, N0:N0 + 60].clone(), st.Vd[0, N0:N0 + 60].clone()) for lid, st in GR.st.items()}
w = SL.hash_w(DH, torch, "cpu")

def corr_and_base(G):
    t = [G.tok.clone(), G.pos.clone()] + [x.clone() for x in G.lin.rec.values()] + [x.clone() for x in G.lin.conv.values()]
    for st in G.st.values():
        t += [st.clp.clone(), st.cld.clone(), st._pc_alpha.clone(), st._pc_u.clone(), st._pc_zu.clone()]
    return t


G1 = FakeG()
run_stream(G1, 12)
sv = RL.CorrSaver(G1, PIR, DGfake)
sv.save()
before = valid_state(G1)
cb0 = corr_and_base(G1)
ensure_graph(G1, None, "refresh")
G1.tok[0] = T[12]
G1.step()
check("1 the refresh step changed the correction state", not torch.equal(before[-3 - 2 * HQ], valid_state(G1)[-3 - 2 * HQ]) or not same(before, valid_state(G1)))
alpha_changed = any(not torch.equal(st._pc_alpha, torch.ones(HQ)) for st in G1.st.values())
check("1 alpha was overwritten by the refresh", alpha_changed)
sv.restore()
def corr_and_base(G):
    t = [G.tok.clone(), G.pos.clone()] + [x.clone() for x in G.lin.rec.values()] + [x.clone() for x in G.lin.conv.values()]
    for st in G.st.values():
        t += [st.clp.clone(), st.cld.clone(), st._pc_alpha.clone(), st._pc_u.clone(), st._pc_zu.clone()]
    return t


check("1 CorrSaver.restore: tok/pos/GDN/cld/clp and alpha/u/Zu bit-identical (pack rows are rebuilt by every refresh, as in the real harness)", same(cb0, corr_and_base(G1)))
base = RL.DB.TSaver(G1, PIR, DGfake)
base.save(); ensure_graph(G1, None, "refresh"); G1.tok[0] = T[12]; G1.step(); base.restore()
check("1 (control) the base TSaver does NOT restore alpha (why CorrSaver exists)", not same(cb0, corr_and_base(G1)))

def trial_rows(fn, kind_idx):
    G = FakeG()
    run_stream(G, kind_idx - 1)
    sv_ = RL.CorrSaver(G, PIR, DGfake)
    swp = SL.Swapper(G, N0, R_kv, R_state, torch, w=w)
    arms = SL.make_arms(list(G.st), list(G.lin.rec), ["A", "B", "C", "D", "SELF"])
    S_ = types.SimpleNamespace(G=G, graphs={}, eos={EOS})
    last_ref = [0]
    j = kind_idx - 1
    last, jj, cur_ = 0, 0, T[0]
    kind = "pin"
    for idx in range(1, kind_idx + 1):
        kind, _ = plan_step(spec, jj, last, cur_, idx, set())
        if kind == "refresh" and idx < kind_idx:
            last = jj
        cur_ = T[idx]; jj += 1
    cur = T[kind_idx - 1]
    sv_.save()
    s0 = valid_state(G)
    ensure_graph(G, None, KEYS[kind]); G.tok[0] = cur; G.step(); ls0 = G.logits_out[0].clone(); sv_.restore()
    info = dict(idx=kind_idx, j=kind_idx - 1, kind=kind, tgt=T[kind_idx], cur=cur, ls0=ls0, keys=KEYS, n_before=int(G.st[3].cld[0]))
    rows = fn(info, arms, swp, G, PIR, S_, sv_, torch, R_logits[kind_idx], ls0, T)
    return rows, same(s0, valid_state(G)), kind


for kidx in (18, 21):
    ra, st_ok_a, kind_a = trial_rows(SL.run_trials, kidx)
    rb, st_ok_b, kind_b = trial_rows(RL.run_trials2, kidx)
    check(f"2 idx {kidx} ({kind_b}) state identical after trials (CorrSaver)", st_ok_b)
    same_fields = all(x["arm"] == y["arm"] and x["top1"] == y["top1"] and x["restored"] == y["restored"] and abs(x["kl_R"] - y["kl_R"]) < 1e-12
                      and (x["frac_removed"] == y["frac_removed"] or abs(x["frac_removed"] - y["frac_removed"]) < 1e-12) for x, y in zip(ra, rb))
    check(f"2 idx {kidx} run_trials2 equals run_trials on the shared fields", same_fields and len(ra) == len(rb) == 7)
    check(f"2 idx {kidx} lp_tgt and ptop present in every row", all("lp_tgt" in r and "ptop" in r for r in rb))
    by = {r["arm"]: r for r in rb}
    check(f"2 idx {kidx} controls: R0 restored, S0 frac 0, SELF == S0", by["R0"]["frac_removed"] == 1.0 and by["R0"]["kl_R"] == 0.0 and by["S0"]["frac_removed"] == 0.0 and by["SELF"]["same_as_S0"])

def run_loop(trial):
    G = FakeG()
    run_stream(G, 12)
    S_ = types.SimpleNamespace(G=G, graphs={}, eos={EOS})
    ctx = dict(toksA=T[:13], sw=T[12])
    sv_ = RL.CorrSaver(G, PIR, DGfake)
    swp = SL.Swapper(G, N0, R_kv, R_state, torch, w=w)
    arms_ = SL.make_arms(list(G.st), list(G.lin.rec), ["A", "B", "C", "D", "SELF"])

    def tf(info):
        return RL.run_trials2(info, arms_, swp, G, PIR, S_, sv_, torch, R_logits[info["idx"]], info["ls0"], T)
    lp = SL.swap_loop(S_, spec, ctx, KEYS, PIR, None, sv_, plan_step, set(), 64, T, torch, flips=({20, 24, 33} if trial else None), trial_fn=(tf if trial else None))
    return G, lp


G0, lp0 = run_loop(False)
G1_, lp1 = run_loop(True)
check("3 tokens equal with and without trials", lp0["tokens"] == lp1["tokens"] and len(lp0["tokens"]) > 40)
check("3 final state identical with and without trials", same(valid_state(G0), valid_state(G1_)))
check("3 replay_identical at every trial step", all(r.get("replay_identical") for r in lp1["rows"] if r["idx"] in (20, 24, 33)) and lp1["n_replay_bad"] == 0)
check("3 trial rows 3 flips x 7", len(lp1["trial_rows"]) == 21)

def run_cont(f1, swap):
    G = FakeG()
    run_stream(G, 12)
    S_ = types.SimpleNamespace(G=G, graphs={}, eos={EOS})
    ctx = dict(toksA=T[:13], sw=T[12])
    calls = []
    swp = SL.Swapper(G, N0, R_kv, R_state, torch, w=w)
    gdn = sorted(G.lin.rec)

    def fn(idx):
        calls.append((idx, int(G.n[0])))
        swp.apply_gdn(gdn, idx)
    res = RL.cont_loop(S_, spec, ctx, KEYS, PIR, plan_step, set(), 64, T, torch, f1, swap_fn=(fn if swap else None))
    return G, res, calls


def free_decode(f1):
    G = FakeG()
    run_stream(G, 12)
    tokens = list(T[:13]); cur, j, last = T[12], 0, 0
    while len(tokens) < 64 and tokens[-1] != EOS:
        idx = len(tokens)
        sk, _ = plan_step(spec, j, last, cur, idx, set())
        if sk == "refresh":
            last = j
        ensure_graph(G, None, KEYS[sk]); G.tok[0] = cur; G.step()
        nxt = T[idx] if idx < f1 else int(G.tok[0])
        tokens.append(nxt); cur = nxt; j += 1
    return tokens


for f1 in (20, 31):
    Gc, rc, calls = run_cont(f1, False)
    check(f"4 f1 {f1}: cont_loop (no swap) tokens == independent free decode", rc["tokens"] == free_decode(f1))
    check(f"4 f1 {f1}: forced phase tokens equal T[:f1]", rc["tokens"][:f1] == T[:f1] and len(rc["agree_before_f1"]) == f1 - 13)
    check(f"4 f1 {f1}: no swap call without swap_fn", calls == [])
    Gs, rs, calls_s = run_cont(f1, True)
    check(f"4 f1 {f1}: swap_fn called exactly once, at idx f1, before the step (cache length N0 + f1 - 1)", len(calls_s) == 1 and calls_s[0][0] == f1 and calls_s[0][1] == N0 + f1 - 1, calls_s)
    check(f"4 f1 {f1}: the GDN swap changes the final state", not same(corr_and_base(Gs), corr_and_base(Gc)))
    check(f"4 f1 {f1}: tokens before f1 identical with and without swap", rs["tokens"][:f1] == rc["tokens"][:f1])
    check(f"4 f1 {f1}: n_free = len(tokens) - f1", rc["n_free"] == len(rc["tokens"]) - f1)

check("5 first_div", RL.first_div([1, 2, 3], [1, 2, 4]) == 2 and RL.first_div([1, 2], [1, 2]) is None and RL.first_div([1, 2], [1, 2, 3]) == 2)

print("FAILS:", FAILS)
sys.exit(1 if FAILS else 0)
