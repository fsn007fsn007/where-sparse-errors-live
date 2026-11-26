import copy, os, sys, types
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch
from pinpoint.loops import swap_loops as SL
from pinpoint.loops import flip_loops as FL
from pinpoint.decode import bulk_arms as DB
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
        self.ar = torch.zeros(1, dtype=torch.long)
        self.sel = torch.tensor([5, 7, 9, 11, 12, 13, 14, 15])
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
            elif self.kind == "refresh":
                st.fill_pack()
                att += sum(float(st.Kp[h, :int(st.clp[h]), 0].float().sum() + st.Vp[h, :int(st.clp[h]), 0].float().sum()) for h in range(HQ))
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
    G.graph = G.graphs_obj["dense" if key == "fa3dense" else key] if False else G.graphs_obj[key]
    G.logits_out = G.graph.out


PIR = types.SimpleNamespace(ensure_graph=ensure_graph, snapshot=TD.FakePir.snapshot, restore=TD.FakePir.restore)
DGfake = types.SimpleNamespace(StateSaver=lambda G, pir, torch_: TD_StateSaver(G, pir, torch_))


class TD_StateSaver:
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


def plan_step(spec, j, last, cur, ntok, sep):
    return ("refresh", "period") if j - last >= spec["R"] else ("pin", "")


def full_state(G):
    t = [G.tok.clone(), G.pos.clone()] + [x.clone() for x in G.lin.rec.values()] + [x.clone() for x in G.lin.conv.values()]
    for st in G.st.values():
        t += [st.Kd.clone(), st.Vd.clone(), st.Kp.clone(), st.Vp.clone(), st.clp.clone(), st.cld.clone(), st._gq_qring.clone()]
    return t


def same_state(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def logits_valid_state(G):
    t = [G.tok.clone(), G.pos.clone()] + [x.clone() for x in G.lin.rec.values()] + [x.clone() for x in G.lin.conv.values()]
    for st in G.st.values():
        t += [st.Kd[0, :int(st.cld[0])].clone(), st.Vd[0, :int(st.cld[0])].clone(), st.clp.clone(), st.cld.clone()]
        for h in range(HQ):
            t += [st.Kp[h, :int(st.clp[h])].clone(), st.Vp[h, :int(st.clp[h])].clone()]
    return t


def prefill_G():
    return FakeG()


w = SL.hash_w(DH, torch, "cpu")
x = torch.randn(5, 3, DH).bfloat16()
h1 = SL.row_hash(x, w, torch)
h2 = SL.row_hash(x[:, 1], w, torch)
check("1 hash shape independent", torch.equal(h1[:, 1], h2) and h1.shape == (5, 3))
check("1 hash distinct rows distinct", len(set(h1.flatten().tolist())) == 15)

T = [3] + [int(i) for i in (torch.arange(1, 60) % 37 + 1)]
T[-1] = EOS
spec = dict(R=8)
KEYS = {"pin": "pin", "refresh": "refresh"}


def build_S(n_steps, kind_seq=None):
    G = prefill_G()
    return G


def run_stream(G, upto, dense=False):
    last = 0
    j = 0
    cur = T[0]
    kinds = []
    for idx in range(1, upto + 1):
        sk, _ = plan_step(spec, j, last, cur, idx, set())
        if sk == "refresh":
            last = j
        ensure_graph(G, None, "fa3dense" if dense else sk)
        G.tok[0] = cur
        G.step()
        kinds.append(sk)
        cur = T[idx]
        j += 1
    return kinds


GS = FakeG()
kS = run_stream(GS, 13)
GR = FakeG()
R_state = {}
cur = T[0]
R_logits = {}
for idx in range(1, 40):
    R_state[idx] = dict(rec={l: r.clone() for l, r in GR.lin.rec.items()}, conv={l: c.clone() for l, c in GR.lin.conv.items()})
    ensure_graph(GR, None, "fa3dense")
    GR.tok[0] = cur
    GR.step()
    R_logits[idx] = GR.logits_out[0].clone()
    cur = T[idx]
R_kv = {lid: (st.Kd[0, N0:N0 + 40].clone(), st.Vd[0, N0:N0 + 40].clone()) for lid, st in GR.st.items()}

GS = FakeG()
kinds = run_stream(GS, 20)
m = int(GS.st[3].cld[0]) - N0
sw = SL.Swapper(GS, N0, R_kv, R_state, torch, w=w)
ok_all = True
for lid, st in GS.st.items():
    rm, nb = SL.pack_rowmap(st, N0, m, w, torch)
    ok_all &= (nb == 0)
    for h in range(HQ):
        for p in range(m):
            ok_all &= bool(torch.equal(st.Kp[h, int(rm[h, p]), 0], st.Kd[0, N0 + p, h // GRP]))
check("2 pack_rowmap: one exact row per position and head (all layers)", ok_all)
check("2 kinds include a refresh and pins", "refresh" in kinds and "pin" in kinds, kinds)

before = full_state(GS)
undo, nb = sw.apply_kv(list(GS.st), m, with_pack=True)
changed = not same_state(before, full_state(GS))
sw.undo_kv(undo)
check("3 apply_kv changes the state", changed)
check("3 undo_kv restores every tensor bit-for-bit", same_state(before, full_state(GS)) and nb == 0)
undo, nb = sw.apply_kv(list(GS.st), m, with_pack=True, own=True)
check("3 own=True (S's own rows) changes nothing", same_state(before, full_state(GS)))
sw.undo_kv(undo)

idx = int(GS.pos[0]) - N0 + 1
cur = T[idx - 1]
saver = TD_StateSaver(GS, PIR, torch)
saver.save()


def plain_logits(G, kind):
    ensure_graph(G, None, kind)
    G.tok[0] = cur
    G.step()
    return G.logits_out[0].clone()


s_before = logits_valid_state(GS)
ls0 = plain_logits(GS, "pin")
saver.restore()
check("4 saver restores after a plain step (valid rows)", same_state(s_before, logits_valid_state(GS)))
arms = SL.make_arms(list(GS.st), list(GS.lin.rec), ["A", "B", "C", "D", "SELF", "A_g1", "A_g2", "A_g3", "A_g4", "B_g1", "B_g2", "B_g3", "B_g4"])
check("4 group arms split 4 layers 1+1+1+1 and 8 layers 2+2+2+2", [len(arms[f"A_g{k}"]["kv"]) for k in range(1, 5)] == [1, 1, 1, 1]
      and [len(arms[f"B_g{k}"]["gdn"]) for k in range(1, 5)] == [2, 2, 2, 2])
tgt = T[idx]
info = dict(idx=idx, j=13, kind="pin", tgt=tgt, cur=cur, ls0=ls0, keys=KEYS, n_before=int(GS.st[3].cld[0]))
S_ns = types.SimpleNamespace(G=GS, graphs={}, eos={EOS})
rows = SL.run_trials(info, arms, sw, GS, PIR, S_ns, saver, torch, R_logits[idx], ls0, T)
byname = {r["arm"]: r for r in rows}
check("4 state identical after all trials (valid rows)", same_state(s_before, logits_valid_state(GS)))
check("4 controls present R0 / S0", "R0" in byname and "S0" in byname and byname["R0"]["kl_R"] == 0.0)
check("4 SELF == S0 bit-identical, KL equal", byname["SELF"]["same_as_S0"] and abs(byname["SELF"]["kl_R"] - byname["S0"]["kl_R"]) < 1e-9, byname["SELF"])
check("4 A differs from S0", not byname["A"]["same_as_S0"] and byname["A"]["rm_ok"])
check("4 B differs from S0", not byname["B"]["same_as_S0"])
check("4 C differs from A and B", byname["C"]["kl_R"] != byname["A"]["kl_R"] and byname["C"]["kl_R"] != byname["B"]["kl_R"])
check("4 every group arm ran (rm_ok on KV groups)", all(f"A_g{k}" in byname and byname[f"A_g{k}"]["rm_ok"] for k in range(1, 5)))
ls_d = plain_logits(GS, "fa3dense")
saver.restore()
ensure_graph(GS, None, "pin")
rowD = byname["D"]
pkD, lpD = FL.lstats(ls_d, tgt, torch)
_, lpR = FL.lstats(R_logits[idx], tgt, torch)
check("4 D == dense step on S's state", abs(FL.kl(lpR, lpD) - rowD["kl_R"]) < 1e-9)
check("4 frac_removed = 1 - kl/kl0", all(abs(r["frac_removed"] - (1 - r["kl_R"] / r["kl_S0"])) < 1e-9 for r in rows if r["arm"] not in ("S0",) and r["frac_removed"] is not None))
check("4 C reduces KL to R vs S0 in the fake (sanity)", byname["C"]["kl_R"] < byname["S0"]["kl_R"], (byname["C"]["kl_R"], byname["S0"]["kl_R"]))

def run_loop(trial):
    G = FakeG()
    run_stream(G, 12)
    S_ = types.SimpleNamespace(G=G, graphs={}, eos={EOS})
    ctx = dict(toksA=T[:13], sw=T[12])
    sv = TD_StateSaver(G, PIR, torch)
    swp = SL.Swapper(G, N0, R_kv, R_state, torch, w=w)
    arms_ = SL.make_arms(list(G.st), list(G.lin.rec), ["A", "B", "C", "D", "SELF"])

    def tf(info):
        return SL.run_trials(info, arms_, swp, G, PIR, S_, sv, torch, R_logits[info["idx"]], info["ls0"], T)
    lp = SL.swap_loop(S_, spec, ctx, KEYS, PIR, None, sv, plan_step, set(), 64, T, torch, flips=({20, 21, 25, 32} if trial else None), trial_fn=(tf if trial else None))
    return G, lp


G0, lp0 = run_loop(False)
G1, lp1 = run_loop(True)
check("5 tokens equal with and without trials", lp0["tokens"] == lp1["tokens"] and len(lp0["tokens"]) > 40)
same_rows = all(a["sp_top"] == b["sp_top"] and a["sp_val"] == b["sp_val"] for a, b in zip(lp0["rows"], lp1["rows"]))
check("5 per-step logit stats identical with and without trials (no trace)", same_rows and len(lp0["rows"]) == len(lp1["rows"]))
check("5 final state identical with and without trials", same_state(logits_valid_state(G0), logits_valid_state(G1)))
check("5 replay_identical at every trial step", all(r.get("replay_identical") for r in lp1["rows"] if r["idx"] in (20, 21, 25, 32)) and lp1["n_replay_bad"] == 0)
check("5 trial rows: 4 flips x (R0, S0 + 5 arms)", len(lp1["trial_rows"]) == 4 * 7, len(lp1["trial_rows"]))
kinds_at = {r["idx"]: r["kind"] for r in lp1["rows"]}
check("5 a refresh step is among the trial steps", "refresh" in {kinds_at[i] for i in (20, 21, 25, 32)}, kinds_at)
check("5 flip logits kept for the flip steps", set(lp1["flip_logits"]) == {20, 21, 25, 32})
byk = {(r["idx"], r["arm"]): r for r in lp1["trial_rows"]}
check("5 SELF identical to S0 at every trial step incl. refresh", all(byk[(i, "SELF")]["same_as_S0"] for i in (20, 21, 25, 32)))
check("5 rm_ok true wherever the pack was swapped", all(byk[(i, "A")]["rm_ok"] for i in (20, 21, 25, 32)))

print("\nFAILS:", FAILS if FAILS else "none")
sys.exit(1 if FAILS else 0)
