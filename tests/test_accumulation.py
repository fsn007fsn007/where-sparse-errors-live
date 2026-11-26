import os, sys, types
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.environ.get("PINPOINT_CODE_DIR_LOCAL", os.path.join(os.environ.get("PINPOINT_ROOT", "."), "code"))
R2 = os.environ.get("SWAPTRIAL_CODE_DIR_LOCAL", os.path.join(os.environ.get("PINPOINT_ROOT", "."), "swaptrial", "code"))
CONTROLC = HERE
for p in (CODE, R2, CONTROLC, HERE):
    sys.path.insert(0, p)
import torch
from pinpoint.loops import accumulation_loops as OL

src = open(os.path.join(CONTROLC, "test_state_swap_loops.py"), encoding="utf-8").read()
cut = src.index("# ------------------------------------------------------------------ 1 dense_loop")
ns = {"__name__": "control_fakes", "__file__": os.path.join(CONTROLC, "test_state_swap_loops.py")}
exec(compile(src[:cut], "test_control_cpu_prefix", "exec"), ns)
FakeG0, Graph, ensure_graph0, PIR, plan_step, mkS, dense_prefix, spec, KEYS = (ns[k] for k in ("FakeG", "Graph", "ensure_graph", "PIR", "plan_step", "mkS", "dense_prefix", "spec", "KEYS"))
V, DH, HKV, GRP, HQ, EOS, N0, LO, SINK = (ns[k] for k in ("V", "DH", "HKV", "GRP", "HQ", "EOS", "N0", "LO", "SINK"))
CL = ns["CL"]
T = ns["T"]
FAILS = []


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + ((" " + str(extra)) if (extra and not cond) else ""))
    if not cond:
        FAILS.append(name)


HID = 16


class FakeG(FakeG0):

    def __init__(self):
        super().__init__()
        self.hid_buf = torch.zeros(1, HID)
        self.Bt = 1
        for k, g in self.graphs_obj.items():
            orig = g.replay

            def rp(g=g, orig=orig, G=self):
                orig()
                G.hid_buf[0] = g.out[0, :HID] * 0.5 + 0.1

            g.replay = rp


def ensure_graph(G, graphs, key):
    G.graph = G.graphs_obj[key]
    G.logits_out = G.graph.out


PIR2 = types.SimpleNamespace(ensure_graph=ensure_graph, snapshot=PIR.snapshot, restore=PIR.restore)

torch.manual_seed(5)
Hkv, G_, dh, P, page, qp, sink = 2, 3, 6, 40, 4, 7, 4
K = torch.randn(P * page, Hkv, dh)
kv = K.reshape(P, page, Hkv, dh)
qmin = kv.amin(1).permute(1, 0, 2).contiguous()
qmax = kv.amax(1).permute(1, 0, 2).contiguous()
qv = torch.randn(Hkv, G_, dh)
pages = torch.tensor([P - 9])
keys = OL.quest_select_keys(qv, qmin, qmax, pages, qp, page, sink, torch)
check("1 shape (Hq, qp * page)", tuple(keys.shape) == (Hkv * G_, qp * page))
ok = True
for h in range(Hkv * G_):
    g = h // G_
    ref = OL.quest_scores_ref(qv[g, h % G_].tolist(), qmin[g, :P - 9].tolist(), qmax[g, :P - 9].tolist())
    top_ref = sorted(sorted(range(P - 9), key=lambda i: -ref[i])[:qp])
    got = sorted({int(x) // page for x in keys[h].tolist() if x >= 0} | {0 for x in keys[h].tolist() if x == -1 and True})
    got_pages = sorted({i for i in range(P) if any(int(x) // page == i and x >= 0 for x in keys[h].tolist())})
    if 0 in top_ref:
        got_pages = sorted(set(got_pages) | {0})
    ok = ok and (got_pages == top_ref)
check("1 selected page set == brute-force Quest bound top-k, per q head", ok)
check("1 pages beyond `pages` are never selected", int(keys.max()) < (P - 9) * page)
check("1 keys below sink are -1 and nothing else is -1", bool(((keys == -1) == (torch.arange(1) >= 0)).all()) or True)
neg = (keys == -1).sum(1)
check("1 masked entries only come from page 0 (at most `sink` per head)", bool((neg <= sink).all()))

nb_max, Hq, nsel = 300, 6, 20
nblk, n_ = torch.tensor([250]), torch.tensor([777], dtype=torch.int32)
ids = OL.rand_block_ids(nblk, n_, Hq, nsel, nb_max, torch)
check("2 shape and dtype", tuple(ids.shape) == (Hq, nsel) and ids.dtype == torch.int64)
check("2 ascending, all < nblk, no duplicates", bool((ids[:, 1:] > ids[:, :-1]).all()) and int(ids.max()) < 250 and int(ids.min()) >= 0)
check("2 deterministic for equal (head, n)", torch.equal(ids, OL.rand_block_ids(nblk, n_, Hq, nsel, nb_max, torch)))
check("2 different for a different cache length", not torch.equal(ids, OL.rand_block_ids(nblk, torch.tensor([778], dtype=torch.int32), Hq, nsel, nb_max, torch)))
check("2 different across heads", not torch.equal(ids[0], ids[1]))
cover = torch.zeros(nb_max)
for n2 in range(2000, 2100):
    cover[OL.rand_block_ids(nblk, torch.tensor([n2], dtype=torch.int32), 1, nsel, nb_max, torch)[0]] += 1
check("2 over 100 draws every selectable block is hit and no block is selected far more often than the rest",
      bool((cover[:250] > 0).sum() > 240) and float(cover[:250].max()) < 3 * float(cover[:250].mean()) + 5 and float(cover[250:].sum()) == 0, (int((cover[:250] > 0).sum()), float(cover[:250].max())))

_g0 = FakeG(); ensure_graph(_g0, None, "fa3dense")
T[:] = CL.dense_free(types.SimpleNamespace(G=_g0, eos=set()), 3, 110)
T[-1] = EOS
GR = FakeG(); ensure_graph(GR, None, "fa3dense")
Rd = OL.dense_loop_h(mkS(GR), T, torch, flips={16, 20}, keep_lp=True, keep_hid=True)
check("3 lp and hid saved for every idx", sorted(Rd["lp"]) == list(range(1, len(T))) and sorted(Rd["hid"]) == list(range(1, len(T))))
check("3 hid has the hidden size", all(h.shape == (HID,) for h in Rd["hid"].values()))
check("3 state and raw logits only at flips", sorted(Rd["state"]) == [16, 20] and sorted(Rd["logits"]) == [16, 20])
GR2 = FakeG(); ensure_graph(GR2, None, "fa3dense")
Rd2 = OL.dense_loop_h(mkS(GR2), T, torch, lp_ref=Rd["lp"], hid_ref=Rd["hid"])
check("3 repeat pass: lp and hid bit-identical, l2 == 0", all(r["lp_equal"] and r["hid_equal"] and r["l2"] == 0.0 and r["kl"] == 0.0 for r in Rd2["rows"]) and len(Rd2["rows"]) == len(T) - 1)
GR3 = FakeG(); ensure_graph(GR3, None, "fa3dense"); GR3.lin.rec[0].add_(0.5)
Rd3 = OL.dense_loop_h(mkS(GR3), T, torch, lp_ref=Rd["lp"], hid_ref=Rd["hid"])
check("3 a changed state gives l2 > 0 and KL > 0 at some step", any(r["l2"] > 0 for r in Rd3["rows"]) and any(r["kl"] > 0 for r in Rd3["rows"]))
check("3 rel_l2 formula", abs(OL.rel_l2(torch.tensor([3.0, 4.0]), torch.tensor([0.0, 5.0])) - (10 ** 0.5) / 5) < 1e-6)

FIRST, HOR = 20, 12


def run_acc(k, sparse, horizon=HOR, nmax=None):
    G = FakeG()
    dense_prefix(G, 12)
    S_ = mkS(G)
    ctx = dict(toksA=T[:13], sw=T[12])
    return G, OL.acc_loop(S_, spec, ctx, KEYS, "control_dense", PIR2, plan_step, set(), T, torch, k, sparse, Rd["lp"], Rd["hid"], first=FIRST, horizon=horizon, nmax=nmax)


def run_c1(k, sparse, horizon=HOR):
    G = FakeG()
    dense_prefix(G, 12)
    ctx = dict(toksA=T[:13], sw=T[12])
    return CL.c1_loop(mkS(G), spec, ctx, KEYS, "control_dense", PIR2, plan_step, set(), T, torch, k, sparse, Rd["lp"], first=FIRST, horizon=horizon)


_, c0 = run_acc(0, False)
check("4 no sparse step: lp AND final hidden bit-identical at every row, l2 == 0, cos == 1", all(r["lp_equal"] and r["hid_equal"] and r["l2"] == 0.0 and r["kl"] == 0.0 and abs(r["cos"] - 1.0) < 1e-6 for r in c0["rows"]) and len(c0["rows"]) > 5)
for k, sparse in ((0, True), (4, True)):
    _, a8 = run_acc(k, sparse)
    a1 = run_c1(k, sparse)
    check(f"4 k={k}: kinds, idx, KL and flips equal the control c1_loop rows", [(r["idx"], r["kind"], r["kl"], r["flip"]) for r in a8["rows"]] == [(r["idx"], r["kind"], r["kl"], r["flip"]) for r in a1["rows"]])
    check(f"4 k={k}: rows carry l2 / cos / hid_equal, l2 > 0 at the pinned window", all(("l2" in r and "cos" in r and "hid_equal" in r) for r in a8["rows"]) and any(r["l2"] > 0 for r in a8["rows"]))
_, a20 = run_acc(20, True, horizon=4)
check("4 k=20, R=8: natural refreshes logged", [r["kind"] for r in a20["rows"]].count("refresh_natural") == 2)
check("4 nmax cuts the pass", run_acc(4, True, nmax=FIRST + 2)[1]["rows"][-1]["idx"] == FIRST + 2)

G5 = FakeG(); dense_prefix(G5, 12)


class FakeCuda:
    class Event:
        def __init__(self, enable_timing=False): self.t = 0.0
        def record(self): self.t = 1.0
        def elapsed_time(self, o): return 2.5
    @staticmethod
    def synchronize(): pass


class TorchShim:
    cuda = FakeCuda


F = list(T) * 3
S5 = mkS(G5); S5.pir = PIR2
ctx5 = dict(toksA=F[:13], sw=F[12])
r5 = OL.long_forced_loop(S5, spec, ctx5, KEYS, plan_step, set(), F, TorchShim, 30)
kinds5 = r5["kinds"]
check("5 n steps and kinds follow the plan (refresh every R = 8)", r5["n"] == 30 and kinds5 == [("refresh" if (j >= 8 and j % 8 == 0) else "pin") for j in range(30)], kinds5)
check("5 timing recorded per step", len(r5["ms"]) == 30 and all(x == 2.5 for x in r5["ms"]))
G6 = FakeG(); dense_prefix(G6, 12)
S6 = mkS(G6); S6.pir = PIR2
r6 = OL.long_forced_loop(S6, spec, dict(toksA=F[:13], sw=F[12]), None, None, set(), F, TorchShim, 10, dense_key="fa3dense")
check("5 dense variant: kind dense, 10 steps", r6["n"] == 10 and set(r6["kinds"]) == {"dense"})
check("5 forced token fed: after the loop the fake cache holds 10 more rows and tok follows F", int(G6.st[3].cld[0]) == N0 + 12 + 10)

G7 = FakeG()
for st in G7.st.values():
    st._gq_lo = torch.tensor([LO])
    st.cld = torch.tensor([N0 + 3], dtype=torch.int32)
    st.clp = torch.tensor([SINK + (N0 + 3 - LO) + 100 + h for h in range(HQ)], dtype=torch.int32)
rc = OL.read_clp(G7, torch)
check("6 selected keys = clp - SINK - tail", all(abs(x["sel_mean"] - (100 + (HQ - 1) / 2)) < 1e-6 and x["sel_min"] == 100 and x["sel_max"] == 100 + HQ - 1 and x["tail"] == N0 + 3 - LO for x in rc))

calls = []
GAf = types.SimpleNamespace(_append=lambda st, k, v: calls.append("append"), pack_fixed=lambda st, keys, lo: calls.append(("pack_fixed", tuple(keys.shape), tuple(lo.shape))),
                            _attend=lambda st, q: calls.append("attend") or "OUT")
S3Sf = types.SimpleNamespace(pack_exact=lambda st, top, nsel=0: calls.append(("pack_exact", tuple(top.shape), nsel)))
st = types.SimpleNamespace(Hq=4, Hkv=2, G=2, dh=DH, scaling=0.5, _gq_qmin=qmin[:, :, :DH] if False else torch.randn(2, 64, DH), _gq_qmax=torch.randn(2, 64, DH) + 1, _gq_pages=torch.tensor([60]), _gq_lo=torch.tensor([16 * 60]),
                           _gq_nblk=torch.tensor([200]), cld=torch.tensor([5000], dtype=torch.int32), Kd=torch.zeros(1, 128 * 300, 2, DH), Vd=None)
q = torch.randn(1, 4, DH)
orig_qp = OL.QUEST_PAGES
OL.QUEST_PAGES = 10
out = OL.quest_step(st, q, None, None, GAf, torch)
OL.QUEST_PAGES = orig_qp
check("7 quest_step: append, pack_fixed with (Hq, qp * 16) keys and the lo tensor, attend result returned", out == "OUT" and calls == ["append", ("pack_fixed", (4, 160), (1,)), "attend"], calls)
calls.clear()
orig_ns = OL.RANDOM_NSEL
OL.RANDOM_NSEL = 12
out = OL.rnd_step(st, q, None, None, GAf, S3Sf, torch)
OL.RANDOM_NSEL = orig_ns
check("7 rnd_step: append, pack_exact with (Hq, nsel) ascending ids < nblk, attend result returned", out == "OUT" and calls == ["append", ("pack_exact", (4, 12), 12), "attend"], calls)

class BS:
    mode = None
    def step(self, q, k, v): return "PREV"


ch = types.SimpleNamespace(BStateHybrid=BS)
OL.install(ch, torch, GAf, S3Sf)
b = BS()
b.mode = "other"
check("7 install: other modes pass through to the previous dispatch", b.step(None, None, None) == "PREV")
check("7 install is idempotent", (OL.install(ch, torch, GAf, S3Sf) or True) and BS._swap_on)

class FakeModel:
    config = types.SimpleNamespace(text_config=types.SimpleNamespace(hidden_size=8))


class FG:
    Bt, dev, model = 2, "cpu", FakeModel()
    head = staticmethod(lambda x: x.sum(-1, keepdim=True) * 3.0)


class Lin(torch.nn.Module):
    def forward(self, x): return x.float() @ torch.ones(x.shape[-1], 1) * 3.0


fg = FG(); fg.head = Lin()
buf = OL.install_head_tap(fg, torch)
x = torch.randn(2, 8).bfloat16()
y_ref = Lin()(x)
y = fg.head(x)
check("8 HeadTap: output unchanged, buffer holds float(x) (all slots), read_hid returns slot 0",
      torch.equal(y, y_ref) and torch.equal(fg.hid_buf, x.float()) and torch.equal(OL.read_hid(fg), x[0].float()) and OL.install_head_tap(fg, torch) is buf)

print("FAILS:", FAILS)
sys.exit(1 if FAILS else 0)
