import math, os, sys, types
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch
from tests import test_run_guards as TD
from pinpoint.loops import flip_loops as FL
from pinpoint.loops import run_guards as DG
from pinpoint.decode import bulk_arms as DB

FAILS = []


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + ((" " + str(extra)) if (extra and not cond) else ""))
    if not cond:
        FAILS.append(name)


EOS, V = TD.EOS, TD.V
PIR = types.SimpleNamespace(ensure_graph=TD.ensure_graph, snapshot=TD.FakePir.snapshot, restore=TD.FakePir.restore)

x = torch.tensor([1.0, 4.0, 3.0, 0.5, 2.0, -1.0, 0.0])
pk, lp = FL.lstats(x, 2, torch)
u = FL.unpack(pk.tolist(), "sp")
check("1 lstats top ids / margin / rank", u["sp_top"][:3] == [1, 2, 4] and abs(u["sp_margin"] - 1.0) < 1e-6 and u["sp_rank_tgt"] == 2, u)
check("1 lstats ptop / entropy / lp_tgt", abs(u["sp_ptop"] - float(torch.softmax(x, 0)[1])) < 1e-6 and abs(u["sp_ent"] - float(-(torch.softmax(x, 0) * torch.log_softmax(x, 0)).sum())) < 1e-5
      and abs(u["sp_lp_tgt"] - float(torch.log_softmax(x, 0)[2])) < 1e-6, u)
y = torch.tensor([1.0, 3.0, 3.5, 0.5, 2.0, -1.0, 0.0])
_, lpy = FL.lstats(y, 1, torch)
ref = float((torch.softmax(x, 0) * (torch.log_softmax(x, 0) - torch.log_softmax(y, 0))).sum())
check("1 kl", abs(FL.kl(lp, lpy) - ref) < 1e-6 and FL.kl(lp, lp) == 0.0)

torch.manual_seed(0)
Hkv, Gq, dk, N = 2, 3, 8, 300


class CovLayer:
    def __init__(self):
        self.Hkv, self.Hq, self.scaling = Hkv, Hkv * Gq, 0.25
        self.Kd = torch.randn(1, 512, Hkv, dk)
        self.cld = torch.tensor([N])
        self._gq_qring = torch.randn(self.Hq, 4, dk) * self.scaling
        self.pack_keep = None


lay = CovLayer()
Gc = types.SimpleNamespace(st={3: lay})


def brute_lse(st, qs, n, keys=None):
    out = []
    for h in range(st.Hq):
        g = h // Gq
        K = st.Kd[0, :n, g].float()
        if keys is not None:
            K = K[keys[h]]
        out.append(torch.logsumexp(K @ qs[h], 0))
    return torch.stack(out)


qs = lay._gq_qring[:, -1, :].float()
qb = (qs / lay.scaling).to(torch.bfloat16)[None]
qd = qb[0].float() * lay.scaling
check("2 dense_lse == brute force", torch.allclose(FL.dense_lse(lay, qd, N, torch, chunk=64), brute_lse(lay, qd, N), atol=1e-5))
full_lse = lambda st, q: (None, brute_lse(st, q[0].float() * st.scaling, int(st.cld[0])))
cov = FL.make_cov_fn(Gc, full_lse, torch, chunk=64)()
check("2 coverage 1 when the pack holds every key", all(abs(v - 1) < 1e-5 for v in cov["cov_mean"] + cov["cov_min"] + cov["cov_p10"]), cov)
keep = [torch.arange(0, N, 2) for _ in range(lay.Hq)]
half_lse = lambda st, q: (None, brute_lse(st, q[0].float() * st.scaling, int(st.cld[0]), keep))
cov2 = FL.make_cov_fn(Gc, half_lse, torch, chunk=64)()
exp_c = torch.exp(brute_lse(lay, qd, N, keep) - brute_lse(lay, qd, N))
check("2 coverage = exp(lse_pack - lse_dense): mean / min / p10 / max",
      abs(cov2["cov_mean"][0] - float(exp_c.mean())) < 1e-4 and abs(cov2["cov_min"][0] - float(exp_c.min())) < 1e-4 and abs(cov2["cov_p10"][0] - float(torch.quantile(exp_c, 0.1))) < 1e-4
      and abs(cov2["cov_max"][0] - float(exp_c.max())) < 1e-4 and 0 < cov2["cov_min"][0] < 1, (cov2, float(exp_c.mean())))


def rig(sparse_seq, dense_seq, margins_sparse=None):
    G = TD.FakeG(sparse_seq, dense_seq)
    for st in G.st.values():
        st.cld.fill_(12); st.clp.fill_(40); st._gq_qring = torch.zeros(2, 4, 3)
    G.pos.fill_(12); G.n[0] = 12
    S = types.SimpleNamespace(G=G, graphs={}, eos={EOS})
    return G, S


def plan(spec, j, last, cur, nt, sep):
    return ("refresh", "period") if j - last >= spec["R"] else ("pin", "")


KEYS = {"pin": "pin", "refresh": "refresh"}
T = list(range(5, 35)) + [EOS]
SP = [0] * 12 + [7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, EOS] + [EOS] * 40
sp_pred = {13 + m: T[13 + m] for m in range(len(T) - 13)}
sp_pred[20] = 77
SP = [0] * 12 + [sp_pred[13 + m] for m in range(len(T) - 13)] + [EOS] * 40
DN = [0] * 12 + [T[13 + m] for m in range(len(T) - 13)] + [EOS] * 40
ctx = dict(toksA=T[:13], sw=T[12])
ref_logits = []
for m in range(len(T) - 1):
    lg = torch.zeros(V); lg[T[m + 1]] = 5.0; lg[1] = 1.0
    ref_logits.append(lg)
cov_calls = []
cov_fn = lambda: (cov_calls.append(1), dict(cov_mean=[0.9, 0.8], cov_min=[0.5, 0.4], cov_p10=[0.6, 0.5], cov_max=[1.0, 1.0]))[1]

G, S = rig(SP, DN)
saver = DB.TSaver(G, PIR, DG)
lp = FL.flip_loop(S, dict(R=4), ctx, KEYS, PIR, DG, saver, plan, set(), 64, "forced", torch, forced=T, ref_logits=ref_logits, cov_fn=cov_fn, use_events=False)
n_steps = len(T) - 13
check("3 forced: tokens equal the FA3 ids", lp["tokens"] == T, lp["tokens"])
check("3 forced: one row per sparse step, idx runs 13..", [x["idx"] for x in lp["rows"]] == list(range(13, len(T))), [x["idx"] for x in lp["rows"]])
check("3 forced: cache advanced exactly once per token", [int(s.cld[0]) for s in G.st.values()] == [12 + n_steps] * 2, [int(s.cld[0]) for s in G.st.values()])
check("3 forced: recurrent state advanced once per token", float(G.lin.rec[0].mean()) == float(n_steps), float(G.lin.rec[0].mean()))
check("3 forced: Kd slots hold the SPARSE step K (mark 1.0 pin / 3.0 refresh), not the dense one (2.0)", all(int(round(float(G.st[3].Kd[0, 12 + i, 0, 0]))) in (1, 3) for i in range(n_steps)), [float(G.st[3].Kd[0, 12 + i, 0, 0]) for i in range(n_steps)])
fl = [x["idx"] for x in lp["rows"] if x["flip_tgt"]]
check("3 forced: flip found only at forced index 20", fl == [20], fl)
r16 = [x for x in lp["rows"] if x["idx"] == 20][0]
check("3 forced: dense-on-cache top-1 = FA3 token, flip_dc true at the flip", r16["dc_top"][0] == T[20] and r16["flip_dc"] and r16["tok_sparse"] == 77, r16)
check("3 forced: rank of the FA3 token under PinDec is > 1 at the flip, 1 elsewhere",
      all((x["sp_rank_tgt"] > 1) == (x["idx"] == 20) for x in lp["rows"]), [(x["idx"], x["sp_rank_tgt"]) for x in lp["rows"]])
check("3 forced: own-cache dense columns + KL columns present", all("do_top" in x and "kl_do_sp" in x and "kl_dc_sp" in x and "kl_do_dc" in x for x in lp["rows"]))
check("3 forced: KL(dense||sparse) > 0 at the flip, 0 elsewhere", all((x["kl_do_sp"] > 1e-6) == (x["idx"] == 20) for x in lp["rows"]), [(x["idx"], x["kl_do_sp"]) for x in lp["rows"]])
check("3 forced: flip_do agrees with flip_tgt (dense own reproduces FA3)", all(x["flip_do"] == x["flip_tgt"] for x in lp["rows"]))
check("3 forced: refresh every R=4 by step index (j=4, 8)", [x["j"] for x in lp["rows"] if x["kind"] == "refresh"] == list(range(4, n_steps, 4)), [(x["j"], x["kind"]) for x in lp["rows"]])
ages = [x["age"] for x in lp["rows"]]
check("3 forced: age values", ages[:10] == [0, 1, 2, 3, 0, 1, 2, 3, 0, 1], ages[:10])
check("3 forced: coverage columns and the callback once per step", all("cov_mean" in x for x in lp["rows"]) and len(cov_calls) == len(lp["rows"]))
check("3 forced: per-step timing keys", all(k in lp["rows"][0] for k in ("ev_sparse_ms", "ev_dense_ms", "save_ms", "restore_ms", "wall_sparse_ms", "wall_dense_ms")))
check("3 forced: dense totals accumulated", lp["totals"]["dense_ms"] >= 0 and lp["n_override"] == 0)
check("3 forced: step graphs used: dense then pin/refresh each step", [e[0] for e in G.log][:4] == ["dense", "pin", "dense", "pin"], G.log[:6])

G2, S2 = rig(SP, DN)
saver2 = DB.TSaver(G2, PIR, DG)
lo = FL.flip_loop(S2, dict(R=5), ctx, KEYS, PIR, DG, saver2, plan, set(), 64, "oracle", torch, use_events=False)
check("4 oracle: tokens follow the dense token (= T)", lo["tokens"] == T, lo["tokens"])
ov = [x for x in lo["rows"] if x["override"]]
check("4 oracle: exactly one override, at idx 20, sparse 77 vs dense T[20]", len(ov) == 1 and ov[0]["idx"] == 20 and ov[0]["tok_sparse"] == 77 and ov[0]["tok_dense_cache"] == T[20] and lo["n_override"] == 1, ov)
nxt = [x for x in lo["rows"] if x["idx"] == 21][0]
check("4 oracle: the step after an override is a forced re-selection (refresh, oracle_reselect)", nxt["kind"] == "refresh" and nxt["reason"] == "oracle_reselect", nxt)
after = [x for x in lo["rows"] if x["idx"] > 21]
check("4 oracle: period restarts from the forced re-selection", all(x["kind"] == "pin" for x in after[:3]), [(x["idx"], x["kind"], x["age"]) for x in after])
check("4 oracle: cache advanced once per token", [int(s.cld[0]) for s in G2.st.values()] == [12 + n_steps] * 2)

G3, S3 = rig(SP, DN)
lt = FL.flip_loop(S3, dict(R=4), ctx, KEYS, PIR, DG, None, plan, set(), 64, "timing", torch, forced=T, use_events=False)
check("5 timing: tokens = FA3 ids, only sparse graphs, no stats", lt["tokens"] == T and all(e[0] != "dense" for e in G3.log) and all("sp_top" not in x for x in lt["rows"]))
check("5 timing: same schedule as the forced pass", [x["kind"] for x in lt["rows"]] == [x["kind"] for x in lp["rows"]])
check("5 timing: sparse tokens per step identical to the forced pass", [x["tok_sparse"] for x in lt["rows"]] == [x["tok_sparse"] for x in lp["rows"]])

wl = [ref_logits[m].clone() for m in range(12)]
wl[5][T[6]] = -5.0; wl[5][3] = 6.0
wr = FL.warm_rows(wl, T, ref_logits, torch, torch.device("cpu"))
check("6 warm rows: 12 rows, flip at idx 6 only, own-cache columns", len(wr) == 12 and [x["idx"] for x in wr if x["flip_tgt"]] == [6] and all("do_top" in x for x in wr), [(x["idx"], x["flip_tgt"]) for x in wr])

try:
    from pinpoint.loops import flip_summary as SUM
    import random
    random.seed(1)
    sc = [random.random() for _ in range(60)]
    lab = [1 if random.random() < 0.3 else 0 for _ in range(60)]
    sc[3] = sc[7]
    pos_ = [s for s, l in zip(sc, lab) if l]; neg_ = [s for s, l in zip(sc, lab) if not l]
    br = sum((1.0 if p > n else (0.5 if p == n else 0.0)) for p in pos_ for n in neg_) / (len(pos_) * len(neg_))
    check("7 auc == brute-force pair count (ties 0.5)", abs(SUM.auc(sc, lab) - br) < 1e-12, (SUM.auc(sc, lab), br))
    check("7 auc degenerate (no positives) is None", SUM.auc([1, 2, 3], [0, 0, 0]) is None)
except ImportError as e:
    check("7 flip_summary importable", False, str(e))

if __name__ == "__main__":
    print(("FAILED: " + ", ".join(FAILS)) if FAILS else "ALL PASS")
    sys.exit(1 if FAILS else 0)
