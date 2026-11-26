import os, sys, types
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.environ.get("PINPOINT_CODE_DIR_LOCAL", os.path.join(os.environ.get("PINPOINT_ROOT", "."), "code"))
R2 = os.environ.get("SWAPTRIAL_CODE_DIR_LOCAL", os.path.join(os.environ.get("PINPOINT_ROOT", "."), "swaptrial", "code"))
CONTROLC = HERE
for p in (CODE, R2, CONTROLC, HERE):
    sys.path.insert(0, p)
import torch
from pinpoint.loops import accumulation_loops as OL
from pinpoint.loops import layer_matched_loops as OM
from pinpoint.loops import state_swap_loops as CL
from pinpoint.loops import swap_trial_loops as RL
from pinpoint.loops import swap_loops as SL

src = open(os.path.join(CONTROLC, "test_state_swap_loops.py"), encoding="utf-8").read()
cut = src.index("# ------------------------------------------------------------------ 1 dense_loop")
ns = {"__name__": "control_fakes", "__file__": os.path.join(CONTROLC, "test_state_swap_loops.py")}
exec(compile(src[:cut], "test_control_cpu_prefix", "exec"), ns)
FakeG0, PIR, plan_step, mkS, dense_prefix, spec, KEYS, DGfake, valid_state, same = (ns[k] for k in ("FakeG", "PIR", "plan_step", "mkS", "dense_prefix", "spec", "KEYS", "DGfake", "valid_state", "same"))
DH, N0, EOS = ns["DH"], ns["N0"], ns["EOS"]
T = ns["T"]
FAILS = []
HID, NLIN = 16, 48


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + ((" " + str(extra)) if (extra and not cond) else ""))
    if not cond:
        FAILS.append(name)


class FakeG(FakeG0):

    def __init__(self):
        super().__init__()
        self.lin = types.SimpleNamespace(conv={l: torch.zeros(1, 1) for l in range(NLIN)}, rec={l: torch.zeros(1, 1, 1) for l in range(NLIN)})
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

check("1 sites: window 64..127, pre-fixed sites 128 / 143 / 191", OM.SITES_FIXED == {128: "F1", 143: "F16", 191: "F64"} and OM.FIRST == 63 and OM.WINDOW_LAST == 127)
ids48 = list(range(1, 97, 2))
g1 = OM.r16_groups(ids48)
check("1 5 + 10 groups: RC0..RC2 contiguous, 16 each, disjoint, cover all 48", [k for k in g1 if k.startswith("RC")] == ["RC0", "RC1", "RC2"] and all(len(g1[f"RC{i}"]) == 16 for i in range(3))
      and g1["RC0"] == ids48[:16] and g1["RC2"] == ids48[32:] and sorted(sum((g1[f"RC{i}"] for i in range(3)), [])) == ids48)
rr = [tuple(g1[f"RR{s}"]) for s in OM.SUBSET_SEEDS]
check("1 10 random subsets: 16 distinct ids each, all inside the layer set, pairwise different", len(rr) == 10 and all(len(set(x)) == 16 and set(x) <= set(ids48) for x in rr) and len(set(rr)) == 10)
check("1 deterministic and order independent", OM.r16_groups(list(reversed(ids48))) == g1 and OM.hash_subset(ids48, 3) == g1["RR3"])
print("   regression subset RR1 =", g1["RR1"])
check("1 subset RR1 regression value", g1["RR1"] == OM.hash_subset(ids48, 1) and len(OM.hash_subset(ids48, 1)) == 16)

gk = FakeG()
kv_ids, gdn_ids = sorted(gk.st), sorted(gk.lin.rec)
a1 = OM.make_min_arms(kv_ids, gdn_ids, "e1")
a3 = OM.make_min_arms(kv_ids, gdn_ids, "e3")
check("2 e1: 7 + SELF + 2 TR + 3 RC + 10 RR = 23 arms; e3: 8 arms", len(a1) == 23 and len(a3) == 8 and set(a3) == set(OM.FACT_CELLS) | {"SELF"})
ok = True
for c in OM.FACT_CELLS:
    a = a1[c]
    ok = ok and (bool(a["kv"]) == ("K" in c)) and (bool(a["gdn"]) == ("R" in c)) and (a["dense"] == ("A" in c)) and not a["own"]
check("2 factorial cell flags (R -> gdn all, K -> kv all, A -> dense step)", ok and a1["SELF"]["own"] and a1["SELF"]["kv"] == kv_ids)
check("2 R16 arms restore only recurrent state of 16 layers, sparse step", all((len(a1[k]["gdn"]) == 16 and not a1[k]["kv"] and not a1[k]["dense"]) for k in a1 if k.startswith(("RC", "RR"))))

_g0 = FakeG(); ensure_graph(_g0, None, "fa3dense")
T[:] = CL.dense_free(types.SimpleNamespace(G=_g0, eos=set()), 3, 110)
T[-1] = EOS
SITES = {30: "F1", 36: "F16", 52: "F64"}
GR = FakeG(); ensure_graph(GR, None, "fa3dense")
Rd = OL.dense_loop_h(mkS(GR), T, torch, flips=set(SITES) | {21, 25}, keep_lp=True, keep_hid=True)
Mmax = max(set(SITES) | {21, 25}) - 1
R_kv = {lid: (st.Kd[0, N0:N0 + Mmax].clone(), st.Vd[0, N0:N0 + Mmax].clone()) for lid, st in GR.st.items()}
w = SL.hash_w(DH, torch, "cpu")


def sparse_to(G, upto, first=None):
    cur = T[0]
    for idx in range(1, 13):
        ensure_graph(G, None, "fa3dense"); G.tok[0] = cur; G.step(); cur = T[idx]
    cur, j, last = T[12], 0, 0
    for idx in range(13, upto):
        sk, _ = plan_step(spec, j, last, cur, idx, set())
        if sk == "refresh":
            last = j
        ensure_graph(G, None, KEYS[sk]); G.tok[0] = cur; G.step(); cur = T[idx]; j += 1
    return cur, j, last


def block(idx, profile="e1"):
    G = FakeG()
    cur, j, last = sparse_to(G, idx)
    sk, _ = plan_step(spec, j, last, cur, idx, set())
    sv = RL.CorrSaver(G, PIR2, DGfake)
    swp = CL.ControlSwapper(G, N0, R_kv, Rd["state"], torch, w=w)
    arms = OM.make_min_arms(sorted(G.st), sorted(G.lin.rec), profile)
    S_ = mkS(G)
    sv.save()
    s0 = valid_state(G)
    ensure_graph(G, None, KEYS[sk]); G.tok[0] = cur; G.step()
    ls0, h0 = G.logits_out[0].clone(), OL.read_hid(G)
    s_after_plain = valid_state(G)
    sv.restore()
    info = dict(idx=idx, j=j, kind=sk, site="FD", tgt=T[idx], cur=cur, ls0=ls0, h0=h0, keys=KEYS, n_before=int(G.st[3].cld[0]))
    rows = OM.run_trials_min(info, arms, swp, G, PIR2, S_, sv, torch, Rd["logits"][idx], Rd["hid"][idx], ls0, h0)
    sv.restore()
    ensure_graph(G, None, KEYS[sk]); G.tok[0] = cur; G.step()
    same_logits = torch.equal(G.logits_out[0], ls0) and torch.equal(OL.read_hid(G), h0)
    return rows, same(s_after_plain, valid_state(G)) and same_logits, sk


for idx in (21, 25, 30):
    rows, st_ok, sk = block(idx)
    by = {r["arm"]: r for r in rows}
    tag = f"3 idx {idx} ({sk})"
    check(tag + ": 25 rows (R0, S0 + 23 arms), arms by name", len(rows) == 25 and set(by) == {"R0", "S0"} | set(OM.make_min_arms([3], list(range(NLIN)), "e1")))
    check(tag + ": after the block: restore + the plain step again reproduces the first plain step (state, logits, hidden)", st_ok)
    check(tag + ": SELF == S0 bit for bit", by["SELF"]["same_as_S0"] and by["SELF"]["kl_R"] == by["S0"]["kl_R"] and by["SELF"]["l2"] == by["S0"]["l2"])
    check(tag + ": RKA == dense (KL 0, L2 0, logits and hidden bits equal R)", by["RKA"]["kl_R"] == 0.0 and by["RKA"]["l2"] == 0.0 and by["RKA"]["lp_equal_R"] and by["RKA"]["hid_equal_R"])
    check(tag + ": R0 row KL 0, L2 0; S0 row has KL > 0 and L2 > 0 (sparse memory differs)", by["R0"]["kl_R"] == 0.0 and by["R0"]["l2"] == 0.0 and by["S0"]["kl_R"] > 0 and by["S0"]["l2"] > 0)
    check(tag + ": TR_R == cell KA and TR_K == cell RA bit for bit", by["TR_R"]["equals_cell_bits"] and by["TR_K"]["equals_cell_bits"] and by["TR_R"]["equals_cell"] == "KA" and by["TR_K"]["equals_cell"] == "RA")
    check(tag + ": R and K and A each change the result relative to S0", all(by[c]["kl_R"] != by["S0"]["kl_R"] for c in ("R", "K", "A")), {c: by[c]["kl_R"] for c in ("R", "K", "A", "S0")})
    check(tag + ": R16 subsets change the result", all(by[k]["kl_R"] != by["S0"]["kl_R"] for k in by if k.startswith(("RC", "RR"))))
    check(tag + ": all rows carry kl_R, l2, top1, flip, kl_S0, l2_S0, site", all(all(k in r for k in ("kl_R", "l2", "top1", "flip", "kl_S0", "l2_S0", "site")) for r in rows))
    rows3, _, _ = block(idx, "e3")
    check(tag + ": e3 profile gives 10 rows and the same cell values as e1", len(rows3) == 10 and all(abs({r["arm"]: r["kl_R"] for r in rows}[r2["arm"]] - r2["kl_R"]) == 0 for r2 in rows3))

FIRSTt = 20
sites = {30: "F1", 36: "F16", 52: "F64"}


def run_x(with_trials):
    G = FakeG()
    dense_prefix(G, 12)
    S_ = mkS(G)
    ctx = dict(toksA=T[:13], sw=T[12])
    sv = RL.CorrSaver(G, PIR2, DGfake)
    swp = CL.ControlSwapper(G, N0, R_kv, Rd["state"], torch, w=w)
    arms = OM.make_min_arms(sorted(G.st), sorted(G.lin.rec), "e1")
    seen = []

    def tf(info):
        seen.append((info["idx"], info["kind"], info["site"]))
        return OM.run_trials_min(info, arms, swp, G, PIR2, S_, sv, torch, Rd["logits"][info["idx"]], Rd["hid"][info["idx"]], info["ls0"], info["h0"])
    res = OM.x_loop(S_, spec, ctx, KEYS, "control_dense", PIR2, plan_step, set(), T, torch, sv, tf if with_trials else (lambda i: []), sites if with_trials else {}, Rd["lp"], Rd["hid"], first=FIRSTt, stop=52)
    return G, res, seen


Gx, rx, seen = run_x(True)
Gy, ry, _ = run_x(False)
check("4 rows start at first and stop at the last site", rx["rows"][0]["idx"] == FIRSTt and rx["rows"][-1]["idx"] == 52 and rx["stop"] == 52)
kinds = {r["idx"]: r["kind"] for r in rx["rows"]}
check("4 refresh at first, then the natural schedule (refresh every 8 steps counted from first)", kinds[FIRSTt] == "refresh" and kinds[FIRSTt + 1] == "pin" and kinds[FIRSTt + 8] == "refresh" and kinds[FIRSTt + 16] == "refresh", kinds)
check("4 trial hooks only at the sites, with the site name", [s[0] for s in seen] == [30, 36, 52] and [s[2] for s in seen] == ["F1", "F16", "F64"], seen)
check("4 replay identical at every site (logits and hidden)", rx["n_replay_bad"] == 0 and all(r["replay_identical"] for r in rx["rows"] if r["site"]) and sum(1 for r in rx["rows"] if r["site"]) == 3)
check("4 the state after the loop is the same with and without trials", same(valid_state(Gx), valid_state(Gy)))
check("4 rows with and without trials agree (kl / l2 / flip)", [(r["idx"], r["kl"], r["l2"], r["flip"]) for r in rx["rows"]] == [(r["idx"], r["kl"], r["l2"], r["flip"]) for r in ry["rows"]])
check("4 trial rows: 25 per site", len(rx["trial_rows"]) == 75)
G5 = FakeG(); dense_prefix(G5, 12)
r5 = OM.x_loop(mkS(G5), spec, dict(toksA=T[:13], sw=T[12]), KEYS, "control_dense", PIR2, plan_step, set(), T, torch, RL.CorrSaver(G5, PIR2, DGfake), lambda i: [], {}, Rd["lp"], Rd["hid"], first=FIRSTt, stop=FIRSTt + 3)
check("4 no sites: the loop just follows the schedule (stop respected)", r5["rows"][-1]["idx"] == FIRSTt + 3 and len(r5["rows"]) == 4)

print("FAILS:", FAILS)
sys.exit(1 if FAILS else 0)
