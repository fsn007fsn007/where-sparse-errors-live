import json, os, subprocess, sys, tempfile, types
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch
from pinpoint.loops import run_guards as DG
from pinpoint.loops import layer_subset_loops as DQ

FAILS = []


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + ((" " + str(extra)) if (extra and not cond) else ""))
    if not cond:
        FAILS.append(name)


IDS = list(range(3, 64, 4))
check("16 layers", len(IDS) == 16 and IDS[-1] == 63)
f12, l4 = DQ.split_ids(IDS)
check("first 12 / last 4", f12 == list(range(3, 48, 4)) and l4 == [51, 55, 59, 63], (f12, l4))
check("split is order independent", DQ.split_ids(IDS[::-1]) == (f12, l4))
check("P0 dense none", DQ.dense_ids_of("P0", IDS) == [] and DQ.pin_ids_of("P0", IDS) == IDS)
check("P1 dense last 4", DQ.dense_ids_of("P1", IDS) == l4 and DQ.pin_ids_of("P1", IDS) == f12)
check("P2 dense first 12", DQ.dense_ids_of("P2", IDS) == f12 and DQ.pin_ids_of("P2", IDS) == l4)
check("P3 dense all", DQ.dense_ids_of("P3", IDS) == IDS and DQ.pin_ids_of("P3", IDS) == [])
try:
    DQ.split_ids(IDS[:15]); check("bad layer count raises", False)
except ValueError:
    check("bad layer count raises", True)

m = DQ.layer_modes(IDS, l4, "pinq")
check("modes P1", [m[i] for i in IDS] == ["pinq"] * 12 + ["fa3dense"] * 4)
try:
    DQ.layer_modes(IDS, [4], "x"); check("unknown dense layer raises", False)
except ValueError:
    check("unknown dense layer raises", True)
check("keys P0", DQ.graph_keys_of("P0", "kp", "kr") == {"pin": "kp", "refresh": "kr"})
check("keys P3", DQ.graph_keys_of("P3", "kp", "kr") == {"pin": "fa3dense", "refresh": "fa3dense"})
check("keys P1/P2 own", DQ.graph_keys_of("P1", "kp", "kr")["pin"] == "lsub_P1_pin" and DQ.graph_keys_of("P2", "kp", "kr")["refresh"] == "lsub_P2_ref")


def plan_step(spec, j, last, cur, ntok, sep):
    return ("refresh", "period") if j - last >= spec["R"] else ("pin", "")


SPEC = dict(R=16)
for arm, has_ref in (("P0", True), ("P1", True), ("P2", True), ("P3", False)):
    pl = DQ.make_plan(arm, IDS, plan_step, set())
    kinds, last = [], 0
    for j in range(40):
        k, _ = pl(SPEC, j, last, 5, 20 + j)
        if k == "refresh":
            last = j
        kinds.append(k)
    check(f"plan {arm}: refresh steps {'present' if has_ref else 'absent'}", (("refresh" in kinds) == has_ref), kinds)
    if has_ref:
        check(f"plan {arm}: refresh every 16", [j for j, k in enumerate(kinds) if k == "refresh"] == [16, 32], [j for j, k in enumerate(kinds) if k == "refresh"])

with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "config.json")
    lt = ["linear_attention" if (i + 1) % 4 else "full_attention" for i in range(64)]
    json.dump({"text_config": {"layer_types": lt, "num_hidden_layers": 64}}, open(p, "w"))
    c = DQ.check_layers_vs_config(IDS, p)
    check("config layer_types equal", c["equal"] is True and c["config_ids"] == IDS, c)
    json.dump({"num_hidden_layers": 64, "full_attention_interval": 4}, open(p, "w"))
    check("config interval equal", DQ.check_layers_vs_config(IDS, p)["equal"] is True)
    check("config mismatch detected", DQ.check_layers_vs_config(IDS[:-1] + [62], p)["equal"] is False)

EOS, V = 99, 100
STREAM = [7, 8, 9, 10] * 20 + [EOS]


class Layer:
    def __init__(self):
        self.cld = torch.zeros(1, dtype=torch.int64)
        self.nr = torch.zeros(1, dtype=torch.int64)
        self.clp = torch.zeros(3, dtype=torch.int32)
        self.log = []


class FakeG:
    def __init__(self):
        self.st = {i: Layer() for i in IDS}
        self.tok = torch.zeros(1, dtype=torch.long)
        self.pos = torch.zeros(1, dtype=torch.long)
        self.lin = types.SimpleNamespace(conv={0: torch.zeros(1, 2)}, rec={0: torch.zeros(1, 3, 3)})
        self.n, self.nrem, self.nsink = [0], [0], [0]
        self.graph = None
        self.logits_out = None


    def step(self):
        self.graph.replay()


class Graph:
    def __init__(self, G, modes):
        self.G, self.modes = G, dict(modes)
        self.out = torch.zeros(1, V)

    def replay(self):
        G = self.G
        p = int(G.pos[0])
        for lid, st in G.st.items():
            st.log.append(self.modes[lid])
            st.cld.add_(1)
        t = STREAM[min(p, len(STREAM) - 1)]
        self.out.zero_(); self.out[0, t] = 5.0
        G.tok.fill_(t)
        G.pos.add_(1)


class FakePir:
    graphs_modes = {}

    @staticmethod
    def ensure_graph(G, graphs, key):
        if key not in graphs:
            graphs[key] = Graph(G, FakePir.graphs_modes[key])
        G.graph = graphs[key]
        G.logits_out = G.graph.out


def run_arm(arm, k=3):
    G = FakeG()
    for st in G.st.values():
        st.cld.fill_(10)
    G.pos.fill_(10 + k + 1)
    dense_ids = DQ.dense_ids_of(arm, IDS)
    keys = DQ.graph_keys_of(arm, "pin_plain", "ref_plain")
    FakePir.graphs_modes = {
        "pin_plain": DQ.layer_modes(IDS, dense_ids, "pinq"), "ref_plain": DQ.layer_modes(IDS, dense_ids, "s4ev"),
        "fa3dense": DQ.layer_modes(IDS, IDS, "x"),
        "lsub_P1_pin": DQ.layer_modes(IDS, dense_ids, "pinq"), "lsub_P1_ref": DQ.layer_modes(IDS, dense_ids, "s4ev"),
        "lsub_P2_pin": DQ.layer_modes(IDS, dense_ids, "pinq"), "lsub_P2_ref": DQ.layer_modes(IDS, dense_ids, "s4ev")}
    S = types.SimpleNamespace(G=G, graphs={}, eos={EOS})
    ctx = dict(toksA=[7] * (k + 1), sw=7, d1=dict(times=[28.0] * k))
    plan = DQ.make_plan(arm, IDS, plan_step, set())
    loop = DQ.run_loop(DG, S, SPEC, ctx, keys, 200, plan, FakePir.ensure_graph, torch, False, FakePir)
    return G, loop, ctx


for arm in DQ.ARMS:
    G, loop, ctx = run_arm(arm)
    dense = set(DQ.dense_ids_of(arm, IDS))
    nsteps = len(loop["rows"])
    ok_modes = all(set(G.st[l].log) == ({"fa3dense"} if l in dense else {"pinq", "s4ev"}) for l in IDS)
    check(f"{arm}: every layer runs its arm's mode at every step", ok_modes and all(len(G.st[l].log) == nsteps for l in IDS))
    nref = loop["kinds"].count("refresh")
    check(f"{arm}: refresh steps {'>0' if arm != 'P3' else '==0'}", (nref > 0) == (arm != "P3"), nref)
    if arm != "P3":
        refl = [i for i, k in enumerate(loop["kinds"]) if k == "refresh"]
        check(f"{arm}: PinDec layers run the event mode exactly at refresh steps, dense layers never", all(
            (G.st[l].log[i] == "s4ev") == (i in refl) for l in IDS if l not in dense for i in range(nsteps)) and all(
            G.st[l].log[i] == "fa3dense" for l in dense for i in range(nsteps)))
    check(f"{arm}: tokens follow the fake stream and stop at EOS", loop["tokens"][-1] == EOS and loop["tokens"][:4] == [7, 7, 7, 7] and len(loop["tokens"]) == len(loop["step_ms"]) + 4)
    ss = DQ.step_stats(loop["rows"], ctx["d1"]["times"])
    check(f"{arm}: step stats", ss["n_steps"] == nsteps and ss["n_refresh"] == nref and ss["n_pin"] == nsteps - nref and abs(ss["warm_total_ms"] - 84.0) < 1e-9
          and abs(ss["decode_total_ms"] - (ss["loop_total_ms"] + 84.0)) < 1e-9, ss)

check("first_mismatch identical", DQ.first_mismatch([1, 2, 3], [1, 2, 3]) is None)
check("first_mismatch differs", DQ.first_mismatch([1, 2, 9], [1, 2, 3]) == 2)
check("first_mismatch prefix", DQ.first_mismatch([1, 2], [1, 2, 3]) == 2)
check("pct", DQ.pct([1, 2, 3, 4, 5], 50) == 3 and DQ.pct([], 50) is None)

r = subprocess.run([sys.executable, os.path.join(os.path.dirname(HERE), "pinpoint", "runners", "layer_subset_dense_run.py"), "--help"], capture_output=True, text=True)
check("layer_subset_dense_run.py --help", r.returncode == 0 and "--arm" in r.stdout, r.stderr[-300:])
r = subprocess.run([sys.executable, "-m", "py_compile", os.path.join(os.path.dirname(HERE), "pinpoint", "runners", "layer_subset_dense_run.py"), os.path.join(os.path.dirname(HERE), "pinpoint", "loops", "layer_subset_loops.py")], capture_output=True, text=True)
check("py_compile", r.returncode == 0, r.stderr[-300:])

print("\nFAILS:", FAILS if FAILS else "none")
sys.exit(1 if FAILS else 0)
