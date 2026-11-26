import os, sys, types
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch
from pinpoint.loops import run_guards as DG

FAILS = []


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + ((" " + str(extra)) if (extra and not cond) else ""))
    if not cond:
        FAILS.append(name)


EOS = 99
V = 100


class Layer:
    def __init__(self, cap=64):
        self.Kd = torch.zeros(1, cap, 2, 4)
        self.Vd = torch.zeros(1, cap, 2, 4)
        self.cld = torch.zeros(1, dtype=torch.int64)
        self.clp = torch.zeros(3, dtype=torch.int32)
        self.nr = torch.zeros(1, dtype=torch.int64)
        self.ar = torch.zeros(1, dtype=torch.long)


class Graph:
    def __init__(self, G, kind, seq):
        self.G, self.kind, self.seq = G, kind, seq
        self.out = torch.zeros(1, V)

    def replay(self):
        G = self.G
        p = int(G.pos[0])
        mark = 2.0 if self.kind == "dense" else (3.0 if self.kind == "refresh" else 1.0)
        for st in G.st.values():
            st.Kd[0, int(st.cld[0])] = mark + 0.01 * p
            st.Vd[0, int(st.cld[0])] = mark
            st.cld.add_(1)
            if self.kind != "dense":
                st.clp.add_(1)
            if self.kind == "refresh":
                st.clp.fill_(50)
        for r in G.lin.rec.values():
            r.add_(1.0)
        t = self.seq[min(p, len(self.seq) - 1)]
        self.out.zero_()
        self.out[0, t] = 5.0
        self.out[0, 1] = 1.0
        G.tok.fill_(t)
        G.pos.add_(1)
        G.log.append((self.kind, p))


class FakeG:
    def __init__(self, sparse_seq, dense_seq):
        self.st = {3: Layer(), 7: Layer()}
        self.tok = torch.zeros(1, dtype=torch.long)
        self.pos = torch.zeros(1, dtype=torch.long)
        self.lin = types.SimpleNamespace(conv={0: torch.zeros(1, 2)}, rec={0: torch.zeros(1, 3, 3)})
        self.n, self.nrem, self.nsink = [0], [0], [0]
        self.graph = None
        self.logits_out = None
        self.log = []
        self.graphs_obj = {"pin": Graph(self, "pin", sparse_seq), "refresh": Graph(self, "refresh", sparse_seq),
                           "fa3dense": Graph(self, "dense", dense_seq)}

    def step(self):
        self.n[0] += 1
        self.graph.replay()


class FakePir:
    @staticmethod
    def snapshot(G):
        t = [G.tok, G.pos] + list(G.lin.conv.values()) + list(G.lin.rec.values())
        for st in G.st.values():
            for name in ("cld", "clp", "nr"):
                t.append(getattr(st, name))
        return dict(t=[(x, x.clone()) for x in t], host=(list(G.n), list(G.nrem), list(G.nsink)), nr={l: int(st.nr[0]) for l, st in G.st.items()})

    @staticmethod
    def restore(G, snap):
        for x, c in snap["t"]:
            x.copy_(c)
        G.n, G.nrem, G.nsink = (list(h) for h in snap["host"])


def ensure_graph(G, graphs, key):
    G.graph = G.graphs_obj[key]
    G.logits_out = G.graph.out


def plan_step(spec, j, last, cur, ntok):
    return ("refresh", "period") if j - last >= spec["R"] else ("pin", "")


def run(sparse_seq, dense_seq, guard):
    G = FakeG(sparse_seq, dense_seq)
    for st in G.st.values():
        st.cld.fill_(10)
        st.clp.fill_(40)
    G.pos.fill_(10)
    G.n[0] = 10
    S = types.SimpleNamespace(G=G, graphs={}, eos={EOS})
    ctx = dict(toksA=[5, 6], sw=6)
    G.pos.fill_(12)
    for st in G.st.values():
        st.cld.fill_(12)
    r = DG.sparse_loop(S, dict(R=8), ctx, {"pin": "pin", "refresh": "refresh"}, 64, plan_step, ensure_graph, torch, False, pir=FakePir,
                       guard_ids=({EOS} if guard else None), dump_cb=(lambda j, i: dict(dumped=j)))
    return G, r


def state_of(G):
    return dict(cld=[int(s.cld[0]) for s in G.st.values()], clp=[s.clp.clone() for s in G.st.values()], pos=int(G.pos[0]), n=list(G.n),
                rec=G.lin.rec[0].clone(), tok=int(G.tok[0]), Kd=[s.Kd.clone() for s in G.st.values()])


SP = [0] * 12 + [7, 8, 9, EOS, 12, 13, 14, EOS] + [EOS] * 40
DN_OVER = [0] * 12 + [7, 8, 9, 11, 12, 13, 14, EOS] + [EOS] * 40
DN_ACC = list(SP)

G0, r0 = run(SP, DN_OVER, False)
check("no guard: tokens", r0["tokens"] == [5, 6, 7, 8, 9, EOS], r0["tokens"])
check("no guard: per-token step rows", len(r0["step_ms"]) == len(r0["tokens"]) - 2 and len(r0["rows"]) == len(r0["step_ms"]))
check("no guard: kinds follow plan (refresh at j=4 would be next)", r0["kinds"] == ["pin", "pin", "pin", "pin"], r0["kinds"])
check("no guard: no guard events", r0["guard"]["n_triggers"] == 0 and not r0["guard"]["enabled"])

G1, r1 = run(SP, DN_OVER, True)
ev = r1["guard"]["events"]
check("override: first trigger overridden, second (the real end) accepted", len(ev) == 2 and ev[0]["overridden"] and not ev[0]["accepted"] and ev[1]["accepted"], [(e["step"], e["overridden"]) for e in ev])
check("override: step / sparse tok / dense tok", ev[0]["step"] == 3 and ev[0]["sparse_tok"] == EOS and ev[0]["dense_tok"] == 11, ev[0])
check("override: tokens continue with the dense token then sparse", r1["tokens"][:6] == [5, 6, 7, 8, 9, 11] and r1["tokens"][-1] == EOS, r1["tokens"])
check("override: next step is a forced re-selection (refresh)", r1["kinds"][4] == "refresh" and r1["reasons"][4] == "guard_reselect" and r1["kinds"][5] == "pin", (r1["kinds"], r1["reasons"]))
n_steps = len(r1["tokens"]) - 2
check("override: cache length advanced exactly once per token", [int(s.cld[0])for s in G1.st.values()] == [12 + n_steps] * 2, ([int(s.cld[0]) for s in G1.st.values()], n_steps))
check("override: recurrent state advanced once per token", float(G1.lin.rec[0].mean()) == float(n_steps), float(G1.lin.rec[0].mean()))
check("override: Kd slot holds the dense K/V", float(G1.st[3].Vd[0, 15, 0, 0]) == 2.0, float(G1.st[3].Vd[0, 15, 0, 0]))
check("override: logged logits summaries + p_eos", ev[0]["sparse"]["argmax"] == EOS and ev[0]["dense"]["argmax"] == 11 and 0 < ev[0]["sparse"]["p_eos"] <= 1, ev[0])
check("override: dump callback ran for the first trigger", ev[0].get("dump") == dict(dumped=3))
check("override: guard_ms charged to the token", r1["step_ms"][3] >= ev[0]["guard_ms"] > 0)
check("override: saver time kept apart", r1["guard"]["saver_ms_total"] >= 0 and r1["guard"]["n_saves"] == len(r1["rows"]))

Ga, ra = run(SP, DN_ACC, True)
check("accept: one trigger accepted", len(ra["guard"]["events"]) == 1 and ra["guard"]["events"][0]["accepted"], ra["guard"]["events"])
check("accept: tokens equal the unguarded run", ra["tokens"] == r0["tokens"])
s0, sa = state_of(G0), state_of(Ga)
same = (s0["cld"] == sa["cld"] and s0["pos"] == sa["pos"] and s0["n"] == sa["n"] and torch.equal(s0["rec"], sa["rec"]) and s0["tok"] == sa["tok"]
        and all(torch.equal(a, b) for a, b in zip(s0["clp"], sa["clp"])) and all(torch.equal(a, b) for a, b in zip(s0["Kd"], sa["Kd"])))
check("accept: state bit-identical to the unguarded run (cld, clp, pos, host n, rec, tok, Kd)", same, (s0["cld"], sa["cld"], s0["pos"], sa["pos"]))

SP2 = [0] * 12 + [7, 8, 9, 10, 11, EOS] + [EOS] * 40
Gn, rn = run(SP2, SP2, True)
Gm, rm = run(SP2, SP2, False)
check("guard with the EOS only at the end: identical tokens", rn["tokens"] == rm["tokens"], (rn["tokens"], rm["tokens"]))

ids = [1, 2, 15 + 1, 15 + 2, 15 + 3, 15 + 4, 15 + 5, 15 + 6, 15 + 7, 3, 4, 16, 17, 18, 19, 20, 21, 22, 23, 24, 5]
dig = {str(i): 15 + i for i in range(10)}
pos = DG.find_item_positions(ids, ["1234567", "1234568"], dig)
check("find_item_positions: whole-number match only", pos["1234567"] == [2] and pos["1234568"] == [], pos)
lg = torch.zeros(V); lg[EOS] = 3.0; lg[4] = 2.0
s = DG.logit_summary(lg, {EOS}, torch)
check("logit_summary: argmax and P(EOS)", s["argmax"] == EOS and abs(s["p_eos"] - float(torch.softmax(lg, 0)[EOS])) < 1e-6 and s["top_ids"][1] == 4, s)

if __name__ == "__main__":
    print(("FAILED: " + ", ".join(FAILS)) if FAILS else "ALL PASS")
    sys.exit(1 if FAILS else 0)
