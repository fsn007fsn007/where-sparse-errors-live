import json, glob, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = os.path.join(os.environ.get("PINPOINT_ROOT", "."), "large_model")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
d = {}
for f in glob.glob(os.path.join(R, "host*", "out", "swap_acc.jsonl")):
    for l in open(f):
        r = json.loads(l)
        d.setdefault((r["pass_name"], r["case_id"]), {})[r["rel"]] = r["l2"]
C = {"k0": "#888888", "k1": "#9ecae1", "k16": "#3182bd", "k64": "#e6550d"}
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for p, lab in (("k0", "floor (exact refresh only)"), ("k1", "1 sparse step"), ("k16", "16 sparse steps"), ("k64", "64 sparse steps")):
    cases = [v for (pp, c), v in d.items() if pp == p]
    xs = sorted(set.intersection(*[set(v) for v in cases]))
    xs = [x for x in xs if x >= 1]
    ax.plot(xs, [np.median([v[x] for v in cases]) for x in xs], color=C[p], lw=1, label=lab)
ax.set_xlabel("dense steps after the window"); ax.set_ylabel("relative L2, final hidden state")
ax.legend(frameon=False, fontsize=6.5); fig.tight_layout(); fig.savefig(os.path.join(OUT, "F5_curve_27b.pdf"))
print({p: len([1 for (pp, c) in d if pp == p]) for p in C})
