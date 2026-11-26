import glob, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = os.path.join(os.environ.get("PINPOINT_ROOT", "."), "hybrid_vs_transformer")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
C = {"floor": "#888888", "k1": "#9ecae1", "k16": "#3182bd", "k64": "#e6550d"}

def load(host, model, ctx):
    fs = sorted(glob.glob(os.path.join(R, host, "out", f"HYBTRF-{model}-{ctx}-L1*.npz")))
    assert len(fs) == 16, (model, ctx, len(fs))
    out = {}
    for f in fs:
        d = np.load(f); names = [str(n) for n in d["names"]]
        for a in ("floor", "P2_k1", "P2_k16", "P2_k64"):
            out.setdefault(a, []).append(d["e"][names.index(a)])
    return {a: np.median(np.stack(v), 0) for a, v in out.items()}

D = {(m, c): load(p, m, c) for m, p in (("hybrid", "host1"), ("trf", "host2")) for c in (4096, 16384)}
lab = {"hybrid": "Hybrid (Qwen3.5-0.8B)", "trf": "Transformer (Qwen3-0.6B)"}

def window(ax):
    ax.axvspan(32, 47.5, color="#3182bd", alpha=0.10, lw=0)
    ax.axvline(95.5, color="#e6550d", alpha=0.5, lw=0.8, ls=":")

fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.5), sharey=True)
for ax, m in zip(axs, ("hybrid", "trf")):
    d = D[(m, 4096)]; x = np.arange(544)
    ax.plot(x, d["floor"], color=C["floor"], lw=1, ls="--", label="numerical floor")
    for a, k in (("P2_k1", "k1"), ("P2_k16", "k16"), ("P2_k64", "k64")):
        ax.plot(x, d[a], color=C[k], lw=1.2, label=f"{k[1:]} sparse step" + ("s" if k != "k1" else ""))
    window(ax); ax.set_title(lab[m] + ", 4K", fontsize=8); ax.set_xlabel("answer step (forced decoding)")
axs[0].set_ylabel("relative L2 error of final hidden state"); axs[0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "F1_error_curve.pdf")); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.5), sharey=True)
for ax, c in zip(axs, (4096, 16384)):
    x = np.arange(544)
    for m, col in (("hybrid", "#d95f02"), ("trf", "#1b9e77")):
        d = D[(m, c)]
        ax.plot(x, d["P2_k64"], color=col, lw=1.3, label=f"{lab[m]}, k=64")
        ax.plot(x, d["P2_k16"], color=col, lw=0.9, ls="--", label=f"{lab[m]}, k=16")
    ax.axvspan(32, 47.5, color="#3182bd", alpha=0.10, lw=0); ax.axvline(95.5, color="k", alpha=0.35, lw=0.8, ls=":")
    ax.set_title(f"{c//1024}K tokens", fontsize=8); ax.set_xlabel("answer step (forced decoding)")
axs[0].set_ylabel("relative L2 error of final hidden state"); axs[0].legend(frameon=False, fontsize=6.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "F4_hybrid_vs_transformer.pdf")); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.3))
arms = ["Exact +\ndense", "PointPref +\ndense", "PinPoint"]; t = [147.2, 134.6, 133.5]
axs[0].barh(arms[::-1], t[::-1], color=["#3182bd", "#9ecae1", "#999999"]); axs[0].set_xlim(120, 150)
for i, v in enumerate(t[::-1]): axs[0].text(v + 0.3, i, f"{v}", va="center", fontsize=7)
axs[0].set_xlabel("whole request at 524K (s), 4 prompts, 384 forced tokens")
qa = ["Dense (FA3)", "PinPoint,\nno correction", "PinPoint"]; q = [0.846, 0.815, 0.837]
axs[1].barh(qa[::-1], q[::-1], color=["#3182bd", "#9ecae1", "#999999"]); axs[1].set_xlim(0.78, 0.86)
for i, v in enumerate(q[::-1]): axs[1].text(v + 0.001, i, f"{v}", va="center", fontsize=7)
axs[1].set_xlabel("item F1, 524K, 64 long-answer cases")
fig.text(0.5, -0.02, "Panels use different case sets; PointPref+dense F1 and no-correction time were not measured on them.", ha="center", fontsize=6.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "F3_speed_quality.pdf"), bbox_inches="tight"); plt.close(fig)
print("ok")
