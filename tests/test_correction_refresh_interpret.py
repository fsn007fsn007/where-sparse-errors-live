from __future__ import annotations

import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from pinpoint.correction import correction_loops as PC
from pinpoint.correction import correction_refresh_kernel as K

NEG = float("-inf")


def rel(a, b, floor=1e-6):
    return float(((a - b).abs() / b.abs().clamp_min(floor)).max())


def rel_vec(a, b):
    return float(((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-30)).max())


def make_case(seed, Hkv, G, D, CAP, n, lo, nsel, qscale=1.0, scaling=None, mode="rand", dev="cpu"):
    g = torch.Generator().manual_seed(seed)
    Hq = Hkv * G
    Kc = torch.randn(CAP, Hkv, D, generator=g).to(torch.bfloat16)
    Vc = torch.randn(CAP, Hkv, D, generator=g).to(torch.bfloat16)
    q = (torch.randn(Hq, D, generator=g) * qscale).to(torch.bfloat16)
    nblk = lo // K.BLOCK
    top = torch.full((Hq, nsel), -1, dtype=torch.int64)
    for h in range(Hq):
        if mode == "all":
            ids = torch.arange(nblk)
        elif mode == "partial":
            ids = torch.randperm(nblk, generator=g)[: nsel // 2]
        elif mode == "b0":
            ids = torch.cat([torch.tensor([0]), torch.randperm(nblk - 1, generator=g)[: nsel - 1] + 1]) if nblk > 1 else torch.tensor([0])
        else:
            ids = torch.randperm(nblk, generator=g)[: min(nsel, nblk)]
        ids = ids.sort().values
        top[h, : ids.numel()] = ids
    scaling = scaling if scaling is not None else D ** -0.5
    return dict(q=q, K=Kc, V=Vc, top=top, n=torch.tensor([n], dtype=torch.int32), lo=torch.tensor([lo], dtype=torch.int32), scaling=scaling,
                Hkv=Hkv, G=G, D=D, CAP=CAP)


def run_case(name, c, ch, pvm, tol, bn=64):
    top_ref = c["top"].clone()
    top_ref = torch.where(top_ref < 0, top_ref[:, :1], top_ref)
    ref = PC.exact_pass(c["q"], c["K"], c["V"], c["n"], c["lo"], top_ref, c["scaling"], c["G"], K.SINK, K.BLOCK, chunk=256)
    ws = K.PCWorkspace(c["Hkv"] * c["G"], c["Hkv"], c["D"], c["CAP"], ch=ch, device="cpu")
    out = K.correction_refresh_kernel(c["q"], c["K"], c["V"], c["top"].int(), c["n"], c["lo"], c["scaling"], ws, bn=bn, pvm=pvm)
    errs = {}
    errs["alpha"] = rel(out["alpha"], ref["alpha"])
    errs["beta"] = rel(out["beta"], ref["beta"], 1e-12) if float(ref["beta"].min()) > 1e-12 else float((out["beta"] - ref["beta"]).abs().max()) * 1e4
    errs["Zs"] = rel(out["Zs"], ref["Zs"], 1.0)
    errs["Z"] = rel(out["Z"], ref["Z"], 1.0)
    errs["o"] = rel_vec(out["o"], ref["o"])
    allsel = bool((ref["beta"] == 0).all())
    if allsel:
        errs["Zu"] = 0.0 if bool((out["Zu"] == NEG).all()) and bool((ref["Zu"] == NEG).all()) else 1.0
        errs["u"] = 0.0 if float(out["u"].abs().max()) == 0.0 and float(ref["u"].abs().max()) == 0.0 else 1.0
    else:
        errs["Zu"] = rel(out["Zu"], ref["Zu"], 1.0)
        ok = ref["beta"] > 1e-12
        errs["u"] = rel_vec(out["u"][ok], ref["u"][ok]) if bool(ok.any()) else 0.0
    bad = {k: v for k, v in errs.items() if not (v <= tol)}
    nan = any(bool(torch.isnan(out[k]).any()) for k in out)
    st = "PASS" if not bad and not nan else "FAIL"
    print(f"{st} {name:34s} max_err " + " ".join(f"{k}={v:.1e}" for k, v in errs.items()) + (" NaN!" if nan else ""))
    return st == "PASS"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--pvm", default="split2")
    ap.add_argument("--big", action="store_true", help="also D=256, G=6, Hkv=4 (slow in the interpreter)")
    a = ap.parse_args()
    cases = []
    B = 128
    cases += [
        ("random small", dict(Hkv=2, G=6, D=64, CAP=1536, n=1400, lo=1024, nsel=4), 256, 64),
        ("n at tail end of cap", dict(Hkv=2, G=6, D=64, CAP=1024, n=1024, lo=768, nsel=3), 256, 64),
        ("n mid-tile (n % 64 != 0)", dict(Hkv=1, G=6, D=64, CAP=1024, n=777, lo=640, nsel=3, seed=3), 256, 64),
        ("block 0 selected + sinks", dict(Hkv=2, G=6, D=64, CAP=1280, n=1200, lo=1024, nsel=4, mode="b0", seed=5), 256, 64),
        ("empty tail (lo == n)", dict(Hkv=1, G=6, D=64, CAP=1024, n=768, lo=768, nsel=3, seed=7), 256, 64),
        ("tail only lo=0 (blocks unused)", dict(Hkv=1, G=6, D=64, CAP=512, n=300, lo=128, nsel=0 + 1, seed=9), 128, 64),
        ("all selected (alpha=1,u=0)", dict(Hkv=2, G=6, D=64, CAP=1024, n=900, lo=768, nsel=6, mode="all", seed=11), 256, 64),
        ("unused slots (-1), partial", dict(Hkv=2, G=6, D=64, CAP=1280, n=1100, lo=1024, nsel=6, mode="partial", seed=13), 256, 64),
        ("peaked logits qscale 6", dict(Hkv=2, G=6, D=64, CAP=1536, n=1500, lo=1280, nsel=4, qscale=6.0, seed=17), 512, 64),
        ("G=4 (padding rows)", dict(Hkv=2, G=4, D=64, CAP=1024, n=1000, lo=896, nsel=3, seed=19), 256, 32),
        ("single split (ch >= cap)", dict(Hkv=1, G=6, D=64, CAP=512, n=500, lo=384, nsel=2, seed=21), 512, 64),
    ]
    if a.big:
        cases.append(("D=256 G=6 Hkv=4", dict(Hkv=4, G=6, D=256, CAP=1024, n=950, lo=768, nsel=4, seed=23), 256, 64))
    npass = 0
    for name, kw, ch, bn in cases:
        kw = dict(kw)
        seed = kw.pop("seed", 1)
        if kw.get("nsel", 1) == 10 and name.startswith("unused"):
            c = make_case(seed, **kw)
        else:
            c = make_case(seed, **kw)
        npass += run_case(name, c, ch, a.pvm, a.tol, bn)
    print(f"{npass}/{len(cases)} passed (tol {a.tol:g}, pvm {a.pvm}, interpret={os.environ.get('TRITON_INTERPRET')})")
    sys.exit(0 if npass == len(cases) else 1)


if __name__ == "__main__":
    main()
