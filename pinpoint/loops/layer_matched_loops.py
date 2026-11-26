"""Layer-matched restoration arms: contiguous thirds of the recurrent layers, random subsets, the generated cache, factorial cells and transplants."""
from __future__ import annotations

import hashlib

from pinpoint.loops import flip_loops as FL
from pinpoint.loops import accumulation_loops as OL

FIRST = 63
WINDOW = 64
WINDOW_LAST = FIRST + WINDOW
DELAYS = (1, 16, 64)
SITE_NAMES = {1: "F1", 16: "F16", 64: "F64"}
SITES_FIXED = {WINDOW_LAST + d: SITE_NAMES[d] for d in DELAYS}
SUBSET_SEEDS = tuple(range(1, 11))
SUBSET_SALT = bytes.fromhex('4f424a4d494e7c32303236313132377c523136').decode()
FACT_CELLS = ("R", "K", "A", "RK", "RA", "KA", "RKA")


def hash_subset(ids, seed, k=16):
    ranked = sorted(ids, key=lambda i: hashlib.sha256(f"{SUBSET_SALT}|{int(seed)}|{int(i)}".encode()).hexdigest())
    return sorted(ranked[:k])


def r16_groups(gdn_ids):
    ids = sorted(gdn_ids)
    out = {f"RC{k}": ids[16 * k:16 * (k + 1)] for k in range(len(ids) // 16)}
    for s in SUBSET_SEEDS:
        out[f"RR{s}"] = hash_subset(ids, s)
    return out


def make_min_arms(kv_ids, gdn_ids, profile="e1"):
    kv, gd = list(kv_ids), list(gdn_ids)
    out = {}
    for c in FACT_CELLS:
        out[c] = dict(kv=kv if "K" in c else [], gdn=gd if "R" in c else [], dense=("A" in c), own=False, tr=None)
    out["SELF"] = dict(kv=kv, gdn=[], dense=False, own=True, tr=None)
    if profile == "e1":
        out["TR_R"] = dict(kv=kv, gdn=gd, dense=True, own=False, tr="R")
        out["TR_K"] = dict(kv=kv, gdn=gd, dense=True, own=False, tr="K")
        for nm, ids in r16_groups(gd).items():
            out[nm] = dict(kv=[], gdn=ids, dense=False, own=False, tr=None)
    return out


def _snap_sparse(G, swp, m, torch):
    st = dict(rec={l: G.lin.rec[l].detach().clone() for l in G.lin.rec}, conv={l: G.lin.conv[l].detach().clone() for l in G.lin.conv})
    n0 = swp.n0
    kv = {lid: (s.Kd[0, n0:n0 + m].detach().clone(), s.Vd[0, n0:n0 + m].detach().clone()) for lid, s in G.st.items()}
    return st, kv


def run_trials_min(info, arms, swp, G, pir, S, saver, torch, R_logits_idx, R_hid_idx, ls0, h0, dense_key="fa3dense"):
    dev = swp.dev
    idx, sk, tgt, cur = info["idx"], info["kind"], info["tgt"], info["cur"]
    m = idx - 1
    lR = R_logits_idx.to(dev)
    hR = R_hid_idx.to(dev)
    pkR, lpR = FL.lstats(lR, tgt, torch)
    pin0, lp0 = FL.lstats(ls0, tgt, torch)
    kl0 = FL.kl(lpR, lp0)
    l20 = OL.rel_l2(h0.to(dev), hR)
    base = dict(idx=idx, j=info.get("j"), kind=sk, site=info.get("site"), kl_S0=kl0, l2_S0=l20)
    rows = []
    uR = FL.unpack(pkR.tolist(), "x")
    rows.append(dict(base, arm="R0", kl_R=0.0, l2=0.0, top1=int(uR["x_top"][0]), flip=bool(uR["x_top"][0] != tgt), n_bad=0))
    u0 = FL.unpack(pin0.tolist(), "x")
    rows.append(dict(base, arm="S0", kl_R=kl0, l2=l20, top1=int(u0["x_top"][0]), flip=bool(u0["x_top"][0] != tgt), n_bad=0))
    need_tr = any(a.get("tr") for a in arms.values())
    s_state, s_kv = _snap_sparse(G, swp, m, torch) if need_tr else (None, None)
    la_by_arm = {}
    for name, a in arms.items():
        undo, nbad = [], 0
        try:
            tr = a.get("tr")
            if tr == "R":
                undo, nbad = swp.apply_kv(a["kv"], m, with_pack=False, own=False)
                swp.apply_gdn(a["gdn"], idx)
                for l in a["gdn"]:
                    G.lin.rec[l].copy_(s_state["rec"][l]); G.lin.conv[l].copy_(s_state["conv"][l])
            elif tr == "K":
                undo, nbad = swp.apply_kv(a["kv"], m, with_pack=False, own=False)
                swp.apply_gdn(a["gdn"], idx)
                for lid in a["kv"]:
                    st = G.st[lid]
                    st.Kd[0, swp.n0:swp.n0 + m] = s_kv[lid][0]
                    st.Vd[0, swp.n0:swp.n0 + m] = s_kv[lid][1]
            else:
                if a["kv"]:
                    undo, nbad = swp.apply_kv(a["kv"], m, with_pack=(sk != "refresh" and not a["dense"]), own=a["own"])
                if a["gdn"]:
                    swp.apply_gdn(a["gdn"], idx)
            pir.ensure_graph(G, S.graphs, dense_key if a["dense"] else info["keys"][sk])
            G.tok[0] = cur
            G.step()
            la = G.logits_out[0].detach().float().clone()
            ha = OL.read_hid(G)
        finally:
            if undo:
                swp.undo_kv(undo)
            saver.restore()
        pk, lp = FL.lstats(la, tgt, torch)
        u = FL.unpack(pk.tolist(), "x")
        rows.append(dict(base, arm=name, kl_R=FL.kl(lpR, lp), l2=OL.rel_l2(ha, hR), top1=int(u["x_top"][0]), flip=bool(u["x_top"][0] != tgt), n_bad=nbad,
                         same_as_S0=bool(torch.equal(la, ls0)), lp_equal_R=bool(torch.equal(lp, lpR)), hid_equal_R=bool(torch.equal(ha, hR)),
                         lp_equal_S0=bool(torch.equal(la, ls0))))
        la_by_arm[name] = la
        del lp
    for tr_name, cell in (("TR_R", "KA"), ("TR_K", "RA")):
        if tr_name in la_by_arm and cell in la_by_arm:
            for r in rows:
                if r["arm"] == tr_name:
                    r["equals_cell"] = cell
                    r["equals_cell_bits"] = bool(torch.equal(la_by_arm[tr_name], la_by_arm[cell]))
    del lR, hR, lpR, lp0, la_by_arm
    return rows


def x_loop(S, spec, ctx, keys, key_dense, pir, plan_step, sep, T, torch, saver, trial_fn, sites, lp_dense, hid_dense, first=FIRST, stop=None):
    G = S.G
    tokens = list(ctx["toksA"])
    cur = ctx["sw"]
    idx = len(tokens)
    last_site = max(sites) if sites else first
    stop = min(len(T) - 1, last_site if stop is None else int(stop))
    lastr = 0
    rows, trial_rows = [], []
    n_replay_bad = 0
    while idx <= stop and tokens[-1] not in S.eos:
        why = ""
        if idx < first:
            sk, gk = "dense", key_dense
        elif idx == first:
            sk, gk = "refresh", keys["refresh"]
            lastr = 0
        else:
            jr = idx - first
            sk, why = plan_step(spec, jr, lastr, cur, idx, sep)
            if sk == "refresh":
                lastr = jr
            gk = keys[sk]
        tgt = int(T[idx])
        site = sites.get(idx) if sites else None

        def plain():
            pir.ensure_graph(G, S.graphs, gk)
            G.tok[0] = cur
            G.step()
            return int(G.tok[0]), G.logits_out[0].detach().float().clone(), OL.read_hid(G)

        if site is not None:
            saver.save()
        tok, ls, h = plain()
        replay = None
        if site is not None:
            ls0, h0 = ls.clone(), h.clone()
            saver.restore()
            info = dict(idx=idx, j=idx - first, kind=sk, site=site, tgt=tgt, cur=int(cur), ls0=ls0, h0=h0, keys=keys, n_before=int(next(iter(G.st.values())).cld[0]))
            trial_rows.extend(trial_fn(info))
            saver.restore()
            tok, ls, h = plain()
            replay = bool(torch.equal(ls, ls0)) and bool(torch.equal(h, h0))
            if not replay:
                n_replay_bad += 1
            del ls0, h0
        if idx >= first:
            lp = torch.log_softmax(ls, 0)
            ref = lp_dense[idx].to(lp.device)
            hr = hid_dense[idx].to(h.device)
            rows.append(dict(idx=idx, kind=sk, why=why, site=site, kl=FL.kl(ref, lp), l2=OL.rel_l2(h, hr), flip=bool(tok != tgt), tok=tok, tgt=tgt, replay_identical=replay))
            del lp
        del ls, h
        tokens.append(tgt)
        cur = tgt
        idx += 1
    return dict(rows=rows, trial_rows=trial_rows, n_replay_bad=n_replay_bad, stop=stop, last_idx=idx - 1)
