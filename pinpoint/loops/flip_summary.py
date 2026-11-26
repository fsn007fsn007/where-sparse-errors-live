import json, os, re, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "G1", "out", "D")
CASES = ["long_listmv48_524288|7121", "long_listmv48_524288|7117", "long_listmv48_524288|7114", "long_listmv48_524288|7102"]
ROLE = {CASES[0]: "loss 1", CASES[1]: "loss 2", CASES[2]: "control 1", CASES[3]: "control 2"}


def auc(scores, labels):
    n = len(scores)
    pos = sum(1 for l in labels if l)
    neg = n - pos
    if pos == 0 or neg == 0:
        return None
    order = sorted(range(n), key=lambda i: scores[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    rp = sum(ranks[i] for i in range(n) if labels[i])
    return (rp - pos * (pos + 1) / 2.0) / (pos * neg)


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if os.path.isfile(path) else []


def pct(xs, q):
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(q / 100 * (len(s) - 1))))]


def f(x, nd=2):
    return "NA" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def item_pos(strs):
    out, c = [], 0
    for s in strs:
        if re.fullmatch(r"\d", s or ""):
            out.append(f"d{c}")
            c += 1
        elif s is not None and ("," in s or s.strip() == "" or "\n" in s):
            out.append("sep")
            c = 0
        else:
            out.append("x")
    return out


def main():
    rows = jl(os.path.join(OUT, "flip_rows_D.jsonl"))
    steps = jl(os.path.join(OUT, "flip_steps_D.jsonl"))
    stages = jl(os.path.join(OUT, "flip_stages_D.jsonl"))
    ident = jl(os.path.join(OUT, "flip_identity_D.jsonl"))
    errs = [r for r in rows if "error" in r]
    L = []
    P = L.append
    toks = {}
    for cid in CASES:
        p = os.path.join(OUT, "tokens", re.sub(r"[^A-Za-z0-9_-]", "_", cid) + ".json")
        if os.path.isfile(p):
            toks[cid] = json.load(open(p, encoding="utf-8"))
    A = {r["case_id"]: r for r in rows if r.get("tag") == "A" and "error" not in r}
    PS = {(r["case_id"], r["tag"]): r for r in rows if r.get("tag") in ("T", "F", "O") and "error" not in r}
    SF = {cid: [s for s in steps if s["case_id"] == cid and s["tag"] == "F" and s["phase"] == "sparse"] for cid in CASES}
    SW = {cid: [s for s in steps if s["case_id"] == cid and s["tag"] == "F" and s["phase"] == "warm"] for cid in CASES}
    ST = {cid: [s for s in steps if s["case_id"] == cid and s["tag"] == "T"] for cid in CASES}
    SO = {cid: [s for s in steps if s["case_id"] == cid and s["tag"] == "O"] for cid in CASES}
    P("# FLIP generated tables (flip_summary.py)\n")
    if errs:
        P(f"Error rows: {len(errs)} -> " + "; ".join(f"{e.get('case_id')} {e.get('tag')}: {e['error'][:120]}" for e in errs) + "\n")
    P("## 0. Reproduction and consistency checks\n")
    P("| case | role | recorded FA3 tokens | dense FORCED pass: own top-1 == FA3 token | first miss | F1 (forced dense) | PointPref identity max abs diff | forced steps | first forced flip | B first divergence from A (recorded) | flips before B's divergence | T-pass tokens == F-pass tokens |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for cid in CASES:
        a = A.get(cid)
        tk = toks.get(cid, {})
        idr = [x for x in ident if x["case_id"] == cid]
        fl = sorted(s["idx"] for s in SF[cid] if s["flip_tgt"])
        fdB = tk.get("first_div_B_vs_A")
        before = sum(1 for x in fl if fdB is not None and x < fdB)
        tF = [s["tok_sparse"] for s in SF[cid]]
        tT = [s["tok_sparse"] for s in ST[cid]]
        P(f"| {cid} | {ROLE[cid]} | {len(tk.get('T', []))} | {a['n_agree']}/{a['n_steps']} | {f(a['first_disagree_idx'])} | {f(a['item_f1'], 3)} | {f(idr[-1]['logits_max_abs_diff'], 4) if idr else 'NA'} | {len(SF[cid])} | {fl[0] if fl else 'none'} | {f(fdB)} | {before} | {'yes' if tF == tT and tF else ('NA' if not tT else 'NO (%d differ)' % sum(1 for x, y in zip(tF, tT) if x != y))} |" if a else f"| {cid} | {ROLE[cid]} | missing |")
    P("")
    P("## 1. Flip steps on the forced FA3 path (PinDec top-1 != the FA3 token), per case\n")
    summ_flips = {}
    for cid in CASES:
        tk = toks.get(cid, {})
        roles = item_pos(tk.get("T_str", []))
        fl = [s for s in SF[cid] if s["flip_tgt"]]
        summ_flips[cid] = fl
        n = len(SF[cid])
        P(f"### {cid} ({ROLE[cid]}): {len(fl)} flips in {n} sparse steps ({f(100.0 * len(fl) / n if n else None, 1)} %); warm-up (dense on PointPref cache) flips: {sum(1 for s in SW[cid] if s['flip_tgt'])}/{len(SW[cid])}; "
          f"dense-on-the-same-cache top-1 != PinDec top-1 in {sum(1 for s in SF[cid] if s['flip_dc'])} steps\n")
        if fl:
            P("| answer idx | step j | kind | age (steps since refresh) | item position of the FA3 token | FA3 token | PinDec top-1 id | margin sparse | margin dense (own cache) | margin dense (PinDec cache) | rank of FA3 token under PinDec | KL(dense||sparse) own | dense-on-cache agrees with FA3 | cov mean (min over layers of mean) | cov min over heads (min over layers) |")
            P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
            for s in fl:
                role = roles[s["idx"]] if s["idx"] < len(roles) else "?"
                P(f"| {s['idx']} | {s['j']} | {s['kind']} | {s['age']} | {role} | {repr(tk['T_str'][s['idx']]) if tk else '?'} | {s['sp_top'][0]} | {f(s['sp_margin'])} | {f(s.get('do_margin'))} | {f(s['dc_margin'])} | {s['sp_rank_tgt']} | {f(s.get('kl_do_sp'), 3)} | {'yes' if not s['flip_dc'] else 'NO'} | {f(min(s['cov_mean']), 3)} | {f(min(s['cov_min']), 3)} |")
            P("")
            idxs = [s["idx"] for s in fl]
            gaps = [b - a_ for a_, b in zip(idxs[:-1], idxs[1:])]
            runs = 1 + sum(1 for g in gaps if g > 1) if idxs else 0
            first_digit = sum(1 for s in fl if roles[s["idx"]] == "d0" if s["idx"] < len(roles))
            sepn = sum(1 for s in fl if s["idx"] < len(roles) and roles[s["idx"]] == "sep")
            base_d0 = sum(1 for r_ in roles if r_ == "d0") / max(1, len(roles))
            base_sep = sum(1 for r_ in roles if r_ == "sep") / max(1, len(roles))
            P(f"Clustering: flip indices {idxs}; gaps between neighbours {gaps}; runs of consecutive flips {runs}; flips on a separator token {sepn} (base rate of separator tokens {f(100 * base_sep, 1)} %), on the first digit of an item {first_digit} (base rate {f(100 * base_d0, 1)} %); "
              f"flips on a pin step {sum(1 for s in fl if s['kind'] == 'pin')}, on a refresh step {sum(1 for s in fl if s['kind'] == 'refresh')} (refresh steps are {f(100.0 * sum(1 for s in SF[cid] if s['kind'] == 'refresh') / max(1, n), 1)} % of steps); age of the flips {sorted(s['age'] for s in fl)}.\n")
            wr = [s for s in SW[cid] if s["flip_tgt"]]
            if wr:
                P(f"Warm-up flips (dense steps on the PointPref cache): idx {[s['idx'] for s in wr]}.\n")
        else:
            P("No flips on the forced path.\n")
        if tk and SF[cid]:
            cnt = {}
            cf = {}
            for s in SF[cid]:
                r_ = roles[s["idx"]] if s["idx"] < len(roles) else "?"
                cnt[r_] = cnt.get(r_, 0) + 1
                if s["flip_tgt"]:
                    cf[r_] = cf.get(r_, 0) + 1
            P("Steps and flips by item position of the FA3 token: " + ", ".join(f"{k}: {cf.get(k, 0)}/{cnt[k]}" for k in sorted(cnt)) + "\n")
    P("## 2. Oracle corrector (free PinDec run, dense token whenever the dense top-1 on the same cache differs; forced re-selection after each correction)\n")
    P("| case | role | corrections | steps | correction positions (answer idx) | F1 after correction | A (FA3) F1 | PinDec free (B, LQ) F1 | tokens | first token != A | answer == FA3 tokens | forced-pass flips (for comparison) | overlap of idx sets |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    bF1 = {"long_listmv48_524288|7121": 0.452, "long_listmv48_524288|7117": 0.588, "long_listmv48_524288|7114": 0.897, "long_listmv48_524288|7102": 0.945}
    for cid in CASES:
        o = PS.get((cid, "O"))
        if not o:
            P(f"| {cid} | {ROLE[cid]} | missing |")
            continue
        ov = [x["idx"] for x in o["overrides"]]
        fl = sorted(s["idx"] for s in summ_flips[cid])
        P(f"| {cid} | {ROLE[cid]} | {o['n_override']} | {o['n_steps']} | {ov} | {f(o['item_f1'], 3)} | {f(A[cid]['item_f1'], 3)} | {bF1[cid]} | {o['ntok']} | {f(o['first_div_vs_dense'])} | {'yes' if o['token_ids'] == toks[cid]['T'] else 'no'} | {len(fl)} {fl} | {len(set(ov) & set(fl))} |")
    P("")
    for cid in CASES:
        o = PS.get((cid, "O"))
        if not o or not o["overrides"]:
            continue
        P(f"### {cid} oracle corrections\n")
        P("| idx | step j | kind | age | sparse tok | dense tok | margin sparse | margin dense |")
        P("|---|---|---|---|---|---|---|---|")
        for x in o["overrides"]:
            P(f"| {x['idx']} | {x['j']} | {x['kind']} | {x['age']} | {x['tok_sparse']} | {x['tok_dense']} | {f(x['sp_margin'])} | {f(x['dc_margin'])} |")
        P("")
    P("## 3. Predictors of a flip (AUC from the forced pass; positive = flip step; score direction chosen so that larger = more flip-like)\n")

    def feats(s):
        cm, cn, cp = s["cov_mean"], s["cov_min"], s["cov_p10"]
        return {
            "sparse margin (low)": -s["sp_margin"],
            "sparse top-1 prob (low)": -s["sp_ptop"],
            "sparse entropy (high)": s["sp_ent"],
            "refresh age (old)": float(s["age"]),
            "is a refresh step": 1.0 if s["kind"] == "refresh" else 0.0,
            "coverage mean over layers+heads (low)": -mean(cm),
            "coverage, worst layer mean (low)": -min(cm),
            "coverage, worst head of worst layer (low)": -min(cn),
            "coverage, mean over layers of worst head (low)": -mean(cn),
            "coverage, mean over layers of p10 head (low)": -mean(cp),
            "coverage drop since the last refresh (mean cov)": None,
            "next token is a first digit (prev token is a separator)": None,
            "next token is a separator (prev is the 7th digit)": None,
            "[not cheap] dense margin on the PinDec cache (low)": -s["dc_margin"],
            "[not cheap] KL(dense||sparse) on the PinDec cache": s["kl_dc_sp"],
        }

    pooled = {}
    per = {cid: {} for cid in CASES}
    labels_all = []
    for cid in CASES:
        seq = SF[cid]
        roles = item_pos(toks.get(cid, {}).get("T_str", []))
        cm_at_refresh = None
        for s in seq:
            cmean = mean(s["cov_mean"])
            if s["kind"] == "refresh":
                cm_at_refresh = cmean
            ft = feats(s)
            ft["coverage drop since the last refresh (mean cov)"] = (cm_at_refresh - cmean) if cm_at_refresh is not None else 0.0
            prev = roles[s["idx"] - 1] if 0 < s["idx"] <= len(roles) else "?"
            ft["next token is a first digit (prev token is a separator)"] = 1.0 if prev == "sep" else 0.0
            ft["next token is a separator (prev is the 7th digit)"] = 1.0 if prev == "d6" else 0.0
            lab = 1 if s["flip_tgt"] else 0
            for k, v in ft.items():
                pooled.setdefault(k, []).append(v)
                per[cid].setdefault(k, []).append(v)
            labels_all.append(lab)
            per[cid].setdefault("_lab", []).append(lab)
    npos = sum(labels_all)
    P(f"Pooled over the 4 cases: {len(labels_all)} sparse steps, {npos} flips.\n")
    heads = ["signal", "pooled AUC"] + [f"{ROLE[c]} AUC ({sum(per[c].get('_lab', []))} flips)" for c in CASES]
    P("| " + " | ".join(heads) + " |")
    P("|" + "---|" * len(heads))
    for k in pooled:
        cells = [k, f(auc(pooled[k], labels_all), 3)]
        for c in CASES:
            labc = per[c].get("_lab", [])
            cells.append(f(auc(per[c][k], labc), 3) if per[c].get(k) else "NA")
        P("| " + " | ".join(cells) + " |")
    P("")
    cheap = {k: v for k, v in pooled.items() if not k.startswith("[not cheap]")}
    ranked = sorted(((auc(v, labels_all) or 0.0, k) for k, v in cheap.items()), reverse=True)
    P("Best cheap signals by pooled AUC: " + "; ".join(f"{k} {a_:.3f}" for a_, k in ranked[:4]) + "\n")
    P("Trigger operating points (a step is corrected densely when the signal is among the top share of steps; recall = flips caught):\n")
    P("| signal | trigger share of steps | steps triggered | flips caught | recall |")
    P("|---|---|---|---|---|")
    for k in ["sparse margin (low)", ranked[0][1] if ranked else "sparse margin (low)"] + (["[not cheap] dense margin on the PinDec cache (low)"]):
        v = pooled[k]
        order = sorted(range(len(v)), key=lambda i: -v[i])
        for share in (0.02, 0.05, 0.10, 0.20, 0.30):
            m = max(1, int(round(share * len(v))))
            caught = sum(labels_all[i] for i in order[:m])
            P(f"| {k} | {int(share * 100)} % | {m} | {caught}/{npos} | {f(caught / npos if npos else None, 2)} |")
    P("")
    P("Sparse-margin thresholds (absolute): ")
    P("")
    P("| margin threshold | steps below | share of steps | flips below | recall |")
    P("|---|---|---|---|---|")
    sm = [-x for x in pooled["sparse margin (low)"]]
    for thr in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0):
        below = [i for i, m_ in enumerate(sm) if m_ < thr]
        caught = sum(labels_all[i] for i in below)
        P(f"| {thr} | {len(below)} | {f(100.0 * len(below) / max(1, len(sm)), 1)} % | {caught}/{npos} | {f(caught / npos if npos else None, 2)} |")
    P("")
    P("Coverage (share of exact attention mass on the pinned set), mean over heads, by layer, flip steps vs other steps (pooled):\n")
    nl = len(SF[CASES[0]][0]["cov_mean"]) if SF[CASES[0]] else 0
    P("| layer slot | other steps mean | flip steps mean | other steps worst head (p5 of per-step min) | flip steps worst head (mean of per-step min) |")
    P("|---|---|---|---|---|")
    allS = [s for c in CASES for s in SF[c]]
    for li in range(nl):
        o = [s["cov_mean"][li] for s in allS if not s["flip_tgt"]]
        fl_ = [s["cov_mean"][li] for s in allS if s["flip_tgt"]]
        omin = [s["cov_min"][li] for s in allS if not s["flip_tgt"]]
        fmin = [s["cov_min"][li] for s in allS if s["flip_tgt"]]
        P(f"| {li} | {f(mean(o), 3)} | {f(mean(fl_), 3) if fl_ else 'NA'} | {f(pct(omin, 5), 3)} | {f(mean(fmin), 3) if fmin else 'NA'} |")
    P("")
    over = sum(1 for s in allS for x in s["cov_max"] if x > 1.001)
    P(f"Coverage above 1.001 (duplicate pack keys, bf16 rounding): {over} layer-steps of {len(allS) * nl}.\n")
    P("## 4. Timing\n")
    P("| case | exact prefill s | PointPref prefill s | dense own-cache step p50 ms | PinDec pin p50 ms | PinDec refresh mean ms | PinDec plain total decode s (timing pass) | dense-on-PinDec-cache step p50 ms | save+restore ms/step | forced-pass sparse step p50 ms (after dense step) | oracle: sparse s | oracle: dense s |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|")
    T_ = {}
    for cid in CASES:
        a = A.get(cid)
        st_e = [s for s in stages if s["case_id"] == cid and s["kind"] == "exact"]
        st_p = [s for s in stages if s["case_id"] == cid and s["kind"] == "pointpref_v3"]
        tpin = [s["ev_sparse_ms"] for s in ST[cid] if s["kind"] == "pin"]
        tref = [s["ev_sparse_ms"] for s in ST[cid] if s["kind"] == "refresh"]
        fd = [s["ev_dense_ms"] for s in SF[cid]]
        sr = [s["save_ms"] + s["restore_ms"] for s in SF[cid]]
        fs = [s["ev_sparse_ms"] for s in SF[cid] if s["kind"] == "pin"]
        o = PS.get((cid, "O"))
        osp = sum(s["ev_sparse_ms"] for s in SO[cid]) / 1e3
        ode = sum(s["ev_dense_ms"] for s in SO[cid]) / 1e3
        T_[cid] = dict(dense_own=pct(a["dense_step_ms"], 50) if a else None, pin=pct(tpin, 50), ref=mean(tref), tot=sum(s["ev_sparse_ms"] for s in ST[cid]) / 1e3,
                       dense_cache=pct(fd, 50), saverest=mean(sr), tref=tref, tpin=tpin)
        P(f"| {cid} | {f(st_e[-1]['prefill_into_ms'] / 1e3 if st_e else None, 1)} | {f(st_p[-1]['prefill_into_ms'] / 1e3 if st_p else None, 1)} | {f(T_[cid]['dense_own'])} | {f(T_[cid]['pin'])} | {f(T_[cid]['ref'])} | {f(T_[cid]['tot'], 2)} | {f(T_[cid]['dense_cache'])} | {f(T_[cid]['saverest'])} | {f(pct(fs, 50))} | {f(osp, 2)} | {f(ode, 2)} |")
    P("")
    P("Ideal targeted corrector cost (PinDec plain steps from the timing pass + one dense step on the same cache + a save/restore of the state for each correction + one extra refresh-vs-pin step for the forced re-selection; the per-step trigger is assumed free):\n")
    P("| case | corrections used | PinDec plain decode s | dense decode s (FA3, own cache, forced steps) | + corrections x (dense step + save/restore + reselect extra) s | ideal corrector decode s | vs PinDec plain | vs dense FA3 |")
    P("|---|---|---|---|---|---|---|---|")
    for cid in CASES:
        t = T_[cid]
        a = A.get(cid)
        if t["pin"] is None or not a:
            continue
        dense_total = sum(a["dense_step_ms"]) / 1e3
        extra_re = max(0.0, (t["ref"] or t["pin"]) - t["pin"])
        for label, n in (("forced-path flips", len(summ_flips[cid])), ("oracle corrections", PS.get((cid, "O"), {}).get("n_override", 0))):
            add = n * ((t["dense_cache"] or 0) + (t["saverest"] or 0) + extra_re) / 1e3
            ideal = t["tot"] + add
            P(f"| {cid} ({label}) | {n} | {f(t['tot'], 2)} | {f(dense_total, 2)} | {f(add, 3)} | {f(ideal, 2)} | {f(ideal / t['tot'], 3)}x | {f(ideal / dense_total, 3)}x |")
    P("")
    P("Per-token view (ms/token over the forced steps): PinDec plain = timing pass; dense = FA3 own-cache forced pass; the trigger cost of a real corrector is not included.\n")
    P("| case | PinDec plain ms/token | FA3 dense ms/token | ideal corrector (forced flips) ms/token |")
    P("|---|---|---|---|")
    for cid in CASES:
        t = T_[cid]
        a = A.get(cid)
        if not a or t["pin"] is None:
            continue
        n_steps = max(1, len(ST[cid]))
        extra_re = max(0.0, (t["ref"] or t["pin"]) - t["pin"])
        ideal = (sum(s["ev_sparse_ms"] for s in ST[cid]) + len(summ_flips[cid]) * ((t["dense_cache"] or 0) + (t["saverest"] or 0) + extra_re)) / n_steps
        P(f"| {cid} | {f(sum(s['ev_sparse_ms'] for s in ST[cid]) / n_steps)} | {f(sum(a['dense_step_ms']) / max(1, len(a['dense_step_ms'])))} | {f(ideal)} |")
    P("")
    P("## 5. Step-level attention error or cache drift? (forced pass, per case)\n")
    P("Three logit sets at every forced step: PinDec step (sp), dense FA3 on the SAME PinDec cache (dc), dense FA3 on its own exact cache (do, the FA3 reference). "
      "KL(do||sp) is the flip-relevant distance; KL(do||dc) is what is already wrong in the cache (prompt cache of the PointPref prefill and the K/V that earlier sparse steps wrote for the generated tokens); "
      "KL(dc||sp) is what the sparse attention of THIS step adds on top of that cache.\n")
    P("| case | steps | steps where dense-on-PinDec-cache top-1 != FA3 token | steps where PinDec top-1 != FA3 token | steps where PinDec top-1 != dense-on-cache top-1 | mean KL(do||sp) | mean KL(do||dc) | mean KL(dc||sp) | warm-up (dense on PointPref cache, 12 steps) mean KL(do||dense) | KL(do||dc) first / middle / last third of the answer | KL(dc||sp) first / middle / last third |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    for cid in CASES:
        S_ = SF[cid]
        if not S_:
            continue
        n = len(S_)
        dcw = sum(1 for s in S_ if s["dc_top"][0] != s["tgt"])
        spw = sum(1 for s in S_ if s["flip_tgt"])
        dif = sum(1 for s in S_ if s["flip_dc"])
        a1 = mean([s["kl_do_sp"] for s in S_ if "kl_do_sp" in s])
        a2 = mean([s["kl_do_dc"] for s in S_ if "kl_do_dc" in s])
        a3 = mean([s["kl_dc_sp"] for s in S_])
        w = [s["kl_do_sp"] for s in SW[cid] if "kl_do_sp" in s]
        th = [S_[: n // 3], S_[n // 3: 2 * n // 3], S_[2 * n // 3:]]
        t2 = " / ".join(f(mean([s["kl_do_dc"] for s in x if "kl_do_dc" in s]), 3) for x in th)
        t3 = " / ".join(f(mean([s["kl_dc_sp"] for s in x]), 3) for x in th)
        P(f"| {cid} ({ROLE[cid]}) | {n} | {dcw} | {spw} | {dif} | {f(a1, 3)} | {f(a2, 3)} | {f(a3, 3)} | {f(mean(w), 4) if w else 'NA'} | {t2} | {t3} |")
    P("")
    txt = "\n".join(L)
    open(os.path.join(ROOT, "flip_tables.md"), "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
