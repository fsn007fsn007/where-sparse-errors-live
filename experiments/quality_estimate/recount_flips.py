import json, os, re
ROOT = os.environ.get("PINPOINT_ROOT", ".")
BASE = os.path.join(ROOT, "flip", "G1", "out", "D")
CASES = ["long_listmv48_524288|7121", "long_listmv48_524288|7117", "long_listmv48_524288|7114"]
FN = lambda c: c.replace("|", "_")

steps = [json.loads(l) for l in open(os.path.join(BASE, "flip_steps_D.jsonl"), encoding="utf-8") if l.strip()]

def is_digit_id(i):
    return 15 <= i <= 24

def is_sep_str(s):
    return s is not None and ("," in s or s.strip() == "" or "\n" in s)

def roles_by_id(ids):
    out, c = [], 0
    for i in ids:
        if is_digit_id(i):
            out.append("d%d" % c); c += 1
        elif i in (11, 220, 271, 198):
            out.append("sep"); c = 0
        else:
            out.append("x")
    return out

def roles_by_str(strs):
    out, c = [], 0
    for s in strs:
        if re.fullmatch(r"\d", s or ""):
            out.append("d%d" % c); c += 1
        elif is_sep_str(s):
            out.append("sep"); c = 0
        else:
            out.append("x")
    return out

grand = dict(flips=0, first=0, first_summary_method=0, stored_mismatch=0, deriv_mismatch=0)
per = {}
report = []
for cid in CASES:
    tk = json.load(open(os.path.join(BASE, "tokens", FN(cid) + ".json"), encoding="utf-8"))
    T, S = tk["T"], tk["T_str"]
    bad_digit = [i for i, (t, s) in enumerate(zip(T, S)) if is_digit_id(t) != bool(re.fullmatch(r"\d", s or ""))]
    rid, rstr = roles_by_id(T), roles_by_str(S)
    role_mismatch = [i for i in range(len(T)) if rid[i] != rstr[i]]
    sf = [s for s in steps if s["case_id"] == cid and s["tag"] == "F" and s["phase"] == "sparse"]
    flips = []
    stored_mis = deriv_mis = 0
    for s in sf:
        top = json.loads(s["sp_top"])[0] if isinstance(s["sp_top"], str) else s["sp_top"][0]
        tgt = int(s["tgt"])
        derived = (top != tgt)
        stored = bool(s["flip_tgt"]) if not isinstance(s["flip_tgt"], str) else (s["flip_tgt"] == "True")
        if derived != stored:
            stored_mis += 1
        if stored:
            flips.append(s)
    n_first = n_first_str = 0
    cls = {}
    for s in flips:
        i = int(s["idx"])
        r = rid[i]
        cls[r] = cls.get(r, 0) + 1
        if r == "d0":
            n_first += 1
        if rstr[i] == "d0":
            n_first_str += 1
    per[cid] = dict(n_sparse_forced_steps=len(sf), flips=len(flips), first_digit_id=n_first,
                    first_digit_str_method=n_first_str, role_counts=cls,
                    tokens_T=len(T), digit_class_vs_str_mismatch=len(bad_digit),
                    role_id_vs_str_mismatch=len(role_mismatch), stored_flip_vs_derived_mismatch=stored_mis)
    grand["flips"] += len(flips); grand["first"] += n_first; grand["first_summary_method"] += n_first_str
    grand["stored_mismatch"] += stored_mis
    print(cid, per[cid])
    for s in flips:
        i = int(s["idx"])
        report.append((cid, i, s["j"], s["kind"], s["age"], T[i], S[i], rid[i]))

print("TOTAL", grand)
print("share first digit = %.1f%% (%d/%d)" % (100.0 * grand["first"] / grand["flips"], grand["first"], grand["flips"]))
out = os.path.join(ROOT, "paper", "e2_recount_flips.tsv")
with open(out, "w", encoding="utf-8") as fh:
    fh.write("case_id\tanswer_idx\tstep_j\tkind\tage\tfa3_token_id\tfa3_token_str\trole\n")
    for r in report:
        fh.write("\t".join(str(x) for x in r) + "\n")
with open(os.path.join(ROOT, "paper", "p0_e2_summary.json"), "w", encoding="utf-8") as fh:
    json.dump(dict(per_case=per, total=grand), fh, indent=2)
