import argparse, json, os, sys

GROUPS = ("G1", "G2")
GROUP_RULE = ("replication: 8 predeclared prompts (CASES.md). G1 = 8101, 8401, 8201, 8501; G2 = 8301, 8601, 8701, 8801. "
              "One host per group. Cids are task|doc.")
GROUP_OF = {"8101": "G1", "8401": "G1", "8201": "G1", "8501": "G1", "8301": "G2", "8601": "G2", "8701": "G2", "8801": "G2"}
CKPT_OFFSET = 16


def cmd_split(a):
    rows = [json.loads(l) for l in open(a.items, encoding="utf-8") if l.strip()]
    os.makedirs(a.out_dir, exist_ok=True)
    groups = {g: [] for g in GROUPS}
    for r in rows:
        g = GROUP_OF[str(r["doc_id"])]
        groups[g].append(r)
    for g in GROUPS:
        with open(os.path.join(a.out_dir, f"items_p3_{g}.jsonl"), "w", encoding="utf-8", newline="\n") as f:
            for r in groups[g]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump({"rule": GROUP_RULE, "groups": {g: [f"{r['task']}|{r['doc_id']}" for r in groups[g]] for g in GROUPS}},
              open(a.groups_out, "w", encoding="utf-8"), indent=1)
    print("split ok", {g: len(groups[g]) for g in GROUPS})
    return 0


def cmd_refs(a):
    recs = {}
    for line in open(a.rows, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if "token_ids" not in r or r.get("token_ids") is None:
            continue
        cid = r["case_id"]
        key = {"dense_FA3": "A", "fast_big96_R16": "B"}.get(r.get("arm"))
        if key is None:
            continue
        recs.setdefault(cid, {})[key] = {"token_ids": [int(x) for x in r["token_ids"]], "item_f1": r.get("item_f1"),
                                         "ntok": r.get("ntok"), "answer_text": r.get("answer_text")}
    complete = {c: v for c, v in recs.items() if "A" in v and "B" in v}
    missing = sorted(set(recs) - set(complete))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(complete, f, ensure_ascii=False)
    print(f"refs: {len(complete)} complete cases; incomplete {missing}")
    return 0 if complete else 3


def first_div(A, B):
    n = min(len(A), len(B))
    for i in range(n):
        if A[i] != B[i]:
            return i
    if len(A) != len(B):
        return n
    return None


def cmd_ckpt(a):
    ref = json.load(open(a.ref, encoding="utf-8"))
    flips, swap, summary = {}, {"rule": "replication swap groups (divergent prompts only)", "groups": {a.group: []}}, []
    for cid in sorted(ref):
        A = ref[cid]["A"]["token_ids"]
        B = ref[cid]["B"]["token_ids"]
        f1 = first_div(A, B)
        row = {"case_id": cid, "lenA": len(A), "lenB": len(B), "first_div": f1, "checkpoints": []}
        if f1 is not None and f1 < len(A):
            ck = [f1]
            if f1 + CKPT_OFFSET < len(A):
                ck.append(f1 + CKPT_OFFSET)
            row["checkpoints"] = ck
            flips[cid] = ck
            swap["groups"][a.group].append(cid)
        summary.append(row)
    json.dump(flips, open(a.flips_out, "w", encoding="utf-8"), indent=1)
    json.dump(swap, open(a.swap_groups_out, "w", encoding="utf-8"), indent=1)
    json.dump(summary, open(a.summary_out, "w", encoding="utf-8"), indent=1)
    print(f"ckpt {a.group}: {len(flips)} divergent of {len(ref)} prompts; checkpoints {flips}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split"); s.add_argument("--items", required=True); s.add_argument("--groups-out", required=True); s.add_argument("--out-dir", required=True)
    r = sub.add_parser("refs"); r.add_argument("--rows", required=True); r.add_argument("--out", required=True)
    c = sub.add_parser("ckpt"); c.add_argument("--ref", required=True); c.add_argument("--group", required=True)
    c.add_argument("--flips-out", required=True); c.add_argument("--swap-groups-out", required=True); c.add_argument("--summary-out", required=True)
    a = ap.parse_args(argv)
    return {"split": cmd_split, "refs": cmd_refs, "ckpt": cmd_ckpt}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
