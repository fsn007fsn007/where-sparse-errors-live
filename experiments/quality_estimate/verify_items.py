import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from pinpoint.tasks import case_plan as C

ap = argparse.ArgumentParser()
ap.add_argument("--items", required=True); ap.add_argument("--manifest", required=True); ap.add_argument("--groups", required=True)
ap.add_argument("--group", required=True); ap.add_argument("--tokenizer", required=True); ap.add_argument("--max-new", type=int, default=512)
ap.add_argument("--lean-cap", type=int, default=526336)
a = ap.parse_args()
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.tokenizer)
man = {f"{c['task']}|{c['doc_id']}": c for c in json.load(open(a.manifest, encoding="utf-8"))["cases"]}
want = json.load(open(a.groups, encoding="utf-8"))["groups"][a.group]
rows = {f"{r['task']}|{r['doc_id']}": r for r in (json.loads(l) for l in open(a.items, encoding="utf-8") if l.strip())}
bad = []
if set(rows) != set(want): bad.append(f"items file keys differ from group {a.group}: {sorted(set(rows) ^ set(want))}")
for k in want:
    r, m = rows.get(k), man.get(k)
    if r is None or m is None: bad.append(f"{k}: missing row or manifest entry"); continue
    sha = C.sha256_text(r["prompt"])
    n = len(tok(C.render_no_think(tok, r["prompt"]), add_special_tokens=False).input_ids)
    ok = sha == m["prompt_sha256"] and n == m["prompt_tokens"] and n <= C.RULER_LEN and n + a.max_new <= a.lean_cap and len(r["reference_items"]) == m["n_items"]
    print(f"[verify] {k}: sha_ok={sha == m['prompt_sha256']} tokens host={n} manifest={m['prompt_tokens']} {'OK' if ok else 'FAIL'}", flush=True)
    if not ok: bad.append(f"{k}: sha {sha == m['prompt_sha256']} tokens host {n} vs manifest {m['prompt_tokens']}")
if bad:
    print("[verify] FAILED:\n  " + "\n  ".join(bad)); sys.exit(1)
print(f"[verify] all {len(want)} cases of {a.group} match the manifest"); sys.exit(0)
