import argparse, importlib, json, os, subprocess, sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ruler-dir", required=True); ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--length", type=int, required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--samples", type=int, default=2); ap.add_argument("--save-dir", required=True)
    ap.add_argument("--tasks", required=True)
    a = ap.parse_args()
    data = os.path.join(a.ruler_dir, "scripts", "data")
    sys.path.insert(0, os.path.join(data, "synthetic")); sys.path.insert(0, data)
    import yaml
    cfg_all = yaml.safe_load(open(os.path.join(a.ruler_dir, "scripts", "synthetic.yaml"), encoding="utf-8"))
    consts = importlib.import_module("constants")
    base = consts.TASKS["niah"]
    res = []
    for name in a.tasks.split(","):
        cfg = cfg_all[name]
        assert cfg["task"] == "niah", name
        tpl = base["template"] + base.get("answer_prefix", "")
        out_dir = os.path.join(a.save_dir, name)
        os.makedirs(out_dir, exist_ok=True)
        cmd = [sys.executable, os.path.join(data, "synthetic", "niah.py"), "--save_dir", a.save_dir, "--save_name", name, "--subset", "validation",
               "--tokenizer_path", a.tokenizer, "--tokenizer_type", "hf", "--max_seq_length", str(a.length),
               "--tokens_to_generate", str(base["tokens_to_generate"]), "--num_samples", str(a.samples), "--random_seed", str(a.seed)]
        for k, v in cfg["args"].items():
            cmd += [f"--{k}", str(v)]
        cmd += ["--template", tpl]
        r = subprocess.run(cmd, cwd=os.path.join(data, "synthetic"), capture_output=True, text=True)
        path = os.path.join(out_dir, "validation.jsonl")
        if r.returncode != 0 or not os.path.isfile(path):
            print(f"[ruler] {name} FAILED rc {r.returncode}\n{r.stderr[-2000:]}"); return 3
        recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        lens = [x["length"] for x in recs]
        print(f"[ruler] {name}: {len(recs)} samples, lengths {lens}, seed {a.seed}, tokens_to_generate {base['tokens_to_generate']}")
        res.append(dict(task=name, seed=a.seed, lengths=lens, n=len(recs)))
        if any(l < a.length - 4096 for l in lens):
            print(f"[ruler] {name}: a sample is shorter than length-4096, stop"); return 4
    json.dump(res, open(os.path.join(a.save_dir, "ruler_gen_summary.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
