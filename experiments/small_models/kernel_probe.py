import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from pinpoint.runners import small_models_core as H

ap = argparse.ArgumentParser(); ap.add_argument("--model-dir", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
from transformers import AutoModelForCausalLM, AutoTokenizer
dev = torch.device("cuda")
tok = AutoTokenizer.from_pretrained(a.model_dir)
H.install_attention()
m = AutoModelForCausalLM.from_pretrained(a.model_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
model = H.Model(m, tok, "nemo")
rs = np.random.RandomState(0)
ids = [tok.bos_token_id] + [int(x) for x in rs.randint(100, 5000, 1023)]
torch.cuda.synchronize(); t0 = time.time()
cache, lg0, P = H.prefill(model, ids)
torch.cuda.synchronize(); tp = time.time() - t0
H.expand_cache(cache, 36)
H.S.reset(); H.S.active = False
worst, hs, times = 0.0, None, []
with torch.no_grad():
    for s in range(24):
        torch.cuda.synchronize(); t1 = time.time()
        h = model.forward(torch.tensor([[ids[s + 5]]], device=dev).expand(36, 1), torch.full((36, 1), P + s, dtype=torch.long, device=dev), cache)
        torch.cuda.synchronize(); times.append(time.time() - t1)
        worst = max(worst, float((h.float() - h[0:1].float()).abs().max()))
        hs = h[0, 0].float().cpu().numpy()
os.makedirs(a.out, exist_ok=True)
np.save(os.path.join(a.out, f"probe_{a.tag}_h.npy"), hs)
json.dump(dict(tag=a.tag, prefill_s=tp, step_s_median=float(np.median(times[4:])), row_invariance=worst), open(os.path.join(a.out, f"probe_{a.tag}.json"), "w"))
print(a.tag, "prefill_s", round(tp, 2), "step_s_median", round(float(np.median(times[4:])), 4), "row_invariance", worst)
