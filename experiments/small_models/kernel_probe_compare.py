import json, sys
import numpy as np
d = sys.argv[1]
f = json.load(open(f"{d}/probe_fallback.json")); k = json.load(open(f"{d}/probe_kernels.json"))
hf = np.load(f"{d}/probe_fallback_h.npy"); hk = np.load(f"{d}/probe_kernels_h.npy")
rel = float(np.linalg.norm(hf - hk) / np.linalg.norm(hf))
speed = f["step_s_median"] / k["step_s_median"]
ok = speed >= 1.4 and k["row_invariance"] == 0.0 and rel < 0.05
print(json.dumps(dict(speedup_step=speed, prefill_fallback=f["prefill_s"], prefill_kernels=k["prefill_s"], rel_l2=rel, row_inv_kernels=k["row_invariance"], row_inv_fallback=f["row_invariance"])))
print("KERNELS_OK=1" if ok else "KERNELS_OK=0")
