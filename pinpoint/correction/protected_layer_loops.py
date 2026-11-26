"""Variant that keeps selected full-attention layers dense while the others run the corrected PinDec step."""
from __future__ import annotations

CONTROL = "CorrTriton"
ARM_DENSE_COUNT = {"CorrTriton": 0, "S2": 2}
ARM_ORDER = ["CorrTriton", "S2"]


def dense_layers(arm, ids):
    s = sorted(ids)
    k = ARM_DENSE_COUNT[arm]
    if k > len(s):
        raise ValueError(f"arm {arm} needs {k} full-attention layers, session has {len(s)}")
    return s[:k]


def graph_keys_of(arm):
    return {"pin": f"protect_{arm}_pin", "refresh": f"protect_{arm}_ref"}


def protect_plan(cases, arms=ARM_ORDER):
    return [("A", f"{t}|{d}", list(arms)) for t, d in cases]


if __name__ == "__main__":
    import json, sys
    ids = list(range(3, 64, 4))
    print(json.dumps(dict(arms={a: dense_layers(a, ids) for a in ARM_ORDER}), indent=1))
    sys.exit(0)
