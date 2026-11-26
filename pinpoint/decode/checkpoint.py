"""Model source: the Hugging Face repository id and revision of the 27B model; weights are downloaded with the standard HF_TOKEN environment variable."""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pinpoint.tasks import inputs_common as C

REVISION_FILE = "PINPOINT_REVISION.txt"


def resolve_model_dir(env=None) -> str:
    env = os.environ if env is None else env
    repo = env.get("PINPOINT_CKPT", C.MODEL_REPO)
    if os.path.isdir(repo):
        if not os.path.isfile(os.path.join(repo, "config.json")):
            raise RuntimeError(f"PINPOINT_CKPT folder {repo} has no config.json")
        return repo
    rev = env.get("PINPOINT_CKPT_REV", C.MODEL_REVISION)
    target = env.get("PINPOINT_MODEL_DIR", f"./work/models/qwen38_27b_{rev[:8]}")
    if not os.path.isfile(os.path.join(target, "config.json")):
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=repo, revision=rev, local_dir=target)
    with open(os.path.join(target, REVISION_FILE), "w", encoding="utf-8") as f:
        f.write(rev + "\n")
    return target


def install(mods: dict) -> dict:
    """Point the model loader at the resolved model snapshot."""
    from pinpoint.engine import qwen_probe
    model_dir = resolve_model_dir()
    orig_load_cfg = qwen_probe.load_cfg

    def load_cfg(path=None):
        cfg = orig_load_cfg(path)
        cfg["model"]["path"] = model_dir
        cfg["model"]["revision_file"] = os.path.join(model_dir, REVISION_FILE)
        return cfg

    qwen_probe.load_cfg = load_cfg
    return {"model_dir": model_dir, "revision": os.environ.get("PINPOINT_CKPT_REV", C.MODEL_REVISION)}
