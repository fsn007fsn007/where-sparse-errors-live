import ast
import importlib.util
import os
import site
import sys
import types

_MODS = {}


def _ruler_src():
    """Source tree whose lsa/evaluation/accuracy/grading folder holds the RULER answer scorer (env RULER_SRC)."""
    for p in (os.environ.get("RULER_SRC"), "sources/ruler_src", "./work/ruler_src"):
        if p and os.path.isdir(os.path.join(p, "lsa", "evaluation", "accuracy", "grading")):
            return p
    here = os.path.dirname(os.path.abspath(__file__))
    p = os.path.join(here, "..", "..", "sources", "ruler_src")
    if os.path.isdir(p):
        return p
    raise FileNotFoundError("RULER source tree not found (set RULER_SRC)")


def _shim_lm_eval():
    try:
        import lm_eval.tasks.ruler.common_utils
        return
    except Exception:
        pass
    for k in [k for k in sys.modules if k == "lm_eval" or k.startswith("lm_eval.")]:
        del sys.modules[k]
    base = None
    for p in list(sys.path) + [site.getusersitepackages()]:
        if os.path.isdir(os.path.join(p, "lm_eval", "tasks", "ruler")):
            base = p
            break
    if base is None:
        raise ImportError("lm_eval is not installed (pip install --no-deps lm-eval)")
    for n in ("lm_eval", "lm_eval.tasks", "lm_eval.tasks.ruler"):
        m = types.ModuleType(n)
        m.__path__ = [os.path.join(base, *n.split("."))]
        sys.modules[n] = m


def _load(name, rel):
    if name in _MODS:
        return _MODS[name]
    _shim_lm_eval()
    path = os.path.join(_ruler_src(), "lsa", "evaluation", "accuracy", "grading", rel)
    spec = importlib.util.spec_from_file_location("_ruler_" + name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    _MODS[name] = m
    return m


def ruler_task(task_name):
    return task_name[len("ruler_"):].rsplit("_", 1)[0]


def grade_one(bench, task, reply, target):
    if bench != "ruler32k":
        raise ValueError(f"unknown benchmark {bench!r}")
    refs = ast.literal_eval(target) if isinstance(target, str) else target
    return {"score": _load("ruler", "ruler.py").results_for(ruler_task(task))({"outputs": refs}, [reply])["score"]}
