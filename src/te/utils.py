from __future__ import annotations

import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import yaml

PACKAGES = ["numpy", "pandas", "scikit-learn", "catboost", "matplotlib", "seaborn", "pytest", "PyYAML"]


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path) -> dict:
    """Load YAML; a ``base_config`` key (path relative to this file) is loaded first and
    deep-merged underneath, so new experiment configs can extend frozen ones without editing them."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base = cfg.pop("base_config", None)
    if base:
        cfg = _deep_merge(load_config(Path(path).parent / base), cfg)
    return cfg


def _sysctl(key: str):
    import subprocess
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=5).stdout.strip() or None
    except Exception:
        return None


def hardware_info() -> dict:
    import os
    mem = _sysctl("hw.memsize")
    return {"cpu": _sysctl("machdep.cpu.brand_string") or platform.processor(),
            "logical_cpus": os.cpu_count(),
            "ram_gb": round(int(mem) / 2**30, 1) if mem and mem.isdigit() else None,
            "gpu_used": False}


def peak_rss_mb() -> float:
    """Peak resident memory of this process so far (macOS reports bytes, Linux KiB)."""
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / 2**20 if sys.platform == "darwin" else r / 2**10, 1)


def env_info() -> dict:
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "packages": {p: version(p) for p in PACKAGES}, "hardware": hardware_info()}


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def write_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_default)


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")
