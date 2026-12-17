"""Reproducibility helpers: seeds, versions, code revision, hashes (section 2.6:
a run record keeps the seed and split indices, scaling statistics, model
configuration with weights hash, T_c and threshold, software versions,
per-sample predictions, residuals and latency traces)."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_revision(path: Optional[str] = None) -> Dict[str, Any]:
    cwd = path or str(Path(__file__).resolve().parents[3])
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:  # pragma: no cover
            return ""
    # dirty: tracked files differ from the commit (until 13.10.2026 20:30 untracked files, e.g. new
    # results, counted as well); untracked_files: files git does not track and does not ignore
    return dict(commit=run("rev-parse", "HEAD"), dirty=bool(run("status", "--porcelain", "--untracked-files=no")),
                untracked_files=bool(run("ls-files", "--others", "--exclude-standard")))


def environment() -> Dict[str, Any]:
    env = dict(python=platform.python_version(), platform=platform.platform(), processor=platform.processor(),
               cpu_count=os.cpu_count())
    for mod in ("numpy", "torch", "sklearn", "pandas", "networkx", "matplotlib"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:  # pragma: no cover
            env[mod] = None
    try:
        import torch
        env["torch_threads"] = torch.get_num_threads()
        env["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # pragma: no cover
        pass
    return env


def write_json(path: str, obj: Any) -> None:
    """JSON file written atomically (temporary file + rename): parallel trainings of one data set write
    the same common files, and a reader must never see a half-written one."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, default=_default))


def atomic_write_text(path: str, text: str) -> None:
    import os
    tmp = "%s.tmp%d" % (path, os.getpid())
    Path(tmp).write_text(text)
    os.replace(tmp, path)


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
