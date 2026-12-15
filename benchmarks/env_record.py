"""Hardware and software revisions for a benchmark run, without importing the detection stack.

Records CPU, memory, GPU, Python and package versions, the bb_hpc checkout revision and
the VCS revisions of installed bb_* packages, and checksums of model files found under
$CONDA_PREFIX/pipeline_models or sys.prefix/pipeline_models. It does not record
environment variables, full package lists or paths beyond the model directory name.
"""
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from .common import PACKAGE_ROOT, now_utc

PACKAGES = ("bb_pipeline", "bb_binary", "bb_tracking", "bb_behavior", "bb_utils", "torch", "ultralytics",
            "xgboost", "numpy", "pandas", "pyarrow")


def _sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:  # noqa: BLE001  a missing tool must not stop the record
        return ""


def git_rev(path):
    rev = _sh(["git", "-C", str(path), "rev-parse", "HEAD"])
    if not rev:
        return ""
    dirty = _sh(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"])
    return rev + ("+dirty" if dirty else "")


def package_info(name):
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return None
    info = {"version": dist.version}
    direct = dist.read_text("direct_url.json")
    if direct:
        vcs = json.loads(direct).get("vcs_info", {})
        if vcs.get("commit_id"):
            info["commit"] = vcs["commit_id"]
    return info


def cpu_model():
    if sys.platform == "darwin":
        return _sh(["sysctl", "-n", "machdep.cpu.brand_string"])
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def mem_gb():
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError, AttributeError):
        return ""


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def record_env():
    env = {"recorded_utc": now_utc().isoformat(), "platform": platform.platform(),
           "python": platform.python_version(), "cpu": cpu_model(), "logical_cpus": os.cpu_count(),
           "mem_gb": mem_gb(),
           "gpu": _sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
           if shutil.which("nvidia-smi") else "",
           "ffmpeg": (_sh(["ffmpeg", "-version"]).splitlines() or [""])[0] if shutil.which("ffmpeg") else "",
           "bb_hpc": git_rev(PACKAGE_ROOT), "packages": {}}
    for name in PACKAGES:
        info = package_info(name)
        if info:
            env["packages"][name] = info
    for name in ("bb_tracking", "pipeline", "bb_binary"):  # source checkouts on PYTHONPATH take precedence
        spec = importlib.util.find_spec(name)
        if spec and spec.origin:
            rev = git_rev(Path(spec.origin).parent)
            if rev:
                env["packages"].setdefault(name, {})["checkout_commit"] = rev
    for prefix in (os.environ.get("CONDA_PREFIX"), sys.prefix):
        models = Path(prefix) / "pipeline_models" if prefix else None
        if models and models.is_dir():
            env["models"] = {p.name: {"bytes": p.stat().st_size, "md5": md5(p)}
                             for p in sorted(models.iterdir()) if p.is_file()}
            break
    return env
