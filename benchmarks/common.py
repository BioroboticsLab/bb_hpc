"""Shared helpers for the processing benchmarks: settings, manifests and CSV files.

Standard library only, so staging and summaries run without the detection stack.

A benchmark directory (BENCH) holds everything one benchmark writes:

    BENCH/inputs/...          local copies of the inputs (``stage``)
    BENCH/manifest.csv        the input manifest with staged paths and sizes
    BENCH/hour_files.csv      the bb_binary files staged for each camera-hour
    BENCH/runs/<group_id>/    one fresh directory per ``run`` call; never reused
    BENCH/timings.csv         one row per timed unit, warm-up, batch or failure
    BENCH/groups.csv          one row per ``run`` call (concurrent worker group)
    BENCH/validation.csv      output checks (``validate``)
    BENCH/runs/<group_id>/env.json   hardware and software revisions of that run
"""
import csv
import fcntl
import json
import socket
from datetime import datetime, timedelta, timezone
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent  # the bb_hpc checkout
STAGES = ("detect", "save_detect", "track", "rpi")
UNIT_TYPE = {"detect": "hive_video", "save_detect": "camera_hour", "track": "camera_hour", "rpi": "pi_clip"}
PURPOSES = ("timed", "pilot", "probe")

# Settings used when a key is missing from the settings file. These are generic:
# one thread per worker and the production worker parameters of bb_hpc's
# settings.example.py. Site-specific values belong in the settings file.
DEFAULT_SETTINGS = {
    "thread_env": {
        "detect": {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                   "TF_NUM_INTRAOP_THREADS": "1", "TF_NUM_INTEROP_THREADS": "1"},
        "save_detect": {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        "track": {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        "rpi": {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    },
    "detect": {"timestamp_format": "basler", "video_file_type": "basler", "num_threads": 1},
    "rpi": {"clahe": True, "tag_pixel_diameter": 60.0, "fps": 10, "confidence_filter": 0.001,
            "polo": {"confidence_threshold": 0.5, "imgsz": 640, "nms_radius": 30}},
    "hour_minutes": 60,
    "workload": {},
}


def now_utc():
    return datetime.now(timezone.utc)


def host():
    return socket.gethostname()


def load_settings(path=None):
    """Settings file (JSON) merged one level deep over DEFAULT_SETTINGS."""
    s = json.loads(json.dumps(DEFAULT_SETTINGS))
    if path:
        user = json.loads(Path(path).read_text())
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(s.get(k), dict):
                s[k] = {**s[k], **v}
            else:
                s[k] = v
    return s


def read_csv(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path, rows, fields=None):
    fields = fields or _fields(rows)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _fields(rows):
    out = []
    for r in rows:
        out += [k for k in r if k not in out]
    return out


def append_rows(path, rows):
    """Append dict rows to a CSV; widens the header if new keys appear.

    Holds an exclusive lock on <path>.lock, so concurrent workers can append."""
    if not rows:
        return
    path = Path(path)
    with open(str(path) + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = read_csv(path)
        header = []
        if path.exists() and path.stat().st_size:
            with open(path, newline="") as fh:
                header = next(csv.reader(fh))
        fields = header + [k for k in _fields(rows) if k not in header]
        if fields != header:
            write_csv(path, old + list(rows), fields)
        else:
            with open(path, "a", newline="") as fh:
                csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore").writerows(rows)


def read_manifest(path):
    rows = read_csv(path)
    if not rows:
        raise SystemExit(f"empty or missing manifest: {path}")
    ids = [r["unit_id"] for r in rows]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise SystemExit(f"duplicate unit_id in {path}: {dup}")
    return {r["unit_id"]: r for r in rows}


def hour_window(unit, minutes=60):
    """(from_dt, to_dt) in UTC for a camera-hour unit (``utc_start`` = start of the hour)."""
    start = datetime.fromisoformat(unit["utc_start"].replace("Z", "+00:00"))
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    start = start.astimezone(timezone.utc)
    return start, start + timedelta(minutes=minutes)


def fnum(x, default=float("nan")):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default
