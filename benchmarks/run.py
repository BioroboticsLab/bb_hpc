"""Run one benchmark group: N concurrent worker processes over the staged units.

Each call creates a fresh BENCH/runs/<group_id>/ (an existing one is never reused),
appends one row per unit to BENCH/timings.csv and one row for the group to
BENCH/groups.csv. The group row holds the elapsed time from the first worker start
to the last worker exit, which includes process start-up and model loading; the
summary divides the recorded seconds processed by it.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from .common import PACKAGE_ROOT, UNIT_TYPE, append_rows, host, now_utc, read_csv, read_manifest
from .env_record import record_env
from .worker import assign


class GpuSampler:
    """Samples nvidia-smi once per second, if it exists, into <group>/gpu.csv."""

    def __init__(self, path):
        self.path, self.stop_ev, self.samples = path, threading.Event(), []
        self.exe = shutil.which("nvidia-smi")
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _q(self, args):
        return subprocess.run([self.exe] + args, capture_output=True, text=True, timeout=10).stdout

    def _loop(self):
        while not self.stop_ev.is_set():
            try:
                util, mem = [float(x) for x in self._q(["--query-gpu=utilization.gpu,memory.used",
                             "--format=csv,noheader,nounits"]).splitlines()[0].split(",")[:2]]
                procs = [float(line.split(",")[-1]) for line in self._q(
                    ["--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"]).splitlines()
                    if line.strip()]
                self.samples.append((time.time(), util, mem, max(procs, default=0.0)))
            except Exception:  # noqa: BLE001  monitoring must not stop the benchmark
                pass
            self.stop_ev.wait(1.0)

    def __enter__(self):
        if self.exe:
            self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop_ev.set()
        if self.exe:
            self.thread.join()
            with open(self.path, "w") as fh:
                fh.write("t,util_pct,mem_used_mib,max_process_mib\n")
                fh.writelines(",".join(map(str, s)) + "\n" for s in self.samples)

    def stats(self):
        if not self.samples:
            return dict(gpu_util_mean_pct="", gpu_mem_used_peak_mib="", gpu_mem_per_process_peak_mib="")
        return dict(gpu_util_mean_pct=round(sum(s[1] for s in self.samples) / len(self.samples), 1),
                    gpu_mem_used_peak_mib=max(s[2] for s in self.samples),
                    gpu_mem_per_process_peak_mib=max(s[3] for s in self.samples))


def select_units(units, stage, unit_ids=None, load_groups=None):
    want = UNIT_TYPE[stage]
    if unit_ids:
        unknown = [u for u in unit_ids if u not in units]
        if unknown:
            raise SystemExit(f"unknown unit ids: {unknown}")
        wrong = [u for u in unit_ids if units[u]["unit_type"] != want]
        if wrong:
            raise SystemExit(f"{stage} needs {want} units; not: {wrong}")
        return list(unit_ids)
    out = [u for u, r in units.items() if r["unit_type"] == want and
           (not load_groups or r.get("load_group") in load_groups)]
    if not out:
        raise SystemExit(f"no {want} units in the manifest for {stage}")
    return out


def run_group(bench, stage, device="cpu", units=None, load_groups=None, reps=1, workers=1, cores=None,
              tag="", purpose="timed", settings=None, hour_minutes=None, root=PACKAGE_ROOT):
    """root: the checkout whose src/jobfunctions.py is timed (tests pass a stand-in)."""
    bench = Path(bench).resolve()
    if stage in ("save_detect", "track") and device != "cpu":
        raise SystemExit(f"{stage} has no GPU path; use --device cpu")
    if cores and not hasattr(os, "sched_setaffinity"):
        raise SystemExit("--cores needs CPU pinning (Linux); leave it out on this platform")
    if cores and len(cores) < workers:
        raise SystemExit(f"--cores lists {len(cores)} core(s) for {workers} workers; give one core per worker")
    if not (bench / "manifest.csv").exists():
        raise SystemExit(f"{bench}/manifest.csv not found: run `stage` first")
    manifest = read_manifest(bench / "manifest.csv")
    uids = select_units(manifest, stage, units, load_groups)
    if workers < 1 or reps < 1:
        raise SystemExit("--workers and --reps must be at least 1")
    work = [w for w in assign(uids, reps, workers) if w]

    stamp = now_utc().strftime("%Y%m%dT%H%M%S%fZ")
    group_id = "_".join(x for x in (stage, device, tag or purpose, f"n{len(work)}", stamp) if x)
    gdir = bench / "runs" / group_id
    gdir.mkdir(parents=True, exist_ok=False)
    (gdir / "env.json").write_text(json.dumps(record_env(), indent=2, default=str))

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(PACKAGE_ROOT.parent)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    procs = []
    print(f"group {group_id}: {len(work)} worker(s), {sum(map(len, work))} items, device={device}", flush=True)
    with GpuSampler(gdir / "gpu.csv") as gpu:
        t_start = time.time()
        for i, items in enumerate(work):
            spec = dict(bench=str(bench), root=str(root), group_id=group_id, worker=i,
                        n_workers=len(work), stage=stage, device=device, items=items, tag=tag,
                        purpose=purpose, host=host(), settings=str(Path(settings).resolve()) if settings else None,
                        core=cores[i % len(cores)] if cores else None, hour_minutes=hour_minutes)
            log = open(gdir / f"w{i}.log", "w")
            procs.append((subprocess.Popen([sys.executable, "-u", "-m", "bb_hpc.benchmarks.worker", json.dumps(spec)],
                                           stdout=log, stderr=subprocess.STDOUT, env=env), log))
        rcs = []
        for p, log in procs:
            rcs.append(p.wait())
            log.close()
        t_end = time.time()
    expected = sum(map(len, work))
    recorded = sum(1 for r in read_csv(bench / "timings.csv") if r.get("run_id") == group_id and r.get("kind") == "unit")
    rc = next((c for c in rcs if c), 0)  # a worker killed by a signal has a negative code
    if recorded < expected and not rc:
        rc = 1
    row = dict(group_id=group_id, stage=stage, device=device, purpose=purpose, tag=tag, host=host(),
               n_workers=len(work), reps=reps, units=" ".join(uids), t_start=round(t_start, 3),
               t_end=round(t_end, 3), elapsed_s=round(t_end - t_start, 3),
               worker_rcs=" ".join(map(str, rcs)), rc=rc, units_expected=expected, units_recorded=recorded,
               **gpu.stats())
    append_rows(bench / "groups.csv", [row])
    for i, rc in enumerate(rcs):
        if rc == 3:
            print(f"worker {i}: device check failed (see {gdir}/w{i}.log); nothing was timed", flush=True)
        elif rc < 0:
            print(f"worker {i}: killed by signal {-rc} (e.g. out of memory), see {gdir}/w{i}.log", flush=True)
        elif rc:
            print(f"worker {i}: exit {rc}, see {gdir}/w{i}.log", flush=True)
    if recorded < expected:
        print(f"group {group_id}: only {recorded} of {expected} units have a timing row", flush=True)
    print(f"group {group_id}: {row['elapsed_s']} s, exit codes {rcs}", flush=True)
    return row
