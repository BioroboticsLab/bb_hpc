"""One benchmark worker process: time the bb_hpc production worker functions on staged inputs.

Started by ``python -m bb_hpc.benchmarks run``, one process per worker, with a JSON spec:

    python -m bb_hpc.benchmarks.worker '<json spec>'

Timer boundaries (wall time with time.perf_counter, CPU time from getrusage of the
process and its children, e.g. ffmpeg):

  detect       one call of job_for_process_videos for one video, from the call to its
               return (the .bbb is closed). As in production, every call builds the
               detection pipeline again, so model loading is inside the time; it is also
               reported separately as model_build_s.
  save_detect  one call of job_for_save_detect_chunk for one camera-hour (parquet written).
  track        one call of job_for_tracking_chunk for one camera-hour (dill written).
  rpi          one call of job_for_process_rpi_videos per set of clips, as in a production
               chunk (kind=batch). A copy of the first clip goes first and absorbs model
               load and CUDA start-up (kind=warmup); each clip is then timed around
               bb_behavior.tracking.detect_markers_in_video (kind=unit). The parquet
               write after detection is outside the per-clip time.

Inputs are local copies (``stage``), so reading shared storage is not timed.
"""
import json
import os
import resource
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path


class DeviceError(RuntimeError):
    pass


def check_device(device, cuda_available):
    """Refuse to time on a device other than the requested one."""
    if device == "cuda" and not cuda_available:
        raise DeviceError("--device cuda was requested, but torch sees no usable CUDA device on this machine")
    if device == "cpu" and cuda_available:
        raise DeviceError("--device cpu was requested, but torch still sees a CUDA device")


def rusage():
    s, c = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    scale = 1 if sys.platform == "darwin" else 1024  # ru_maxrss: bytes on macOS, KiB on Linux
    return (s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime,
            max(s.ru_maxrss, c.ru_maxrss) * scale / 2**20)


def timed(fn):
    c0, _ = rusage()
    t0 = time.perf_counter()
    err, ok = "", True
    try:
        if fn() is False:
            ok = False
    except SystemExit as e:  # the production workers sys.exit(1) on failure
        ok, err = e.code in (0, None), f"SystemExit({e.code})"
    except Exception as e:  # noqa: BLE001  a failed unit is recorded, not fatal
        ok, err = False, f"{type(e).__name__}: {e}"
        traceback.print_exc()
    wall = time.perf_counter() - t0
    c1, rss = rusage()
    return dict(wall_s=round(wall, 3), cpu_s=round(c1 - c0, 3), maxrss_mb=round(rss, 1),
                success=int(ok), error=err[:300])


def rotate(seq, k):
    k = k % len(seq) if seq else 0
    return list(seq[k:]) + list(seq[:k])


def assign(units, reps, workers):
    """Work items (unit_id, rep) for each worker.

    Repetition k processes the units rotated by k-1, so each repetition starts on a
    different unit. Items are dealt round-robin, so with N workers and N repetitions,
    and a number of units that is a multiple of N, each worker sees every unit once;
    with one repetition the units are split across workers."""
    items = [(u, k) for k in range(1, reps + 1) for u in rotate(units, k - 1)]
    return [items[i::workers] for i in range(workers)]


def setup_process(spec, settings):
    """Environment, CPU pinning and device check; must run before torch/numpy are imported."""
    for k, v in settings["thread_env"].get(spec["stage"], {}).items():
        os.environ[k] = str(v)
    if spec["device"] == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if (Path(sys.prefix) / "pipeline_models").is_dir():
        os.environ["CONDA_PREFIX"] = sys.prefix  # bb_tracking finds its models via CONDA_PREFIX
    if spec.get("core") not in (None, ""):
        if not hasattr(os, "sched_setaffinity"):
            raise DeviceError("--cores needs os.sched_setaffinity (Linux); leave it out on this platform")
        os.sched_setaffinity(0, {int(spec["core"])})


def device_info(spec):
    try:
        import torch
    except ImportError:
        torch = None
    cuda = bool(torch and torch.cuda.is_available())
    check_device(spec["device"], cuda)
    aff = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    return torch, dict(core=spec.get("core", ""), affinity=",".join(map(str, aff)) or "unpinned",
                       torch_threads=torch.get_num_threads() if torch else "",
                       gpu_name=torch.cuda.get_device_name(0) if cuda else "")


def load_jobfunctions(root):
    """bb_hpc/src/jobfunctions.py loaded from its file (it is self-contained by design)."""
    import importlib.util
    p = Path(root) / "src" / "jobfunctions.py"
    spec = importlib.util.spec_from_file_location("bench_jobfunctions", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Worker:
    def __init__(self, spec, settings, units, jf, torch, info):
        self.spec, self.settings, self.units, self.jf, self.torch, self.info = spec, settings, units, jf, torch, info
        self.bench = Path(spec["bench"])
        self.dir = self.bench / "runs" / spec["group_id"] / f"w{spec['worker']}"
        self.dir.mkdir(parents=True, exist_ok=False)
        self.cuda = spec["device"] == "cuda"

    def rel(self, p):
        return str(Path(p).relative_to(self.bench)) if p else ""

    def row(self, uid, rep, kind):
        u = self.units.get(uid, {})
        s = self.spec
        return dict(run_id=s["group_id"], started_utc=_utc(), finished_utc="", host=s["host"],
                    stage=s["stage"], device=s["device"], rep=rep, purpose=s["purpose"], tag=s["tag"],
                    worker=s["worker"], n_workers=s["n_workers"], unit_id=uid, kind=kind,
                    load_group=u.get("load_group", ""), cam_type=u.get("cam_type", ""),
                    camera=u.get("camera", ""), model=u.get("model", ""),
                    tot_per_frame=u.get("tot_per_frame", ""), tagged_per_frame=u.get("tagged_per_frame", ""),
                    **self.info)

    def reset_gpu(self):
        if self.cuda:
            self.torch.cuda.reset_peak_memory_stats()

    def gpu_peak(self):
        return round(self.torch.cuda.max_memory_allocated() / 2**20, 1) if self.cuda else ""

    def emit(self, rows):
        from .common import append_rows
        for r in rows:
            r["finished_utc"] = r["finished_utc"] or _utc()
            print(f"[{r['stage']}] {r['unit_id']} rep{r['rep']} {r['kind']} {r.get('wall_s')} s "
                  f"ok={r.get('success')}", flush=True)
        append_rows(self.bench / "timings.csv", rows)

    # ---------------------------------------------------------------- detect
    def detect(self, items):
        import pipeline.scripts.bb_pipeline as bbp
        builds, real = [], bbp.Pipeline

        def timed_pipeline(*a, **k):
            t0 = time.perf_counter()
            p = real(*a, **k)
            builds.append(time.perf_counter() - t0)
            return p
        bbp.Pipeline = timed_pipeline
        d = self.settings["detect"]
        bad = 0
        for uid, rep in items:
            u = self.units[uid]
            vid = self.bench / u["staged_path"]
            repo = self.dir / f"{uid}_rep{rep}"
            repo.mkdir(parents=True)
            builds.clear()
            self.reset_gpu()
            row = self.row(uid, rep, "unit")
            res = timed(lambda: self.jf.job_for_process_videos(
                video_paths=[str(vid)], repo_output_path=str(repo) + "/",
                timestamp_format=d["timestamp_format"], num_threads=int(d["num_threads"]),
                text_root_path=None, video_file_type=d["video_file_type"], copy_local=False,
                max_attempts=1, skip_existing=False, failure_list_dir=str(self.dir / "failures")))
            outs = sorted(p for p in repo.rglob("*.bbb") if not p.is_symlink())
            row.update(res, input_frames=u.get("frames", ""), input_seconds=u.get("duration_s", ""),
                       input_bytes=vid.stat().st_size, output_path=self.rel(outs[0]) if outs else "",
                       output_bytes=sum(o.stat().st_size for o in outs), output_units=len(outs),
                       model_build_s=round(sum(builds), 3), gpu_peak_mb=self.gpu_peak())
            if not outs:
                row["success"] = 0
            bad += 1 - row["success"]
            self.emit([row])
        return bad

    # ---------------------------------------------------------------- save_detect / track
    def hourly(self, items):
        from .common import hour_window
        minutes = int(self.spec.get("hour_minutes") or self.settings["hour_minutes"])
        bad = 0
        for uid, rep in items:
            u = self.units[uid]
            f0, f1 = hour_window(u, minutes)
            out = self.dir / f"{uid}_rep{rep}"
            out.mkdir(parents=True)
            kw = dict(repo_path=str(self.bench / u["staged_path"]) + "/", save_path=str(out) + "/",
                      from_dt=f0, to_dt=f1, cam_id=int(u["cam_id"]))
            row = self.row(uid, rep, "unit")
            if self.spec["stage"] == "track":
                (out / "tmp").mkdir()
                kw["temp_path"] = str(out / "tmp") + "/"
                res = timed(lambda: self.jf.job_for_tracking_chunk([kw]))
                outs = sorted(out.glob("*.dill"))
            else:
                res = timed(lambda: self.jf.job_for_save_detect_chunk([kw]))
                outs = sorted(out.glob("*.parquet"))
            frames = u.get("frames", "")
            if frames and minutes != 60:
                frames = round(float(frames) * minutes / 60)
            row.update(res, input_frames=frames, input_seconds=minutes * 60, input_bytes=u.get("staged_bytes", ""),
                       output_path=self.rel(outs[0]) if outs else "",
                       output_bytes=sum(o.stat().st_size for o in outs), output_units=len(outs),
                       window=f"{f0.isoformat()}--{f1.isoformat()}")
            if not outs:
                row["success"] = 0
            bad += 1 - row["success"]
            self.emit([row])
        return bad

    # ---------------------------------------------------------------- rpi
    def rpi(self, items):
        import shutil
        import bb_behavior.tracking as bbt
        per_clip, real = {}, bbt.detect_markers_in_video

        def timed_detect(source_path, *a, **k):
            t0 = time.perf_counter()
            try:
                return real(source_path, *a, **k)
            finally:
                per_clip[str(source_path)] = time.perf_counter() - t0
        bbt.detect_markers_in_video = timed_detect

        p = self.settings["rpi"]
        sets = defaultdict(list)  # one production-like call per (repetition, model)
        for uid, rep in items:
            sets[(rep, self.units[uid].get("model") or "default")].append(uid)
        bad = 0
        for (rep, model), uids in sets.items():
            set_dir = self.dir / f"rep{rep}_{model}"
            clips = []
            for label, uid in [("warmup", uids[0])] + [(u, u) for u in uids]:
                src = self.bench / self.units[uid]["staged_path"]
                dst = set_dir / label / src.name
                dst.parent.mkdir(parents=True)
                shutil.copyfile(src, dst)  # the worker writes its parquet beside the clip
                clips.append((label, uid, dst))
            kw = dict(video_paths=[str(c) for _, _, c in clips], model_type=model, clahe=p["clahe"],
                      tag_pixel_diameter=p["tag_pixel_diameter"], fps=p["fps"],
                      confidence_filter=p["confidence_filter"])
            if model == "polo":
                kw["polo_config"] = dict(p["polo"], device=self.spec["device"])
            per_clip.clear()
            self.reset_gpu()
            batch = self.row(",".join(uids), rep, "batch")
            batch.update(timed(lambda: self.jf.job_for_process_rpi_videos(**kw)), model=model,
                         input_seconds=sum(float(self.units[u].get("duration_s") or 0) for _, u, _ in clips),
                         gpu_peak_mb=self.gpu_peak())
            rows = [batch]
            suffix = f"-detections{'-polo' if model == 'polo' else ''}{'-c' if p['clahe'] else '-nc'}.parquet"
            for label, uid, path in clips:
                out = path.with_name(path.stem + suffix)
                r = self.row(uid, rep, "warmup" if label == "warmup" else "unit")
                u = self.units[uid]
                ok = int(out.exists() and str(path) in per_clip and batch["success"] == 1)
                r.update(wall_s=round(per_clip.get(str(path), float("nan")), 3), success=ok,
                         error="" if ok else (batch["error"] or "no output"), model=model,
                         input_frames=u.get("frames", ""), input_seconds=u.get("duration_s", ""),
                         input_bytes=path.stat().st_size, output_path=self.rel(out) if out.exists() else "",
                         output_bytes=out.stat().st_size if out.exists() else 0, output_units=int(out.exists()))
                rows.append(r)
                bad += (1 - ok) if label != "warmup" else 0
            self.emit(rows)
        return bad


def _utc():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def main(argv=None):
    spec = json.loads((argv or sys.argv[1:])[0])
    from .common import load_settings, read_manifest
    settings = load_settings(spec.get("settings"))
    try:
        setup_process(spec, settings)
        torch, info = device_info(spec)
    except DeviceError as e:
        print(f"device check failed: {e}", file=sys.stderr, flush=True)
        return 3
    units = read_manifest(Path(spec["bench"]) / "manifest.csv")
    jf = load_jobfunctions(spec["root"])
    w = Worker(spec, settings, units, jf, torch, info)
    items = [tuple(x) for x in spec["items"]]
    fn = {"detect": w.detect, "save_detect": w.hourly, "track": w.hourly, "rpi": w.rpi}[spec["stage"]]
    print(f"worker {spec['worker']} of {spec['group_id']}: {len(items)} items, {info}", flush=True)
    bad = fn(items)
    print(f"worker {spec['worker']} done, failed units: {bad}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
