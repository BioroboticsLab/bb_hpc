"""Summarize timings into per-unit, per-stage and per-group tables and resource estimates.

Standard library only: needs no GPU, models or detection packages.

Rows used: kind=unit, purpose=timed, success=1. Warm-ups, rpi batch rows, pilots, memory
probes and failed units are counted in ``excluded`` and never enter a time.

  summary_units    repetitions of one unit averaged first (wall_s = mean over repetitions)
  summary_stages   per stage, device, host, number of concurrent workers, camera type and load
                   group: median, min and max of the unit means. Times measured at different
                   concurrency or on different machines are never pooled.
  summary_groups   per run group (concurrent workers):
                     measured_rate     = recorded seconds of all successful units / group elapsed time
                                         (first worker start to last worker exit, incl. start-up)
                     median_rate       = n_workers * median recorded seconds per unit / median wall time
                                         per unit, per load group (steady state, no start-up)
                   Both are "seconds of recording processed per second".
  estimates        workers needed to keep pace with the workload in the settings ("workload"):
                     processes = units per day * seconds per unit / 86400
                   units per day: detect = camera_hours_per_day * videos_per_camera_hour;
                   save_detect, track = camera_hours_per_day; rpi = clips_per_day[cam_type][scenario].
                   For CPU workers a process is one core; a GPU process also occupies
                   gpu_host_cores_per_process CPU cores.
"""
import statistics
from collections import defaultdict
from pathlib import Path

from .common import fnum, read_csv, write_csv

DAY_S = 86400


def split_rows(timings):
    used, excluded = [], defaultdict(int)
    for r in timings:
        if r.get("kind") != "unit":
            excluded[f"kind={r.get('kind')}"] += 1
        elif r.get("purpose", "timed") != "timed":
            excluded[f"purpose={r.get('purpose')}"] += 1
        elif str(r.get("success")) != "1":
            excluded["failed"] += 1
        else:
            used.append(r)
    return used, dict(excluded)


def _group(rows, keys):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r.get(k, "") for k in keys)].append(r)
    return out


def unit_summary(rows):
    keys = ("stage", "device", "host", "n_workers", "cam_type", "load_group", "unit_id")
    out = []
    for key, rs in sorted(_group(rows, keys).items()):
        wall = [fnum(r["wall_s"]) for r in rs]
        build = [fnum(r.get("model_build_s")) for r in rs if r.get("model_build_s") not in (None, "")]
        sec = fnum(rs[0].get("input_seconds"))
        out.append(dict(zip(keys, key), n_reps=len(rs), wall_s=statistics.mean(wall), wall_s_min=min(wall),
                        wall_s_max=max(wall), model_build_s=statistics.mean(build) if build else "",
                        input_seconds=sec, input_frames=rs[0].get("input_frames", ""),
                        realtime_factor=sec / statistics.mean(wall),
                        tot_per_frame=rs[0].get("tot_per_frame", ""), tagged_per_frame=rs[0].get("tagged_per_frame", "")))
    return out


def stage_summary(units):
    keys = ("stage", "device", "host", "n_workers", "cam_type", "load_group")
    out = []
    for key, us in sorted(_group(units, keys).items()):
        wall = [u["wall_s"] for u in us]
        tot = [fnum(u["tot_per_frame"]) for u in us if u["tot_per_frame"] not in ("", None)]
        out.append(dict(zip(keys, key), n_units=len(us), n_reps=sum(u["n_reps"] for u in us),
                        wall_s_median=statistics.median(wall), wall_s_min=min(wall), wall_s_max=max(wall),
                        tot_per_frame=statistics.mean(tot) if tot else ""))
    return out


def group_summary(groups, rows, all_rows=()):
    out = []
    for g in groups:
        rs = [r for r in rows if r.get("run_id") == g["group_id"]]
        failed = sum(1 for r in all_rows if r.get("run_id") == g["group_id"] and r.get("kind") == "unit"
                     and str(r.get("success")) != "1")
        if not rs:
            continue
        n, elapsed = int(g["n_workers"]), fnum(g["elapsed_s"])
        row = dict(group_id=g["group_id"], stage=g["stage"], device=g["device"], n_workers=n,
                   units_timed=len(rs), units_failed=failed,
                   units_missing=max(0, int(fnum(g.get("units_expected"), 0)) - int(fnum(g.get("units_recorded"), 0))),
                   rc=g.get("rc", ""), elapsed_s=elapsed,
                   wall_s_median=statistics.median(fnum(r["wall_s"]) for r in rs),
                   measured_rate=sum(fnum(r["input_seconds"]) for r in rs) / elapsed)
        for lg, lrs in sorted(_group(rs, ("load_group",)).items()):
            w = statistics.median(fnum(r["wall_s"]) for r in lrs)
            row[f"wall_s_median_{lg[0]}"] = w
            row[f"median_rate_{lg[0]}"] = n * statistics.median(fnum(r["input_seconds"]) for r in lrs) / w
        for k in ("gpu_util_mean_pct", "gpu_mem_used_peak_mib", "gpu_mem_per_process_peak_mib"):
            row[k] = g.get(k, "")
        out.append(row)
    return out


def units_per_day(stage, cam_type, workload):
    """{scenario: units per day} for one stage under the workload settings."""
    ch = workload.get("camera_hours_per_day")
    if stage == "detect" and ch is not None:
        return {"": ch * workload.get("videos_per_camera_hour", 60)}
    if stage in ("save_detect", "track") and ch is not None:
        return {"": ch}
    if stage == "rpi":
        return dict(workload.get("clips_per_day", {}).get(cam_type, {}))
    return {}


def estimates(stages, workload):
    out = []
    host = workload.get("gpu_host_cores_per_process", 1)
    for s in stages:
        for scenario, n in units_per_day(s["stage"], s["cam_type"], workload).items():
            procs = n * s["wall_s_median"] / DAY_S
            out.append(dict(stage=s["stage"], device=s["device"], host=s["host"], n_workers=s["n_workers"],
                            cam_type=s["cam_type"],
                            load_group=s["load_group"], scenario=scenario, units_per_day=n,
                            s_per_unit=s["wall_s_median"], processes=procs,
                            cpu_cores=procs * (host if s["device"] == "cuda" else 1)))
    return out


def summarize(bench, workload=None, out_dir=None, quiet=False):
    bench = Path(bench)
    out_dir = Path(out_dir or bench)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = read_csv(bench / "timings.csv")
    if not all_rows:
        raise SystemExit(f"no timings in {bench / 'timings.csv'}")
    rows, excluded = split_rows(all_rows)
    units = unit_summary(rows)
    stages = stage_summary(units)
    groups = group_summary(read_csv(bench / "groups.csv"), rows, all_rows)
    est = estimates(stages, workload or {})
    for name, tab in (("summary_units", units), ("summary_stages", stages),
                      ("summary_groups", groups), ("estimates", est)):
        if tab:
            write_csv(out_dir / f"{name}.csv", tab)
    if not quiet:
        print(f"used {len(rows)} timed unit rows; excluded {excluded or 'none'}")
        _print("stages (s per unit; median of unit means)", stages,
               ("stage", "device", "host", "n_workers", "cam_type", "load_group", "n_units", "n_reps", "wall_s_median",
                "wall_s_min", "wall_s_max"))
        if groups:
            _print("groups", groups, [k for k in groups[0] if k != "group_id"])
        if est:
            _print("estimates (processes to keep pace)", est,
                   ("stage", "device", "n_workers", "cam_type", "load_group", "scenario", "units_per_day", "s_per_unit",
                    "processes", "cpu_cores"))
    return dict(units=units, stages=stages, groups=groups, estimates=est, excluded=excluded)


def _print(title, rows, cols):
    print(f"\n{title}")

    def fmt(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)
    table = [list(cols)] + [[fmt(r.get(c, "")) for c in cols] for r in rows]
    widths = [max(len(t[i]) for t in table) for i in range(len(cols))]
    for t in table:
        print("  ".join(v.rjust(w) for v, w in zip(t, widths)))
