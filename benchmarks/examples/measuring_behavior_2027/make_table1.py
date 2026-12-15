"""Regenerate the timing summary of Table 1 (Measuring Behavior 2027) from the committed results.

    python benchmarks/examples/measuring_behavior_2027/make_table1.py [--out DIR]

Needs only Python 3.9+ (standard library): no recordings, GPU, models or detection packages.
Prints every quantity next to the value printed in the manuscript (table1_manuscript.csv)
and marks it "ok" when the computed value rounds to the printed one at the printed
precision, "DIFFERS" otherwise. With --out it also writes table1.csv and the generic
summaries of each result set.

Which rows are used (everything else is in the result files but excluded here):
  Hive detection        results/hive_detection, groups cpu_N5 and gpu_N5 (five concurrent
                        single-core processes each). Medians over all per-video times of a
                        load group. Probes (memcheck_*) and the single-process gpu_N1 group are excluded.
  Feeder and exit       results/clips_tracking, rpi rows of kind=unit: the three repetitions
                        of a clip are averaged, then the median over the clips of a group is taken.
                        Warm-up and batch rows and pilots are excluded.
  Tracking              results/clips_tracking, the two full camera-hours (pilot excluded).
  Detection export      results/detection_export (15 Dec rerun), mean of three repetitions.

Per hive (see settings.json, workload):
  CPU cores or GPU processes = units per day * seconds per unit / 86400
  units per day: hive videos 48 camera-hours * 60, camera-hours 48, clips = per-hive clips per day.
  Lower bound: lower bee density and the median clip day; upper bound: higher density and
  the day with most clips (taken per camera type).
  GPU + CPU column: five GPU detection processes (the measured configuration), each also using one
  CPU core, plus feeder/exit detection, tracking and export on CPU.
"""
import argparse
import json
import statistics
import sys
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))  # the bb_hpc checkout, whatever its folder is called
from benchmarks.common import read_csv, write_csv  # noqa: E402
from benchmarks.summary import DAY_S, group_summary, split_rows, stage_summary, summarize, unit_summary  # noqa: E402

RESULTS = HERE / "results"


def clips_per_hive_day(path):
    """Median and maximum clips per day for each camera type, per hive (days on which both types recorded)."""
    daily, hives = defaultdict(lambda: defaultdict(int)), defaultdict(set)
    for r in read_csv(path):
        t = "feeder" if r["cam"].startswith("feeder") else "exit"
        daily[r["date"]][t] += int(r["clips"])
        hives[t].add(r["cam"])
    days = [d for d in daily.values() if d["feeder"] > 0 and d["exit"] > 0]
    out = {}
    for t in ("exit", "feeder"):
        n = len(hives[t])  # one camera of each type per hive
        out[t] = {"median_day": statistics.median(d[t] for d in days) / n, "max_day": max(d[t] for d in days) / n}
    return out


def by(rows, **match):
    hit = [r for r in rows if all(str(r.get(k)) == str(v) for k, v in match.items())]
    if len(hit) != 1:
        raise SystemExit(f"expected one row for {match}, found {len(hit)}")
    return hit[0]


def compute():
    settings = json.loads((HERE / "settings.json").read_text())
    wl = settings["workload"]
    clips = clips_per_hive_day(HERE / "workload" / "pi_clips_per_camday.csv")
    for t in clips:
        for k in clips[t]:
            if abs(clips[t][k] - wl["clips_per_day"][t][k]) > 1e-9:
                raise SystemExit(f"settings.json clips_per_day {t} {k} does not match the workload table")
    per_video = DAY_S / (wl["camera_hours_per_day"] * wl["videos_per_camera_hour"])  # s of wall per video per core
    per_hour = DAY_S / wl["camera_hours_per_day"]

    # hive detection
    hd_all = read_csv(RESULTS / "hive_detection" / "timings.csv")
    hd_rows, _ = split_rows(hd_all)
    groups = {g["group_id"]: g for g in group_summary(read_csv(RESULTS / "hive_detection" / "groups.csv"), hd_rows, hd_all)}
    cpu, gpu = groups["cpu_N5"], groups["gpu_N5"]
    hd_groups = {g["group_id"]: g for g in read_csv(RESULTS / "hive_detection" / "groups.csv")}

    # feeder/exit and tracking (7 Dec), export (15 Dec)
    ct_rows, _ = split_rows(read_csv(RESULTS / "clips_tracking" / "timings.csv"))
    ct = stage_summary(unit_summary(ct_rows))
    ex = stage_summary(unit_summary(split_rows(read_csv(RESULTS / "detection_export" / "timings.csv"))[0]))
    rpi = {(s["device"], s["cam_type"], s["load_group"]): s["wall_s_median"] for s in ct if s["stage"] == "rpi"}
    track = {s["load_group"]: s["wall_s_median"] for s in ct if s["stage"] == "track"}
    export = {s["load_group"]: s["wall_s_median"] for s in ex if s["stage"] == "save_detect"}

    q = {}
    lo, hi = "half", "high"  # lower and higher bee density
    q["detect_cpu_s_per_video"] = (cpu["wall_s_median_half"], cpu["wall_s_median_high"])
    q["detect_gpu_s_per_video"] = (gpu["wall_s_median_half"], gpu["wall_s_median_high"])
    for dev in ("cpu", "gpu"):
        times = [v for k, v in rpi.items() if k[0] == ("cuda" if dev == "gpu" else "cpu")]
        q[f"clips_{dev}_s_per_clip"] = (min(times), max(times))
    q["track_s_per_camera_hour"] = (track[lo], track[hi])
    q["export_s_per_camera_hour"] = (export[lo], export[hi])

    q["detect_cpu_cores_per_hive"] = tuple(s / per_video for s in q["detect_cpu_s_per_video"])
    q["detect_gpu_processes_per_hive"] = tuple(s / per_video for s in q["detect_gpu_s_per_video"])

    def clip_cores(day, load):
        return sum(clips[t][day] * rpi[("cpu", t, load)] for t in ("exit", "feeder")) / DAY_S
    q["clips_cpu_cores_per_hive"] = (clip_cores("median_day", lo), clip_cores("max_day", hi))
    q["track_cpu_cores_per_hive"] = tuple(s / per_hour for s in q["track_s_per_camera_hour"])
    q["export_cpu_cores_per_hive"] = tuple(s / per_hour for s in q["export_s_per_camera_hour"])
    rest = [sum(q[k][i] for k in ("clips_cpu_cores_per_hive", "track_cpu_cores_per_hive", "export_cpu_cores_per_hive"))
            for i in (0, 1)]
    q["total_cpu_only_cores_per_hive"] = tuple(q["detect_cpu_cores_per_hive"][i] + rest[i] for i in (0, 1))
    host = gpu["n_workers"] * wl["gpu_host_cores_per_process"]
    q["total_gpu_plus_cpu_cores_per_hive"] = tuple(host + rest[i] for i in (0, 1))
    q["detect_share_of_cpu_only_pct"] = tuple(100 * q["detect_cpu_cores_per_hive"][i] / q["total_cpu_only_cores_per_hive"][i]
                                              for i in (0, 1))
    q["cpu_over_gpu_speed"] = tuple(sorted(c / g for c, g in zip(q["detect_cpu_s_per_video"], q["detect_gpu_s_per_video"])))
    q["detect_slower_at_higher_density_pct"] = tuple(sorted(100 * (q[k][1] / q[k][0] - 1)
                                                     for k in ("detect_cpu_s_per_video", "detect_gpu_s_per_video")))
    q["track_higher_over_lower"] = (track[hi] / track[lo],) * 2
    q["export_higher_over_lower"] = (export[hi] / export[lo],) * 2
    q["gpu_group_measured_rate"] = (gpu["measured_rate"],) * 2
    q["gpu_median_rate_lower_density"] = (gpu["median_rate_half"],) * 2
    q["gpu_median_rate_higher_density"] = (gpu["median_rate_high"],) * 2
    q["gpu_util_mean_pct"] = (float(gpu["gpu_util_mean_pct"]),) * 2
    q["gpu_mem_per_process_gb"] = (float(gpu["gpu_mem_per_process_peak_mib"]) / 1024,) * 2
    q["gpu_six_processes_fit"] = (float(hd_groups["memcheck_N6"]["rc"] == "0"),) * 2

    val = {n: read_csv(RESULTS / n / "validation.csv") for n in ("hive_detection", "clips_tracking", "detection_export")}
    for dev, group in (("cpu", "cpu_N5"), ("gpu", "gpu_N5")):
        d = [100 * abs(float(v["new_tag_detections"]) / float(v["reference_tag_detections"]) - 1)
             for v in val["hive_detection"] if v["run_id"] == group]
        q[f"tag_detections_max_diff_{dev}_pct"] = (max(d), max(d))
    tr = [v for v in val["clips_tracking"] if v["stage"] == "track" and v["purpose"] == "timed"]
    q["track_counts_exact"] = (float(len(tr) == 2 and all(v["exact"] == "1" for v in tr)),) * 2
    exv = val["detection_export"]
    q["export_tables_exact"] = (float(len(exv) == 6 and all(v["exact"] == "1" for v in exv)),) * 2
    return q


def rounds_to(value, printed, step):
    """True if value, rounded to the multiple of step, equals the printed value."""
    v, s = Decimal(repr(value)), Decimal(str(step))
    return (v / s).quantize(Decimal(1), rounding=ROUND_HALF_UP) * s == Decimal(str(printed))


def compare(q):
    rows = []
    for m in read_csv(HERE / "table1_manuscript.csv"):
        lo, hi = q[m["quantity"]]
        if m["check"] == "bound":
            ok = hi < float(m["high"])
        else:
            ok = rounds_to(lo, m["low"], m["step"]) and rounds_to(hi, m["high"], m["step"])
        rows.append(dict(quantity=m["quantity"], computed_low=round(lo, 4), computed_high=round(hi, 4),
                         manuscript_low=m["low"], manuscript_high=m["high"], status="ok" if ok else "DIFFERS",
                         manuscript_text=m["manuscript_text"]))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", help="write table1.csv and per-result-set summaries here")
    a = ap.parse_args()
    rows = compare(compute())
    w = max(len(r["quantity"]) for r in rows)
    print(f"{'quantity':<{w}}  {'computed':>21}  {'manuscript':>15}  status")
    for r in rows:
        print(f"{r['quantity']:<{w}}  {r['computed_low']:>10} {r['computed_high']:>10}  "
              f"{r['manuscript_low']:>7} {r['manuscript_high']:>7}  {r['status']}")
    bad = [r["quantity"] for r in rows if r["status"] != "ok"]
    print(f"\n{len(rows) - len(bad)} of {len(rows)} quantities match the manuscript" +
          (f"; differ: {', '.join(bad)} (see README.md)" if bad else ""))
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out / "table1.csv", rows)
        settings = json.loads((HERE / "settings.json").read_text())
        for name in ("hive_detection", "clips_tracking", "detection_export"):
            summarize(RESULTS / name, settings["workload"], out / name, quiet=True)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
