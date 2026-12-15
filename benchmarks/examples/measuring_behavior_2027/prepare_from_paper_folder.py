"""Build this example's manifest and results from the original benchmark folders (provenance only).

Readers do not need this script: its outputs are committed. It documents how the
published files were derived from the lab's private benchmark folders:

    python prepare_from_paper_folder.py <meas_behav_paper folder>

It reads benchmark_results/ (workstation A, 7 Dec 2026), benchmark_results_thria/
(workstation B, 8 Dec 2026) and benchmark_results_export_20261215/ (workstation A,
15 Dec 2026), and writes portable copies: host names become workstation labels,
absolute paths become paths relative to the recording root or the benchmark
directory, environment records keep revisions and hardware only, and run logs are
not copied. The superseded 7 December detection-export rows are left out (their
staging read some boundary files twice); the 15 December rerun replaces them.
"""
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORDING_ROOT = None  # set in main(): common directory of the manifest's input paths
HOST_LABEL = {"clips_tracking": "workstation_A", "hive_detection": "workstation_B", "detection_export": "workstation_A"}
SETS = {"clips_tracking": "benchmark_results", "hive_detection": "benchmark_results_thria",
        "detection_export": "benchmark_results_export_20261215"}
TIMING_FIELDS = ["run_id", "started_utc", "finished_utc", "host", "stage", "device", "rep", "purpose", "tag",
                 "worker", "n_workers", "lanes", "unit_id", "kind", "load_group", "cam_type", "camera", "model",
                 "tot_per_frame", "tagged_per_frame", "wall_s", "cpu_s", "maxrss_mb", "success", "error", "core",
                 "affinity", "torch_threads", "gpu_name", "input_frames", "input_seconds", "input_bytes",
                 "output_path", "output_bytes", "output_units", "model_build_s", "gpu_peak_mb", "window"]


def read(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def write(p, rows, fields):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def rel(path, roots):
    """Path relative to the first matching root; roots=None means relative to the benchmark directory."""
    path = (path or "").strip()
    if roots is None:
        i = path.find("/runs/")
        return path[i + 1:] if i >= 0 else path
    for r in roots:
        if path.startswith(r):
            return path[len(r):]
    if path.startswith("/"):
        raise ValueError("unmapped absolute path")
    return path


BENCH_ROOTS = None


def timings(src, name):
    out = []
    for r in read(src / "timings.csv"):
        if name == "clips_tracking" and r["stage"] == "save_detect":
            continue  # superseded 7 Dec exports
        probe = r["tag"].startswith("memcheck")
        r = dict(r, old_run_id=r["run_id"])
        # The original scripts stamped each row when the unit had finished.
        r["finished_utc"], r["started_utc"] = r["started_utc"], ""
        r["host"] = HOST_LABEL[name]
        r["purpose"] = "probe" if probe else ("pilot" if r.pop("pilot") == "1" else "timed")
        r["output_path"] = rel(r["output_path"], BENCH_ROOTS)
        if name == "hive_detection":  # one group per tag; worker index from the P-core (0,2,4,...)
            r["run_id"], r["worker"] = r["tag"], int(r["core"]) // 2
            r["n_workers"] = r["lanes"]
        else:
            r["worker"], r["n_workers"] = 0, 1
        out.append(r)
    return out


def groups_from_monitor(src):
    summ = {r["tag"]: r for r in read(src / "thria_summary.csv")}
    rows = []
    for g in read(src / "thria_groups.csv"):
        s = summ.get(g["tag"], {})
        rows.append(dict(group_id=g["tag"], stage="detect", device=g["device"],
                         purpose="probe" if g["tag"].startswith("memcheck") else "timed", tag=g["tag"],
                         host="workstation_B", n_workers=g["n"], reps="", t_start=g["t_start"], t_end=g["t_end"],
                         elapsed_s=round(float(g["t_end"]) - float(g["t_start"]), 3), rc=g["rc"],
                         gpu_util_mean_pct=s.get("gpu_util_mean_pct", ""),
                         gpu_mem_used_peak_mib=s.get("gpu_mem_used_peak_mib", ""),
                         gpu_mem_per_process_peak_mib=s.get("gpu_mem_per_process_peak_mib", "")))
    return rows


VAL_FIELDS = ["run_id", "stage", "device", "unit_id", "kind", "purpose", "check", "new_frames", "reference_frames",
              "new_tag_detections", "reference_tag_detections", "new_tracks", "reference_tracks",
              "new_track_detections", "reference_track_detections", "new_rows", "reference_rows",
              "new_columns", "reference_columns", "max_rel_diff", "exact", "output", "reference"]


def validation(src, name, timing_rows):
    purpose = {(r["run_id"], r["unit_id"], r["kind"]): r["purpose"] for r in timing_rows}
    new_id = {r["old_run_id"]: r["run_id"] for r in timing_rows}
    if name == "detection_export":
        out = []
        for line in (src / "validation.log").read_text().splitlines():
            m = re.match(r"^(T-[HM]) (\d) ([\d.]+) (\d+) (\d+) exact$", line)
            if m:
                t = next(r for r in timing_rows if r["unit_id"] == m[1] and r["rep"] == m[2])
                out.append(dict(run_id=t["run_id"], stage="save_detect", device="cpu", unit_id=m[1], kind="unit",
                                purpose="timed", check="table (all columns, row order)", new_rows=m[4],
                                reference_rows=m[4], new_columns=m[5], reference_columns=m[5], max_rel_diff=0,
                                exact=1, output=t["output_path"]))
        return out
    out = []
    for v in read(src / "validation.csv"):
        if v.get("stage") == "save_detect" or v["run_id"].startswith("save_detect"):
            continue
        stage = v.get("stage") or v["run_id"].split("_")[0]
        v = dict(v, run_id=new_id.get(v["run_id"], v["run_id"]))
        row = dict(run_id=v["run_id"], stage=stage, device=v.get("device", ""), unit_id=v["unit_id"],
                   kind=v.get("kind", "unit"), output=rel(v.get("output", ""), BENCH_ROOTS),
                   reference=rel(v.get("archived", ""), (RECORDING_ROOT,)))
        fallback = "pilot" if "pilot" in v["run_id"] else "probe" if "memcheck" in v["run_id"] else "timed"
        row["purpose"] = purpose.get((row["run_id"], row["unit_id"], row["kind"]), fallback)
        if v.get("check") == "missing output":
            out.append(dict(row, check="no output (failed unit)", exact=0))
            continue
        pairs = {"detect": [("frames", "frames"), ("dets", "tag_detections")],
                 "track": [("tracks", "tracks"), ("dets", "track_detections")],
                 "rpi": [("rows", "rows")]}[stage]
        diffs, exact = [], True
        for old, new in pairs:
            a, b = v.get(f"new_{old}", ""), v.get(f"archived_{old}", "")
            row[f"new_{new}"], row[f"reference_{new}"] = a, b
            if a and b:
                a, b = float(a), float(b)
                exact &= a == b
                if b:
                    diffs.append(abs(a - b) / b)
            else:
                exact = False
        row["check"] = "counts" + (" (pilot window: archived tracks cut, not comparable)" if v.get("note") else "")
        row["max_rel_diff"] = round(max(diffs), 6) if diffs else ""
        row["exact"] = int(exact) if diffs else 0
        out.append(row)
    return out


def env(src, note, label):
    e = json.loads((src / "env.json").read_text())
    revs = {}
    for k, v in e["revisions"].items():
        name = k.split("-")[0].split(" ")[0]
        commit = v if isinstance(v, str) else v.get("vcs_info", {}).get("commit_id", "")
        revs[name + (" (benchmark checkout)" if "bench clone" in k else " (installed)")] = commit
    return {"recorded_utc": e["recorded_utc"], "host": label, "cpu": e["cpu"], "logical_cpus": e["nproc"],
            "mem": e["mem"], "gpu": e["gpu"].split(",")[0] + ", " + e["gpu"].split(",")[1].strip(),
            "platform": e["platform"], "python": e["python"].split()[0], "torch": e["torch"],
            "xgboost": e["xgboost"], "revisions": revs,
            "bb_tracking_imported": "benchmark checkout 6e9a3a7 (put first on sys.path)",
            "models": e["models"], "note": note}


def manifest(paper):
    m = read(paper / "benchmark_results" / "manifest_frozen.csv")
    val = read(paper / "benchmark_results" / "validation.csv")
    ref_bbb = {v["unit_id"]: rel(v["archived"], (RECORDING_ROOT,)) for v in val if v.get("stage") == "detect"}
    out = []
    for u in m:
        st = u["stage"]
        r = dict(unit_id=u["unit_id"], load_group=u["load_group"], site_season=u["site_season"], hive=u["hive"],
                 camera=u["camera"], cam_type=u["cam_type"], duration_s=u["duration_s"], frames=u["frames"],
                 tot_per_frame=u["tot_per_frame"], tagged_per_frame=u["tagged_per_frame"],
                 input_bytes=u["staged_bytes"], linked_unit=u["linked_unit"], description=u["model"])
        if st == "detect":
            r.update(unit_type="hive_video", utc_start=u["utc_start"], input_path=rel(u["input_path"], (RECORDING_ROOT,)),
                     model="", reference_output=ref_bbb[u["unit_id"]], used_in="hive_detection;clips_tracking")
        elif st.startswith("track"):
            r.update(unit_type="camera_hour", cam_id=u["camera"].split("-")[1],
                     utc_start=u["utc_start"].replace(" ", "T"), input_path="pipeline_repo",
                     model="", used_in="clips_tracking;detection_export",
                     reference_output=" ; ".join(rel(x, (RECORDING_ROOT,)) for x in u["archived_output"].split(";")))
        else:
            r["description"] += "; start time is the Pi clock from the file name, timezone not verified"
            r.update(unit_type="pi_clip", utc_start=u["utc_start"].split(" (")[0],
                     input_path=rel(u["input_path"], (RECORDING_ROOT,)),
                     model="polo" if u["cam_type"] == "feeder" else "default", used_in="clips_tracking",
                     reference_output=rel(u["archived_output"], (RECORDING_ROOT,)))
        out.append(r)
    fields = ["unit_id", "unit_type", "load_group", "site_season", "hive", "camera", "cam_id", "cam_type", "utc_start",
              "duration_s", "frames", "tot_per_frame", "tagged_per_frame", "input_path", "input_bytes", "model",
              "reference_output", "linked_unit", "used_in", "description"]
    return out, fields


def main(paper):
    global RECORDING_ROOT
    paper = Path(paper)
    import os
    paths = [u["input_path"].split(" ")[0] for u in read(paper / "benchmark_results" / "manifest_frozen.csv")]
    RECORDING_ROOT = os.path.commonpath(paths) + "/"
    rows, fields = manifest(paper)
    write(HERE / "manifest.csv", rows, fields)
    hf = read(paper / SETS["detection_export"] / "hour_bbb_files.csv")
    write(HERE / "hour_files.csv", hf, list(hf[0]))
    pc = read(paper / "benchmark_results" / "pi_clips_per_camday.csv")
    write(HERE / "workload" / "pi_clips_per_camday.csv", pc, list(pc[0]))
    notes = {"clips_tracking": "Feeder/exit detection and tracking, 6 parallel single-core lanes, 7 Dec 2026.",
             "hive_detection": "Hive detection, groups of concurrent single-core processes, 8 Dec 2026.",
             "detection_export": "Detection export rerun with restored boundary links, one lane, 15 Dec 2026; "
                                 "same machine and environment as clips_tracking (env recorded on 7 Dec)."}
    for name, folder in SETS.items():
        src, dst = paper / folder, HERE / "results" / name
        t = timings(src, name)
        write(dst / "timings.csv", t, TIMING_FIELDS)
        val = {}  # the original validation file lists some outputs twice; keep the last check
        for i, v in enumerate(validation(src, name, t)):
            val[(v["run_id"], v["unit_id"], v["kind"], v.get("output") or i, v.get("check", ""))] = v
        write(dst / "validation.csv", list(val.values()), VAL_FIELDS)
        env_src = src if (src / "env.json").exists() else paper / "benchmark_results"
        (dst / "env.json").write_text(json.dumps(env(env_src, notes[name], HOST_LABEL[name]), indent=2) + "\n")
        if name == "hive_detection":
            g = groups_from_monitor(src)
            write(dst / "groups.csv", g, list(g[0]))
        print(f"{name}: {len(t)} timing rows")


if __name__ == "__main__":
    main(sys.argv[1])
