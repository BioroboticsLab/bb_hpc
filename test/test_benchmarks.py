#!/usr/bin/env python3
"""
Hermetic tests for bb_hpc.benchmarks: staging (including the bb_binary boundary links),
work assignment, device checks, the run loop with stand-in worker functions, failure and
repeat handling, summaries, and the Measuring Behavior 2027 example. No bb_binary,
bb_pipeline, GPU or models needed.

Run:  pytest test/test_benchmarks.py
"""
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from bb_hpc.benchmarks import staging, summary
from bb_hpc.benchmarks.common import read_csv, write_csv
from bb_hpc.benchmarks.run import run_group
from bb_hpc.benchmarks.worker import DeviceError, assign, check_device

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "benchmarks" / "examples" / "measuring_behavior_2027"


# --------------------------------------------------------------------------- #
# bb_binary boundary files (ported from the paper's test_stage_export.py)
# --------------------------------------------------------------------------- #
@pytest.fixture
def boundary(tmp_path):
    source, dest = tmp_path / "original", tmp_path / "staged"
    primary = Path("2026/08/14/17/40/Cam_0_2026-08-14T17_59_51.000000Z--2026-08-14T18_00_50.000000Z.bbb")
    alias = Path("2026/08/14/18/00") / primary.name
    start = datetime(2026, 8, 14, 17, 59, 51, tzinfo=timezone.utc)
    rows = []
    for rel in (alias, primary):  # alias first: order must not matter
        (source / rel).parent.mkdir(parents=True)
        (source / rel).write_bytes(b"frames")
        rows.append(dict(rel_path=rel, from_ts=start.timestamp(), bytes=6))
    return source, dest, primary, alias, rows


def test_stages_regular_copies_as_links_in_any_order(boundary):
    source, dest, primary, alias, rows = boundary
    for check in (False, False, True):
        staging.stage_boundary_files(source, dest, rows, check)
    link = dest / alias
    assert link.is_symlink() and not Path(link.readlink()).is_absolute()
    assert link.resolve() == (dest / primary).resolve()
    assert not (dest / primary).is_symlink()
    assert link.read_bytes() == b"frames"
    assert not (source / alias).is_symlink()  # the source is never modified


def test_rejects_stale_regular_alias(boundary):
    source, dest, primary, alias, rows = boundary
    staging.stage_boundary_files(source, dest, rows)
    link = dest / alias
    link.unlink()
    link.write_bytes(b"frames")
    for check in (True, False):
        with pytest.raises(ValueError, match="Expected a link"):
            staging.stage_boundary_files(source, dest, rows, check)
        assert not link.is_symlink()


def test_rejects_conflicting_copies(boundary):
    source, dest, primary, alias, rows = boundary
    (source / alias).write_bytes(b"edited")
    with pytest.raises(ValueError, match="Conflicting"):
        staging.stage_boundary_files(source, dest, rows)


def test_check_does_not_create_files(boundary):
    source, dest, primary, alias, rows = boundary
    with pytest.raises(FileNotFoundError):
        staging.stage_boundary_files(source, dest, rows, check_only=True)
    assert not dest.exists()


def _bbb(repo, bucket, cam, t0, t1, payload=b"x"):
    name = f"Cam_{cam}_{t0}--{t1}.bbb"
    p = repo / bucket / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(payload)
    return p


def test_find_hour_files_keeps_the_link_for_the_start_of_the_hour(tmp_path):
    repo = tmp_path / "repo"
    # starts 17:59:51 (primary in 17/40, CIFS copy in 18/00); a 17:50 file ends before the hour
    _bbb(repo, "2026/08/14/17/40", 0, "2026-08-14T17_59_51.5Z", "2026-08-14T18_00_50.5Z")
    _bbb(repo, "2026/08/14/18/00", 0, "2026-08-14T17_59_51.5Z", "2026-08-14T18_00_50.5Z")
    _bbb(repo, "2026/08/14/17/40", 0, "2026-08-14T17_50_00Z", "2026-08-14T17_51_00Z")
    _bbb(repo, "2026/08/14/18/00", 0, "2026-08-14T18_00_51Z", "2026-08-14T18_01_50Z")
    _bbb(repo, "2026/08/14/18/00", 1, "2026-08-14T18_00_51Z", "2026-08-14T18_01_50Z")  # other camera
    t0 = datetime(2026, 8, 14, 18, tzinfo=timezone.utc)
    files = staging.find_hour_files(repo, 0, t0, t0.replace(hour=19))
    assert sorted(f["rel_path"] for f in files) == sorted([
        "2026/08/14/17/40/Cam_0_2026-08-14T17_59_51.5Z--2026-08-14T18_00_50.5Z.bbb",
        "2026/08/14/18/00/Cam_0_2026-08-14T17_59_51.5Z--2026-08-14T18_00_50.5Z.bbb",
        "2026/08/14/18/00/Cam_0_2026-08-14T18_00_51Z--2026-08-14T18_01_50Z.bbb"])


def test_find_hour_files_includes_the_link_in_the_directory_at_the_end_of_the_hour(tmp_path):
    repo = tmp_path / "repo"
    _bbb(repo, "2026/08/14/18/40", 6, "2026-08-14T18_59_22Z", "2026-08-14T19_00_21Z")
    _bbb(repo, "2026/08/14/19/00", 6, "2026-08-14T18_59_22Z", "2026-08-14T19_00_21Z")
    _bbb(repo, "2026/08/14/19/00", 6, "2026-08-14T19_00_22Z", "2026-08-14T19_01_21Z")  # after the hour
    t0 = datetime(2026, 8, 14, 18, tzinfo=timezone.utc)
    files = staging.find_hour_files(repo, 6, t0, t0.replace(hour=19))
    assert sorted(f["rel_path"].split("/Cam")[0] for f in files) == ["2026/08/14/18/40", "2026/08/14/19/00"]


# --------------------------------------------------------------------------- #
# staging of a manifest
# --------------------------------------------------------------------------- #
MANIFEST_FIELDS = ["unit_id", "unit_type", "load_group", "camera", "cam_id", "cam_type", "utc_start",
                   "duration_s", "frames", "input_path", "model", "reference_output"]


def _source(tmp_path):
    src = tmp_path / "rec"
    (src / "videos").mkdir(parents=True)
    for i in (1, 2):
        (src / "videos" / f"v{i}.mp4").write_bytes(b"v" * 10)
        (src / "videos" / f"v{i}.txt").write_text("t\n" * 6)
    repo = src / "pipeline_repo"
    for cam in (0, 1):
        _bbb(repo, "2026/08/14/17/40", cam, "2026-08-14T17_59_51Z", "2026-08-14T18_00_50Z")
        _bbb(repo, "2026/08/14/18/00", cam, "2026-08-14T17_59_51Z", "2026-08-14T18_00_50Z")  # CIFS copy
        _bbb(repo, "2026/08/14/18/00", cam, "2026-08-14T18_00_51Z", "2026-08-14T18_01_50Z")
    rows = [dict(unit_id="V-L", unit_type="hive_video", load_group="half", camera="cam-0", cam_type="hive",
                 utc_start="2026-08-14T18:10:00Z", duration_s=60, frames=6, input_path="videos/v1.mp4"),
            dict(unit_id="V-H", unit_type="hive_video", load_group="high", camera="cam-0", cam_type="hive",
                 utc_start="2026-08-14T18:20:00Z", duration_s=60, frames=6, input_path="videos/v2.mp4"),
            dict(unit_id="H-L", unit_type="camera_hour", load_group="half", camera="cam-0", cam_id=0,
                 cam_type="hive", utc_start="2026-08-14T18:00:00+00:00", duration_s=3600, frames=21600,
                 input_path="pipeline_repo"),
            dict(unit_id="H-H", unit_type="camera_hour", load_group="high", camera="cam-1", cam_id=1,
                 cam_type="hive", utc_start="2026-08-14T18:00:00+00:00", duration_s=3600, frames=21600,
                 input_path="pipeline_repo")]
    write_csv(tmp_path / "manifest.csv", rows, MANIFEST_FIELDS)
    return src


def test_stage_copies_inputs_and_restores_links(tmp_path):
    src = _source(tmp_path)
    bench = tmp_path / "bench"
    rows = staging.stage(tmp_path / "manifest.csv", src, bench)
    assert {r["unit_id"] for r in rows} == {"V-L", "V-H", "H-L", "H-H"}
    staged = {r["unit_id"]: r for r in read_csv(bench / "manifest.csv")}
    assert not Path(staged["V-L"]["staged_path"]).is_absolute()
    assert (bench / staged["V-L"]["staged_path"]).with_suffix(".txt").exists()
    link = bench / staged["H-L"]["staged_path"] / "2026/08/14/18/00/Cam_0_2026-08-14T17_59_51Z--2026-08-14T18_00_50Z.bbb"
    assert link.is_symlink()
    assert len(read_csv(bench / "hour_files.csv")) == 6
    staging.stage(tmp_path / "manifest.csv", src, bench, check_only=True)  # idempotent check


def test_stage_reports_all_missing_inputs_and_writes_nothing(tmp_path):
    src = _source(tmp_path)
    (src / "videos" / "v2.mp4").unlink()
    (src / "videos" / "v1.txt").unlink()
    with pytest.raises(SystemExit, match=r"(?s)v1\.txt.*v2\.mp4"):
        staging.stage(tmp_path / "manifest.csv", src, tmp_path / "bench")
    assert not (tmp_path / "bench").exists()


def test_stage_refuses_to_overwrite_a_different_copy(tmp_path):
    src = _source(tmp_path)
    bench = tmp_path / "bench"
    staging.stage(tmp_path / "manifest.csv", src, bench)
    (src / "videos" / "v1.mp4").write_bytes(b"longer video")
    with pytest.raises(ValueError, match="Stale staged input"):
        staging.stage(tmp_path / "manifest.csv", src, bench)


# --------------------------------------------------------------------------- #
# work assignment and device checks
# --------------------------------------------------------------------------- #
UNITS10 = [f"D-H{i}" for i in range(1, 6)] + [f"D-M{i}" for i in range(1, 6)]


def test_assign_one_rep_splits_units_like_the_paper_cpu_group():
    work = assign(UNITS10, reps=1, workers=5)
    assert work[0] == [("D-H1", 1), ("D-M1", 1)]
    assert sorted(u for w in work for u, _ in w) == sorted(UNITS10)


def test_assign_n_reps_on_n_workers_gives_each_worker_every_unit():
    work = assign(UNITS10, reps=5, workers=5)
    for w in work:
        assert sorted(u for u, _ in w) == sorted(UNITS10)
    assert sum(len(w) for w in work) == 50


def test_device_check():
    check_device("cpu", False)
    check_device("cuda", True)
    with pytest.raises(DeviceError, match="no usable CUDA"):
        check_device("cuda", False)
    with pytest.raises(DeviceError, match="still sees"):
        check_device("cpu", True)


# --------------------------------------------------------------------------- #
# run loop with stand-in worker functions
# --------------------------------------------------------------------------- #
FAKE_JOBFUNCTIONS = '''
import os, time
def job_for_save_detect_chunk(job_args_list):
    for kw in job_args_list:
        if kw["cam_id"] == int(os.environ.get("FAKE_FAIL_CAM", "-1")):
            raise RuntimeError("simulated read error")
        time.sleep(0.01)
        open(os.path.join(kw["save_path"], "out.parquet"), "wb").write(b"p")
    return True
'''


@pytest.fixture
def staged(tmp_path):
    src = _source(tmp_path)
    bench = tmp_path / "bench"
    staging.stage(tmp_path / "manifest.csv", src, bench)
    root = tmp_path / "fake_bb_hpc"
    (root / "src").mkdir(parents=True)
    (root / "src" / "jobfunctions.py").write_text(FAKE_JOBFUNCTIONS)
    return bench, root


def test_run_records_repeats_failures_and_groups(staged, monkeypatch):
    bench, root = staged
    monkeypatch.setenv("FAKE_FAIL_CAM", "1")  # H-H fails, H-L succeeds
    row = run_group(bench, "save_detect", reps=2, workers=2, tag="t", root=root)
    assert row["n_workers"] == 2 and row["rc"] == 1
    rows = read_csv(bench / "timings.csv")
    assert len(rows) == 4
    assert {(r["unit_id"], r["rep"], r["success"]) for r in rows} == {
        ("H-L", "1", "1"), ("H-L", "2", "1"), ("H-H", "1", "0"), ("H-H", "2", "0")}
    assert all(r["run_id"] == row["group_id"] and r["output_path"].startswith("runs/") or r["success"] == "0"
               for r in rows)
    assert "simulated read error" in rows[[r["unit_id"] for r in rows].index("H-H")]["error"]
    # a second group never reuses the first one's directory and keeps its outputs
    row2 = run_group(bench, "save_detect", units=["H-L"], purpose="pilot", root=root)
    assert row2["group_id"] != row["group_id"]
    assert len(read_csv(bench / "groups.csv")) == 2
    out = summary.summarize(bench, quiet=True)
    assert out["excluded"] == {"failed": 2, "purpose=pilot": 1}
    (u,) = out["units"]
    assert u["unit_id"] == "H-L" and u["n_reps"] == 2


def test_run_reports_a_worker_killed_by_a_signal(staged, monkeypatch):
    bench, root = staged
    (root / "src" / "jobfunctions.py").write_text(FAKE_JOBFUNCTIONS + """
import signal
_orig = job_for_save_detect_chunk
def job_for_save_detect_chunk(job_args_list):
    if job_args_list[0]["cam_id"] == 1:
        os.kill(os.getpid(), signal.SIGKILL)
    return _orig(job_args_list)
""")
    row = run_group(bench, "save_detect", workers=2, root=root)
    assert row["rc"] == -9
    assert (row["units_expected"], row["units_recorded"]) == (2, 1)
    (g,) = summary.summarize(bench, quiet=True)["groups"]
    assert g["units_missing"] == 1


def test_run_refuses_fewer_cores_than_workers(staged):
    bench, root = staged
    import os
    if not hasattr(os, "sched_setaffinity"):
        with pytest.raises(SystemExit, match="Linux"):
            run_group(bench, "save_detect", workers=2, cores=[0], root=root)
    else:
        with pytest.raises(SystemExit, match="one core per worker"):
            run_group(bench, "save_detect", workers=2, cores=[0], root=root)


def test_run_refuses_cuda_where_there_is_none(staged):
    bench, root = staged
    try:
        import torch
        if torch.cuda.is_available():
            pytest.skip("this machine has CUDA")
    except ImportError:
        pass
    row = run_group(bench, "detect", device="cuda", root=root)
    assert row["rc"] == 3
    assert read_csv(bench / "timings.csv") == []


def test_run_refuses_gpu_for_cpu_only_stages(staged):
    bench, root = staged
    with pytest.raises(SystemExit, match="no GPU path"):
        run_group(bench, "track", device="cuda", root=root)


def test_run_needs_staged_inputs(tmp_path):
    with pytest.raises(SystemExit, match="run `stage` first"):
        run_group(tmp_path, "detect")


def test_cli_help_runs_without_detection_stack():
    out = subprocess.run([sys.executable, "-m", "bb_hpc.benchmarks", "--help"], capture_output=True, text=True,
                         cwd=REPO.parent)
    assert out.returncode == 0 and "summarize" in out.stdout


# --------------------------------------------------------------------------- #
# summaries
# --------------------------------------------------------------------------- #
def _t(**kw):
    base = dict(run_id="g1", stage="detect", device="cpu", host="h", n_workers="2", kind="unit", purpose="timed",
                success="1", cam_type="hive", load_group="half", input_seconds="60", tot_per_frame="", tagged_per_frame="")
    return {**base, **{k: str(v) for k, v in kw.items()}}


def test_summary_averages_repeats_then_takes_medians_and_separates_rates(tmp_path):
    rows = [_t(unit_id="a", rep=1, wall_s=100), _t(unit_id="a", rep=2, wall_s=140),
            _t(unit_id="b", rep=1, wall_s=110), _t(unit_id="b", rep=2, wall_s=110),
            _t(unit_id="c", rep=1, wall_s=500, load_group="high"),
            _t(unit_id="a", rep=1, wall_s=1, kind="warmup"), _t(unit_id="a", rep=1, wall_s=1, purpose="pilot"),
            _t(unit_id="a", rep=1, wall_s=1, purpose="probe"), _t(unit_id="b", rep=3, wall_s=1, success=0)]
    write_csv(tmp_path / "timings.csv", rows)
    write_csv(tmp_path / "groups.csv", [dict(group_id="g1", stage="detect", device="cpu", n_workers=2, elapsed_s=600)])
    wl = {"camera_hours_per_day": 48, "videos_per_camera_hour": 60}
    out = summary.summarize(tmp_path, wl, quiet=True)
    assert out["excluded"] == {"kind=warmup": 1, "purpose=pilot": 1, "purpose=probe": 1, "failed": 1}
    half = next(s for s in out["stages"] if s["load_group"] == "half")
    assert half["wall_s_median"] == pytest.approx(115)  # median of unit means 120 and 110
    (g,) = out["groups"]
    assert g["measured_rate"] == pytest.approx(5 * 60 / 600)  # all recorded seconds / elapsed
    assert g["median_rate_half"] == pytest.approx(2 * 60 / 110)  # n_workers * 60 s / median 110 s
    assert g["units_failed"] == 1
    est = next(e for e in out["estimates"] if e["load_group"] == "half")
    assert est["processes"] == pytest.approx(48 * 60 * 115 / 86400)


def test_rpi_estimates_use_clip_scenarios():
    stages = [dict(stage="rpi", device="cpu", host="h", n_workers=1, cam_type="exit", load_group="half", wall_s_median=30.0)]
    est = summary.estimates(stages, {"clips_per_day": {"exit": {"median_day": 2880, "max_day": 5760}}})
    assert {e["scenario"]: e["processes"] for e in est} == {"median_day": 1.0, "max_day": 2.0}


# --------------------------------------------------------------------------- #
# the Measuring Behavior 2027 example
# --------------------------------------------------------------------------- #
def test_example_regenerates_table1(tmp_path):
    out = subprocess.run([sys.executable, str(EXAMPLE / "make_table1.py"), "--out", str(tmp_path)],
                         capture_output=True, text=True, cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    table = {r["quantity"]: r for r in read_csv(tmp_path / "table1.csv")}
    differ = {q for q, r in table.items() if r["status"] != "ok"}
    # documented in the example README: the total rounds to 7 (not 7--8), the speed-up is 8.5--8.9
    assert differ == {"total_gpu_plus_cpu_cores_per_hive", "cpu_over_gpu_speed"}
    assert float(table["detect_cpu_s_per_video"]["computed_low"]) == pytest.approx(1240.3, abs=0.05)
    assert float(table["export_s_per_camera_hour"]["computed_high"]) == pytest.approx(167.566, abs=0.001)


def test_example_files_hold_no_absolute_paths_or_host_names():
    for p in EXAMPLE.rglob("*"):
        if p.is_file() and p.suffix in (".csv", ".json", ".md"):
            text = p.read_text()
            for bad in ("/mnt/", "/home/", "cirrus", "thria", "trove"):
                assert bad not in text, f"{bad} in {p.relative_to(EXAMPLE)}"


def test_example_settings_load():
    from bb_hpc.benchmarks.common import load_settings
    s = load_settings(EXAMPLE / "settings.json")
    assert s["workload"]["camera_hours_per_day"] == 48
    assert s["thread_env"]["rpi"]["MALLOC_ARENA_MAX"] == "2"
    json.dumps(s)


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #
def test_validate_reports_counts_failures_and_exact_tables(tmp_path):
    from bb_hpc.benchmarks.validate import validate
    ref, bench = tmp_path / "ref", tmp_path / "bench"
    for p in (ref / "a.bbb", ref / "b.bbb", bench / "runs/g/a.bbb", bench / "runs/g/b.bbb"):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(p.name)
    write_csv(bench / "manifest.csv", [
        dict(unit_id="A", unit_type="hive_video", reference_output="a.bbb"),
        dict(unit_id="B", unit_type="hive_video", reference_output="b.bbb"),
        dict(unit_id="C", unit_type="hive_video", reference_output="")])
    t = dict(run_id="g", stage="detect", device="cpu", rep=1, kind="unit", purpose="timed", success=1,
             input_seconds=60)
    write_csv(bench / "timings.csv", [
        dict(t, unit_id="A", output_path="runs/g/a.bbb"), dict(t, unit_id="B", output_path="runs/g/b.bbb"),
        dict(t, unit_id="C", output_path="runs/g/a.bbb"), dict(t, unit_id="A", success=0, output_path=""),
        dict(t, unit_id="A", kind="batch", output_path="")])
    counts = {"runs": {"frames": 10, "tag_detections": 1001}, "ref": {"frames": 10, "tag_detections": 1000}}

    def fake_counts(p):
        c = dict(counts["runs" if "runs" in str(p) else "ref"])
        if Path(p).name == "b.bbb":
            c["tag_detections"] = 1000
        return c
    out = validate(bench, ref, counters={"detect": fake_counts})
    by_unit = {(r["unit_id"], r["check"]): r for r in out}
    assert by_unit[("A", "counts")]["exact"] == 0
    assert by_unit[("A", "counts")]["max_rel_diff"] == pytest.approx(0.001)
    assert by_unit[("B", "counts")]["exact"] == 1
    assert by_unit[("C", "no reference")]["exact"] == ""
    assert by_unit[("A", "no output (failed unit)")]["exact"] == 0
    assert len(out) == 4  # the batch row is not an output


def test_tables_equal_compares_values_in_row_order(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    from bb_hpc.benchmarks.validate import tables_equal
    df = pd.DataFrame({"t": [1, 2, 2], "x": [0.5, 1.5, 1.5]})  # repeated rows are kept, not dropped
    df.to_parquet(tmp_path / "a.parquet")
    df.to_parquet(tmp_path / "b.parquet")
    df.iloc[[1, 0, 2]].to_parquet(tmp_path / "c.parquet")
    df.iloc[:2].to_parquet(tmp_path / "d.parquet")
    assert tables_equal(tmp_path / "a.parquet", tmp_path / "b.parquet")
    assert not tables_equal(tmp_path / "a.parquet", tmp_path / "c.parquet")
    assert not tables_equal(tmp_path / "a.parquet", tmp_path / "d.parquet")
