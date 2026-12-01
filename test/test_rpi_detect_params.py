#!/usr/bin/env python3
"""
Hermetic tests for the RPi detection parameters (no bb_behavior/pipeline needed).

Covers:
- src/rpi_params.py: defaults, settings override, env round trip, env precedence
- job_for_process_rpi_videos forwards tag_pixel_diameter / fps / confidence_filter
  to bb_behavior.tracking.detect_markers_in_video, and uses the historical
  values (60.0 / 10 / 0.001) when none are given
- running_k8s/run_rpi_videos.py reads the RPI_* env vars and passes them on

Run directly:  python test/test_rpi_detect_params.py
Or via pytest:  pytest test/test_rpi_detect_params.py
"""
import importlib
import os
import sys
import tempfile
import types
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO.parent))

# --------------------------------------------------------------------------- #
# Fakes: bb_behavior.tracking records the kwargs it was called with.
# --------------------------------------------------------------------------- #
CALLS = []


class _FakeDF:
    def __init__(self):
        self.cols = {}

    def __setitem__(self, k, v):
        self.cols[k] = v

    def to_parquet(self, path):
        Path(path).write_bytes(b"fake")


def _fake_detect_markers_in_video(videofile, **kw):
    CALLS.append(kw)
    return None, _FakeDF()


_bb = types.ModuleType("bb_behavior")
_bb_tracking = types.ModuleType("bb_behavior.tracking")
_bb_tracking.detect_markers_in_video = _fake_detect_markers_in_video
_bb.tracking = _bb_tracking
sys.modules["bb_behavior"] = _bb
sys.modules["bb_behavior.tracking"] = _bb_tracking

try:
    import pandas  # noqa: F401
except ImportError:  # only pd.DataFrame is touched, and only when detect returns None df
    _pd = types.ModuleType("pandas")
    _pd.DataFrame = _FakeDF
    sys.modules["pandas"] = _pd

from bb_hpc.src import rpi_params as R  # noqa: E402
from bb_hpc.src.jobfunctions import job_for_process_rpi_videos  # noqa: E402

ENV_VARS = ("RPI_TAG_PIXEL_DIAMETER", "RPI_FPS", "RPI_CONFIDENCE_FILTER")
HISTORICAL = {"tag_pixel_diameter": 60.0, "fps": 10, "confidence_filter": 0.001}


def _make_video(d):
    p = Path(d) / "exit1_2026-06-22-10-00-00.h264"
    p.write_bytes(b"")
    return str(p)


# --------------------------------------------------------------------------- #
# rpi_params helpers
# --------------------------------------------------------------------------- #
def test_defaults_match_historical_values():
    assert R.RPI_DETECT_DEFAULTS == HISTORICAL
    assert R.rpi_detect_params({}) == HISTORICAL
    assert R.rpi_detect_params(None) == HISTORICAL


def test_settings_override_and_cast():
    got = R.rpi_detect_params({"tag_pixel_diameter": 45, "fps": "6", "confidence_filter": 0.1,
                               "use_clahe": True})
    assert got == {"tag_pixel_diameter": 45.0, "fps": 6, "confidence_filter": 0.1}
    assert isinstance(got["tag_pixel_diameter"], float) and isinstance(got["fps"], int)


def test_env_round_trip_and_precedence():
    params = {"tag_pixel_diameter": 45.0, "fps": 6, "confidence_filter": 0.25}
    env = R.rpi_detect_params_to_env(params)
    assert set(env) == set(ENV_VARS)
    assert R.rpi_detect_params_from_env(env, HISTORICAL) == params
    # missing / empty env var -> fallback
    partial = {"RPI_FPS": "6", "RPI_CONFIDENCE_FILTER": "  "}
    assert R.rpi_detect_params_from_env(partial, HISTORICAL) == {
        "tag_pixel_diameter": 60.0, "fps": 6, "confidence_filter": 0.001}


# --------------------------------------------------------------------------- #
# job function
# --------------------------------------------------------------------------- #
def _forwarded(call):
    return {k: call[k] for k in HISTORICAL}


def test_job_function_uses_historical_defaults():
    CALLS.clear()
    with tempfile.TemporaryDirectory() as d:
        vid = _make_video(d)
        job_for_process_rpi_videos(video_paths=[vid], clahe=True)
        assert Path(vid.replace(".h264", "-detections-c.parquet")).exists()
    assert len(CALLS) == 1
    assert _forwarded(CALLS[0]) == HISTORICAL


def test_job_function_forwards_custom_values():
    CALLS.clear()
    with tempfile.TemporaryDirectory() as d:
        job_for_process_rpi_videos(video_paths=[_make_video(d)], clahe=False,
                                   tag_pixel_diameter=45.0, fps=6, confidence_filter=0.2)
    assert _forwarded(CALLS[0]) == {"tag_pixel_diameter": 45.0, "fps": 6, "confidence_filter": 0.2}


# --------------------------------------------------------------------------- #
# k8s/docker runner
# --------------------------------------------------------------------------- #
def _load_runner(env):
    saved = {k: os.environ.get(k) for k in ENV_VARS}
    try:
        for k in ENV_VARS:
            os.environ.pop(k, None)
        os.environ.update(env)
        sys.modules.pop("bb_hpc.running_k8s.run_rpi_videos", None)
        return importlib.import_module("bb_hpc.running_k8s.run_rpi_videos")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_runner_reads_env_and_passes_it_on():
    runner = _load_runner({"RPI_TAG_PIXEL_DIAMETER": "45", "RPI_FPS": "6",
                           "RPI_CONFIDENCE_FILTER": "0.2"})
    assert runner.DETECT_PARAMS == {"tag_pixel_diameter": 45.0, "fps": 6, "confidence_filter": 0.2}

    seen = {}
    runner.job_for_process_rpi_videos = lambda videos, **kw: seen.update(kw)
    with tempfile.TemporaryDirectory() as d:
        fl = Path(d) / "videos_0.txt"
        fl.write_text(_make_video(d) + "\n")
        argv = sys.argv
        sys.argv = ["run_rpi_videos.py", str(fl)]
        try:
            runner.main()
        finally:
            sys.argv = argv
    assert _forwarded(seen) == {"tag_pixel_diameter": 45.0, "fps": 6, "confidence_filter": 0.2}


def test_runner_without_env_falls_back_to_settings_or_defaults():
    runner = _load_runner({})
    try:
        from bb_hpc import settings
        expected = R.rpi_detect_params(getattr(settings, "rpi_detect_settings", {}))
    except Exception:
        expected = HISTORICAL
    assert runner.DETECT_PARAMS == expected


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(fns)} passed")
