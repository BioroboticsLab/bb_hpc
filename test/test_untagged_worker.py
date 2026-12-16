"""Integration with the runtime's two trained models and real .bbb files."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_tracking_populations(tmp_path):
    models = Path(os.environ.get("CONDA_PREFIX", sys.prefix)) / "pipeline_models"
    if not (models / "tracklet_model_8.json").is_file():
        pytest.skip("requires the tracking deployment models")
    # Other repository tests install fake bb_binary modules in the pytest process.
    subprocess.run([sys.executable, __file__, str(tmp_path)], check=True)


def exercise(root):
    from datetime import datetime, timedelta, timezone

    from unittest.mock import patch

    import bb_binary
    from bb_tracking import repository_tracker
    import dill
    from bb_hpc.src.fileinfo import is_dill_file_valid_deep
    from bb_hpc.src.jobfunctions import job_for_tracking

    start = datetime(2026, 9, 2, tzinfo=timezone.utc)
    repository = bb_binary.Repository(str(root / "repo"))
    container = bb_binary.common.bbb.FrameContainer.new_message()
    container.camId = 2
    container.fromTimestamp = start.timestamp()
    container.toTimestamp = start.timestamp() + 1
    for i, frame in enumerate(container.init("frames", 7)):
        frame.timestamp = start.timestamp() + i / 6
        frame.id = i + 1
        tag = frame.init("detectionsDP", 1)[0]
        tag.xpos, tag.ypos = 100, 200
        tag.decodedId = [255] * 12
        if i not in (2, 6):
            for j, bee in enumerate(frame.init("detectionsBees", 3)):
                bee.idx = j
                bee.xpos, bee.ypos = 10 + 500 * j, 100
                bee.type = ("untagged", "upsideDown", "inCell")[j]
    repository.add(container)

    def run(name, begin, end, **kwargs):
        folder = root / name
        folder.mkdir()
        with patch.object(repository_tracker, "RepositoryTracker", wraps=repository_tracker.RepositoryTracker) as tracker:
            job_for_tracking(str(root / "repo"), str(folder), str(root), begin, end, 2, **kwargs)
        tracker_args = tracker.call_args.kwargs
        threshold = kwargs.get("tracklet_join_threshold", 0.4 if kwargs.get("untagged") else 0.5)
        assert tracker_args["track_kwargs"]["max_cost"] == pytest.approx(1 - threshold)
        assert tracker_args["tracklet_kwargs"]["max_cost"] == pytest.approx(0.4)
        import numpy as np
        transform = tracker_args["homography_fn"](2, begin)
        scale = kwargs.get("mm_per_pixel", 432 / 4833)
        np.testing.assert_allclose(transform, np.diag([scale, scale, 1]))
        speed = kwargs.get("tracklet_speed_limit_mm_s", 30)
        assert tracker_args["tracklet_kwargs"]["max_distance_per_second"] == speed
        assert tracker_args["track_kwargs"]["max_distance_per_second"] == pytest.approx(2 * speed / 3)
        assert tracker_args["track_kwargs"]["max_seconds_gap"] == kwargs.get("max_seconds_gap", 4)
        output, = folder.glob("*.dill")
        assert is_dill_file_valid_deep(str(output), allow_empty_batch=bool(kwargs.get("untagged")))
        batches = []
        with output.open("rb") as stream:
            while stream.tell() < output.stat().st_size:
                batches.append(dill.load(stream))
        return batches

    end = start + timedelta(seconds=2)
    tagged = run("tagged", start, end)
    assert {row[7] for batch in tagged for row in batch} == {1}
    assert {(r[3], r[4], len(r)) for batch in tagged for r in batch} == {(100, 200, 11)}
    run("tagged-custom", start, end, mm_per_pixel=0.12)
    untagged = run("untagged", start, end, untagged=True, tracklet_join_threshold=0.45, mm_per_pixel=0.12,
                   tracklet_speed_limit_mm_s=45, max_seconds_gap=2)
    rows = [row for batch in untagged for row in batch]
    assert {(r[3], r[4]) for r in rows} == {(10, 100), (510, 100), (1010, 100)}
    assert len(rows) == 15
    assert {row[7] for row in rows} == {2, 3, 4}
    assert all(row[2] is not None and row[9:] == (None, None) for row in rows)
    assert run("empty", start + timedelta(seconds=1), end, untagged=True) == [[]]
    with pytest.raises(SystemExit):
        run("missing", end, end + timedelta(seconds=1), untagged=True)
    assert list((root / "missing").iterdir()) == []

    reader = repository_tracker.data_walker.iterate_bb_binary_repository

    def broken_reader(*args, **kwargs):
        yield next(reader(*args, **kwargs))
        raise OSError("broken input")

    with patch.object(repository_tracker.data_walker, "iterate_bb_binary_repository", broken_reader):
        with pytest.raises(SystemExit):
            run("broken", start, end, untagged=True)
    assert list((root / "broken").iterdir()) == []


if __name__ == "__main__":
    exercise(Path(sys.argv[1]))
