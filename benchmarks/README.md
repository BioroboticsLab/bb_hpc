# Processing benchmarks

Time the bb_hpc processing stages on your own recordings and hardware. The tools call the
same worker functions that production jobs run (`src/jobfunctions.py`), on local copies
of the inputs, one fresh output directory per run.

The settings, manifest and results of the Measuring Behavior 2027 paper are in
[examples/measuring_behavior_2027](examples/measuring_behavior_2027/README.md).

## Quick start

Run from the folder that contains the bb_hpc checkout (the commands import `bb_hpc`):

```bash
# 1. copy the inputs to local disk; reads only from --source-root
python -m bb_hpc.benchmarks stage --manifest my_manifest.csv --source-root /data/recordings --bench ./bench

# 2. time a stage: one worker process on the CPU, then five concurrent processes on a GPU
python -m bb_hpc.benchmarks run --bench ./bench --stage detect --device cpu
python -m bb_hpc.benchmarks run --bench ./bench --stage detect --device cuda --workers 5 --reps 5

# 3. optional: compare outputs with existing (e.g. production) outputs
python -m bb_hpc.benchmarks validate --bench ./bench --reference-root /data/recordings

# 4. summary tables and resources needed to keep pace with a workload
python -m bb_hpc.benchmarks summarize --bench ./bench --settings settings.json
```

A small first run: put one hive video, one feeder or exit clip and one camera-hour of
detections in the manifest, run each stage once with `--purpose pilot`, then repeat with
the units and repetitions you want to report.

## Prerequisites

- `summarize` and `stage`: Python 3.9 or later, standard library only. No GPU, models or
  BeesBook packages. Staging hive videos expects the Basler timestamp file (`.txt`) beside each video.
- `run`: the BeesBook processing environment that production uses: `bb_pipeline` with
  its models (hive detection, and feeder/exit detection with `bb_behavior`), `bb_binary`
  (export and tracking), `bb_tracking` with its models (tracking), ffmpeg, and PyTorch.
  Install it with the Docker image or the installation script named in the main README.
  Model files are found as in production (bb_pipeline's `config.ini`; bb_tracking via
  `$CONDA_PREFIX/pipeline_models`). For feeder clips with `model=polo`, the POLO model
  path comes from `config.ini`.
- `--device cuda` (hive and feeder/exit detection only): a CUDA build of PyTorch and a
  visible GPU. If torch sees no GPU, every worker stops before timing anything (exit code 3).
  `--device cpu` hides GPUs from the workers (`CUDA_VISIBLE_DEVICES=""`) and also refuses
  to run if torch still sees one.
- `validate`: `bb_binary` (hive detection), `dill` (tracking), `pyarrow` and `pandas`.
- `--cores`: Linux only. Without it, workers are not pinned; the operating system places them.

## Manifest

One CSV row per input unit. Paths are relative to `--source-root` (inputs) and
`--reference-root` (reference outputs).

| Column | Meaning |
|---|---|
| `unit_id` | unique id |
| `unit_type` | `hive_video` (detect), `camera_hour` (save_detect, track) or `pi_clip` (rpi) |
| `input_path` | video, clip, or for a camera-hour the bb_binary repository directory |
| `cam_id`, `utc_start` | camera-hour only: camera number and start of the hour (ISO, UTC) |
| `duration_s`, `frames` | recorded seconds and frames; `frames` of a video is checked against its timestamp file |
| `model` | pi_clip only: `polo` (POLO localizer) or `default` |
| `reference_output` | optional, for `validate`; for camera-hours `<tracks.dill> ; <detections.parquet>` |
| `load_group`, `cam_type`, `camera`, `tot_per_frame`, `tagged_per_frame` | optional descriptors, carried into results and summaries |

`stage` writes `BENCH/manifest.csv` (with `staged_path` relative to BENCH and the staged
size) and, for camera-hours, `BENCH/hour_files.csv`. It never overwrites a staged copy
that differs from the source; use a fresh BENCH.

### Camera-hours and boundary links

bb_binary stores a detection file under the 20-minute directory of its first frame. A file
that spans a 20-minute boundary is also listed in the next directory through a relative
symlink. On CIFS mounts that link can appear as a second regular file. The bb_binary reader
follows such links only in the first directory of the requested window and skips them
later, so a regular copy in a later directory is read twice. Staging keeps one regular file
per name in its primary directory, checks that every other copy is byte-identical, and
restores the others as relative symlinks; the link in the first directory of the hour is
kept, so the start of the hour is read. Conflicting copies and stale regular aliases are
rejected, and the source is never modified. Do not copy a staged repository with
link dereferencing. Repeated detection rows are not dropped: outputs must match production
as they are.

## Settings (JSON)

All keys are optional; see [the example settings](examples/measuring_behavior_2027/settings.json).

- `thread_env`: environment variables per stage, set before the worker imports anything
  (default: one OpenMP/MKL/TensorFlow thread). Match these to your production jobs.
- `detect`: `timestamp_format`, `video_file_type`, `num_threads`, passed to `job_for_process_videos`.
- `rpi`: `clahe`, `tag_pixel_diameter`, `fps`, `confidence_filter` and `polo` parameters,
  passed to `job_for_process_rpi_videos`.
- `hour_minutes`: camera-hour window length (default 60).
- `workload`: for estimates. `camera_hours_per_day`, `videos_per_camera_hour` (default 60),
  `gpu_host_cores_per_process` (default 1), and `clips_per_day`:
  `{"feeder": {"<scenario>": clips, ...}, "exit": {...}}`.

## What is timed

| Stage | Worker function | Unit | Timer |
|---|---|---|---|
| `detect` | `job_for_process_videos` | one hive video | the call for one video, to its return (.bbb closed). Each call builds the pipeline again, as in production, so model loading is included; it is also reported as `model_build_s` |
| `save_detect` | `job_for_save_detect_chunk` | one camera-hour | the call for one hour, to the written Parquet |
| `track` | `job_for_tracking_chunk` | one camera-hour | the call for one hour, to the written tracks |
| `rpi` | `job_for_process_rpi_videos` | one clip | one call per set of clips (row `kind=batch`); a copy of the first clip goes first (`kind=warmup`, absorbs model load and CUDA start-up); each clip is timed around `detect_markers_in_video` (`kind=unit`); the Parquet write is outside the clip time |

Wall time is `time.perf_counter`; CPU time and peak memory come from `getrusage` of the
worker and its children (ffmpeg). Reading shared storage is not timed, because inputs
are staged first.

`run` starts `--workers` processes at once. Units × repetitions are dealt round-robin;
repetition *k* takes the units rotated by *k*-1. So `--workers 5 --reps 5` gives every
process each unit once when the number of units is a multiple of five (as with ten
videos), and `--reps 1` splits the units across processes. `--cores` needs at least one
core per worker.

## Outputs

| File | Content |
|---|---|
| `runs/<group_id>/` | fresh per `run`: outputs per worker (`w<i>/`), worker logs, `env.json`, `gpu.csv` (nvidia-smi samples, if present) |
| `timings.csv` | one row per unit, warm-up, batch or failure: `wall_s`, `cpu_s`, `maxrss_mb`, `model_build_s`, `gpu_peak_mb`, inputs, outputs, `success`, `error`, `purpose`, `worker`, `n_workers`, core and affinity |
| `groups.csv` | one row per `run`: workers, start and end, `elapsed_s`, exit codes (`rc` is the first non-zero one; negative = killed by a signal, e.g. out of memory), units expected and recorded, GPU utilization and memory |
| `validation.csv` | from `validate` |
| `summary_*.csv`, `estimates.csv` | from `summarize` |

`env.json` records CPU, memory, GPU, Python, package versions and VCS commits of the
`bb_*` packages, the bb_hpc commit (`+dirty` if modified) and model checksums. It omits
environment variables and full package lists. Check it before publishing.

## Reading the results

- Only rows with `kind=unit`, `purpose=timed` and `success=1` enter summaries. Warm-ups,
  batch rows, pilots (`--purpose pilot`), memory or capacity probes (`--purpose probe`) and
  failed units are kept in `timings.csv` and counted as excluded.
- Repetitions of a unit are averaged before the median over units.
- Times measured with different numbers of concurrent workers or on different hosts are
  summarized separately.
- Two throughput figures per group: `measured_rate` is the recorded seconds of all
  successful units divided by the group's elapsed time, including start-up and model
  loading; `median_rate_<load_group>` is workers × median recorded seconds per unit ÷
  median wall time, a steady-state estimate.
- Estimates: processes = units per day × seconds per unit ÷ 86,400. A CPU process is one
  core; a GPU process also uses `gpu_host_cores_per_process` cores.
- `validate` compares counts (frames and tag detections; tracks and track detections;
  rows), and whole tables for detection export. Equal counts show that outputs have the
  expected size, not that they are correct, and tracking compares no identities.
