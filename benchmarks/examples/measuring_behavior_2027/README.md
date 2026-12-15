# Measuring Behavior 2027: processing benchmark

Settings, input manifest and measured results behind Table 1 of the Measuring Behavior 2027
paper on the BeesBook processing workflow (Berlin 2026 recordings). The recordings are
not public. The files here are enough to regenerate the table, not to rerun the timing.

## Regenerate Table 1

```bash
python benchmarks/examples/measuring_behavior_2027/make_table1.py
```

Python 3.9 or later, standard library only. It prints each quantity of Table 1 and of the
related text next to the manuscript value (`table1_manuscript.csv`) and marks whether the
computed value rounds to it. `--out DIR` also writes `table1.csv` and the generic summaries.
Its docstring lists which result rows enter each number and the per-hive formulas.

Expected: 26 of 28 quantities match. Two differ (see Notes).

## Contents

| Path | Content |
|---|---|
| `settings.json` | thread settings per stage (the 2026 Slurm exports, one CPU per job), worker parameters, workload per hive |
| `manifest.csv` | the 24 input units: 10 one-minute hive videos, 12 thirty-second feeder/exit clips, 2 camera-hours. Paths are relative to the recording root of the 2026 season; `used_in` names the result sets that used each unit; `reference_output` is the archived production output used for validation |
| `hour_files.csv` | the 130 bb_binary listings of the two camera-hours (122 files, 8 boundary links) |
| `workload/pi_clips_per_camday.csv` | feeder and exit clips per camera and day, Berlin 2026 (cameras A–D, one feeder and one exit camera per hive) |
| `results/hive_detection/` | workstation B (i7-14700K, RTX 4060 8 GB), 8 Dec 2026: groups of concurrent single-core detection processes |
| `results/clips_tracking/` | workstation A (i7-13700K, RTX 3050 8 GB), 7 Dec 2026: hive detection, feeder/exit detection and tracking in six parallel single-core lanes |
| `results/detection_export/` | workstation A, 15 Dec 2026: detection export rerun, one lane, three repetitions |
| `table1_manuscript.csv` | the values printed in the manuscript and their precision |
| `make_table1.py` | regenerates the table from the files above |
| `prepare_from_paper_folder.py` | how these files were derived from the lab's private benchmark folders (provenance; not needed to regenerate) |

Each result set has `timings.csv`, `validation.csv` and `env.json`, and the hive detection
set also `groups.csv`. Their columns follow [the tool's outputs](../../README.md#outputs), with
`lanes` (number of parallel lanes) added. The original scripts stamped each row when the unit
finished, so `started_utc` is empty and `finished_utc` holds that stamp.

## What the table uses

| Stage | Rows | Manuscript |
|---|---|---|
| Hive detection | `hive_detection`, groups `cpu_N5` (10 videos once each) and `gpu_N5` (10 videos five times each), five concurrent processes, medians over all per-video times of a density | 1,240–1,340 s CPU, 139–158 s GPU |
| Feeder and exit detection | `clips_tracking`, rpi `kind=unit`; three repetitions per clip averaged, then the median over the three clips of a group | 31–48 s CPU, 23–24 s GPU |
| Tracking | `clips_tracking`, the two full camera-hours; the ten-minute pilot is excluded | 340–530 s |
| Detection export | `detection_export`, mean of three repetitions per camera-hour | 81–168 s |

Excluded from every number: warm-ups and batch rows (feeder/exit), pilots, the memory
probes `memcheck_N6` (six processes did not fit on the GPU; three of six failed) and
`memcheck_N5`, and the single-process GPU group `gpu_N1` (kept as a reference: 100–114 s per video).
The hive-detection rows in `clips_tracking` (one process per lane on workstation A) are
historical and not used in the table.

Per hive: two cameras recording continuously, 48 camera-hours per day.
- CPU cores = units per day × seconds per unit ÷ 86,400, with 2,880 hive videos and 48
  camera-hours per day. The lower value uses the lower density, the upper the higher.
- Feeder and exit clips per hive and day: the Berlin totals of all four hives divided by
  four, per camera type, on the median day (lower value) and on the day with most clips of
  that type (upper value), on days on which both types recorded. CPU times are used in both
  columns of the table.
- GPU + CPU: the five GPU processes of the measured configuration, one CPU core each,
  plus feeder/exit detection, tracking and export on CPU cores.
- Hive detection on the GPU: `gpu_N5` processed 2.00 video seconds per second over the
  whole group, start-up included (total video duration ÷ group elapsed time). The
  density-specific 2.2 and 1.9 are estimates: 5 × 59.8 s ÷ median seconds per video.

## Validation

Detection validation compared counts with the archived production outputs: tagged-bee
detections per hive video differed by at most 0.0031 % (CPU) and 0.0125 % (GPU). Feeder
and exit clips: detection row counts differed by at most 2 rows per clip (at most 0.041 %; 2,400–9,400 rows per clip).
Tracking: number of tracks and of track detections were equal for both camera-hours;
identities were not compared. Detection export: all six exports equal the archived tables
in all nine columns, row for row. Count agreement shows that outputs have the
expected size; it is not a proof of correctness.

## Provenance and historical values

Both workstations ran bb_hpc f1d32fb, bb_tracking 6e9a3a7 (benchmark checkout put first on
the path; the environment also had d424a24 installed, not used), bb_pipeline 2c6a80f and
bb_binary a72fc65 (see each `env.json`). A future bb_hpc release may differ; these values
describe the published run. New runs with the tools in this repository are separate
results and should not be mixed into these files.

The first detection-export timings (7 Dec 2026) are not included. Their staging held
regular copies of cross-boundary files, which the reader counted twice. The 15 Dec
rerun restored the links and used a single lane; the earlier run had tracking running
alongside, so the change in time is not due only to the restored links.

## Notes: differences from the manuscript

- GPU + CPU total: computed 6.55–7.39 cores per hive (5 host cores + 1.32–2.01 + 0.19–0.29
  + 0.045–0.093). Rounded to the nearest core that is 7–7; the manuscript's "7–8" is the
  range rounded up to whole cores. The CPU-only total (42.9–47.0) gives 43–47 either way.
- "About nine times faster on the GPU": computed 8.5–8.9 (lower and higher density).
- The upper feeder/exit value takes each camera type's busiest day, which are different
  days. The single busiest day (both types together) gives 1.98 instead of 2.01 cores; both
  print as 2.0.
- The generic `summarize` command reports medians of per-unit means: 139.2 and 158.3 s for
  `gpu_N5`, against 138.9 and 158.1 s over all per-video times used here. Both round to the
  printed values.

## Running an equivalent benchmark

The inputs listed in `manifest.csv` are the paper's inputs and are not distributed. To run the
same design on your own data, make a manifest with the same columns: five one-minute hive
videos at each of two bee densities, three feeder and three exit clips per density, and one
camera-hour of hive detections per density, with paths relative to your recording root.
Then, from the folder that contains the bb_hpc checkout:

```bash
S=bb_hpc/benchmarks/examples/measuring_behavior_2027/settings.json
python -m bb_hpc.benchmarks stage --manifest my_manifest.csv --source-root /data/recordings --bench ./bench
python -m bb_hpc.benchmarks run --bench ./bench --settings $S --stage detect --device cpu  --workers 5
python -m bb_hpc.benchmarks run --bench ./bench --settings $S --stage detect --device cuda --workers 5 --reps 5
python -m bb_hpc.benchmarks run --bench ./bench --settings $S --stage rpi --device cpu --reps 3
python -m bb_hpc.benchmarks run --bench ./bench --settings $S --stage track
python -m bb_hpc.benchmarks run --bench ./bench --settings $S --stage save_detect --reps 3
python -m bb_hpc.benchmarks summarize --bench ./bench --settings $S
```

Adjust `workload` in a copy of the settings to your cameras and clip counts. Use
`--purpose probe` to find how many GPU processes fit before the timed GPU group. Workers
pinned to cores (`--cores`, Linux) match the one-CPU jobs of the paper more closely; the paper
used one physical core per process.
