"""Processing benchmarks for the bb_hpc worker functions.

    python -m bb_hpc.benchmarks stage     --manifest M.csv --source-root DIR --bench BENCH
    python -m bb_hpc.benchmarks run       --bench BENCH --stage detect --device cpu --workers 1 --reps 1
    python -m bb_hpc.benchmarks validate  --bench BENCH --reference-root DIR
    python -m bb_hpc.benchmarks summarize --bench BENCH [--settings S.json] [--out DIR]
    python -m bb_hpc.benchmarks env

See benchmarks/README.md.
"""
import argparse
import json

from .common import PURPOSES, STAGES, UNIT_TYPE, load_settings


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bb_hpc.benchmarks", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("stage", help="copy inputs to local disk and freeze the manifest")
    p.add_argument("--manifest", required=True, help="input manifest CSV (input_path relative to --source-root)")
    p.add_argument("--source-root", required=True, help="directory the manifest's input_path values are relative to")
    p.add_argument("--bench", required=True, help="benchmark directory (created if missing)")
    p.add_argument("--unit-types", nargs="*", choices=sorted(set(UNIT_TYPE.values())), help="stage only these")
    p.add_argument("--check", action="store_true", help="verify existing staged inputs, copy nothing")
    p.add_argument("--settings", help="settings JSON (hour_minutes)")

    p = sub.add_parser("run", help="time one stage with N concurrent worker processes")
    p.add_argument("--bench", required=True)
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                   help="cuda only for detect and rpi; a run stops if the device is not available")
    p.add_argument("--units", nargs="*", help="unit ids (default: all units of the stage's type)")
    p.add_argument("--load-groups", nargs="*", help="only units with these load_group values")
    p.add_argument("--reps", type=int, default=1, help="repetitions of each unit")
    p.add_argument("--workers", type=int, default=1, help="concurrent worker processes")
    p.add_argument("--cores", help="comma-separated logical CPUs; worker i is pinned to cores[i %% n] (Linux)")
    p.add_argument("--purpose", default="timed", choices=PURPOSES,
                   help="pilot and probe rows are kept but never summarized")
    p.add_argument("--tag", default="", help="free label stored with every row")
    p.add_argument("--hour-minutes", type=int, help="shorter camera-hour windows (e.g. 10 for a pilot)")
    p.add_argument("--settings", help="settings JSON")

    p = sub.add_parser("validate", help="compare outputs with reference outputs")
    p.add_argument("--bench", required=True)
    p.add_argument("--reference-root", required=True, help="directory reference_output paths are relative to")

    p = sub.add_parser("summarize", help="summary tables and resource estimates (standard library only)")
    p.add_argument("--bench", required=True)
    p.add_argument("--settings", help="settings JSON with a workload section for estimates")
    p.add_argument("--out", help="output directory (default: --bench)")

    sub.add_parser("env", help="print the hardware and software record")

    a = ap.parse_args(argv)
    if a.cmd == "stage":
        from .staging import stage
        stage(a.manifest, a.source_root, a.bench, a.unit_types, a.check,
              load_settings(a.settings)["hour_minutes"])
    elif a.cmd == "run":
        from .run import run_group
        cores = [int(c) for c in a.cores.split(",")] if a.cores else None
        row = run_group(a.bench, a.stage, a.device, a.units, a.load_groups, a.reps, a.workers, cores,
                        a.tag, a.purpose, a.settings, a.hour_minutes)
        return 1 if row["rc"] else 0
    elif a.cmd == "validate":
        from .validate import validate
        validate(a.bench, a.reference_root)
    elif a.cmd == "summarize":
        from .summary import summarize
        summarize(a.bench, load_settings(a.settings)["workload"], a.out)
    elif a.cmd == "env":
        from .env_record import record_env
        print(json.dumps(record_env(), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
