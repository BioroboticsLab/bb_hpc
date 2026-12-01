#!/usr/bin/env python3
import argparse, json, os, subprocess
from pathlib import Path
from datetime import datetime, timezone, timedelta

from bb_hpc import settings
from bb_hpc.src.generate import generate_jobs_rpi_detect
from bb_hpc.src.rpi_params import (
    rpi_detect_params, rpi_detect_params_to_env, format_rpi_detect_params,
)
from bb_hpc.running_k8s.k8s_utils import resolve_workers, apply_workers_env, job_ttl_spec


def parse_args():
    now = datetime.now(timezone.utc)
    today = now.strftime("%Y%m%d")
    yesterday = (now - timedelta(days=1)).strftime("%Y%m%d")

    p = argparse.ArgumentParser(description="Submit RPi detect shards to Kubernetes")
    p.add_argument(
        "--dates",
        nargs="+",
        default=[yesterday, today],
        help="YYYYMMDD strings (UTC). Default: yesterday & today.",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Workers per pod (or per GPU, if the RPi resources request one). Overrides "
             "rpi_detect_settings['workers_per_pod'/'workers_per_gpu'] and the global k8s env.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Write filelists & Job spec, but do not kubectl apply.",
    )
    return p.parse_args()


def map_local_to_hpc(paths, local_root: Path, hpc_root: Path):
    """Translate absolute local paths to the equivalent HPC paths (for inside the Pod)."""
    out = []
    for p in paths:
        p = Path(p)
        try:
            rel = p.relative_to(local_root)
            out.append(str(hpc_root / rel))
        except ValueError:
            # Not under local_root; leave as-is (rare)
            out.append(str(p))
    return out


def write_filelist(dir_host: Path, idx: int, videos_hpc):
    dir_host.mkdir(parents=True, exist_ok=True)
    f = dir_host / f"videos_{idx:05d}.txt"
    with open(f, "w") as out:
        out.write("\n".join(videos_hpc))
    return f


def make_indexed_job(job_name: str, completions: int, parallelism: int,
                     filelist_dir_pod: str, runner_path: str, use_clahe: bool,
                     model_type: str = "default", polo_config: dict = None,
                     workers: int = None, detect_params: dict = None):
    """
    Build a single Job with Indexed completions.
    Each Pod computes: FILELIST=.../videos_${JOB_COMPLETION_INDEX}.txt
    and then runs N shard workers in parallel (same pattern as detect submit).
    """
    k = settings.k8s

    # Env passed via Kubernetes (includes your PYTHONPATH, threading flags, etc.)
    env_list = [{"name": k_, "value": str(v_)} for k_, v_ in k.get("env", {}).items()]
    # Prefer CPU-only resources for RPi if provided
    resources = k.get("resources_rpi", k["resources"])

    # Add CLAHE switch for the runner (runner reads RPI_CLAHE)
    env_list.append({"name": "RPI_CLAHE", "value": "1" if use_clahe else "0"})
    # Detection parameters from settings.rpi_detect_settings (runner reads RPI_*)
    for name, value in rpi_detect_params_to_env(detect_params or rpi_detect_params({})).items():
        env_list.append({"name": name, "value": value})

    # Add model type and POLO config if needed
    env_list.append({"name": "RPI_MODEL_TYPE", "value": model_type})
    if model_type == "polo" and polo_config:
        env_list.append({"name": "POLO_MODEL_PATH", "value": polo_config["polo_model_path"]})
        env_list.append({"name": "POLO_ATTRIBUTES_PATH", "value": polo_config["attributes_path"]})
        env_list.append({"name": "POLO_CONFIDENCE_THRESHOLD", "value": str(polo_config.get("confidence_threshold", 0.5))})
        env_list.append({"name": "POLO_IMGSZ", "value": str(polo_config.get("imgsz", 640))})
        env_list.append({"name": "POLO_NMS_RADIUS", "value": str(polo_config.get("nms_radius", 30))})

    # Choose worker env var based on whether this job requests GPUs
    def _has_gpu(res_block: dict) -> bool:
        for k2 in ("requests", "limits"):
            gpu = res_block.get(k2, {}).get("nvidia.com/gpu")
            if gpu is None:
                continue
            try:
                if float(gpu) > 0:
                    return True
            except Exception:
                if str(gpu).strip() not in ("0", "", "None"):
                    return True
        return False

    workers_env_var = "WORKERS_PER_GPU" if _has_gpu(resources) else "WORKERS_PER_POD"

    # Resolve the chosen workers var: CLI > rpi_detect_settings > global env > k8s["job"] > 2
    n_workers = resolve_workers(workers_env_var, workers, settings.rpi_detect_settings)
    env_list = apply_workers_env(env_list, workers_env_var, n_workers)

    # Bash payload:
    # - double the braces around any Bash ${...} usage so Python doesn't try to format them
    bash = f"""\
set -euo pipefail

# Activate conda env
if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  source /opt/conda/etc/profile.d/conda.sh
else
  eval "$(/opt/conda/bin/conda shell.bash hook)" || true
fi
conda activate beesbook || true

# Ensure conda libs are visible
export LD_LIBRARY_PATH="/opt/conda/envs/beesbook/lib:${{LD_LIBRARY_PATH:-}}"

# Pick filelist for this completion index
idx="${{JOB_COMPLETION_INDEX:-0}}"
printf -v idx5 "%05d" "$idx"
fl="{filelist_dir_pod}/videos_${{idx5}}.txt"
echo "JOB_COMPLETION_INDEX=$idx -> filelist=$fl"

# ---- Run N workers in parallel on this Pod ----
WORKERS="${{{workers_env_var}:-2}}"
echo "{workers_env_var}=${{WORKERS}}"

tmpd="$(mktemp -d)"
# Split the filelist into N shards (line-balanced)
split -n "l/${{WORKERS}}" -d -a 2 "$fl" "${{tmpd}}/shard_"

pids=()
for shard in "${{tmpd}}"/shard_*; do
  echo "Starting worker on shard: $shard"
  python -u {runner_path} "$shard" &
  pids+=($!)
done

# Wait & propagate failure if any
rc=0
for p in "${{pids[@]}}"; do
  if ! wait "$p"; then
    rc=1
  fi
done
exit $rc
"""

    pod_spec = {
        "restartPolicy": "Never",
        "imagePullSecrets": [{"name": k["image_pull_secret"]}],
        "containers": [{
            "name": "rpi-detect",
            "image": k["image"],
            "command": ["bash", "-lc", bash],
            "resources": resources,
            "env": env_list,
            "volumeMounts": k["volume_mounts"],
            "tty": True,
            "stdin": True,
        }],
        "volumes": k["volumes"],
    }
    if k.get("affinity"):
        pod_spec["affinity"] = k["affinity"]

    job = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": job_name,
            "namespace": k["namespace"],
            "labels": {
                "app": "rpi-detect",
                "bbhpc": "rpi-detect-indexed",
            },
        },
        "spec": {
            "backoffLimit": int(k["job"].get("backoff_limit", 1)),
            **job_ttl_spec(),
            "completions": int(completions),
            "parallelism": int(min(max(1, parallelism), max(1, completions))),
            "completionMode": "Indexed",
            "template": {
                "metadata": {
                    "labels": {
                        "app": "rpi-detect",
                        "bbhpc": "rpi-detect-indexed",
                        "job-name": job_name,
                    }
                },
                "spec": pod_spec
            }
        }
    }
    return job


def main():
    args = parse_args()

    # ---------- derive paths ----------
    # Use LOCAL roots to enumerate work; convert to HPC paths for filelists so the Pod sees the right paths.
    video_local = Path(settings.pi_videodir_local)
    video_hpc   = Path(settings.pi_videodir_hpc)

    # Per-camera model rules (backward compatible: default to empty)
    cam_model_rules = getattr(settings, "cam_model_rules", {}) or {}
    polo_config     = getattr(settings, "polo_config", {}) or {}

    # Where to write filelists on the submission machine (LOCAL) and
    # where the Pod will read the same directory (HPC path)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    filelist_dir_host = Path(settings.jobdir_local) / "k8s" / "rpi" / stamp
    filelist_dir_pod  = Path(settings.jobdir_hpc)   / "k8s" / "rpi" / stamp

    # ---------- build chunks (partitioned by model type) ----------
    s = settings.rpi_detect_settings
    chunk_sz = int(s.get("chunk_size", 150))
    use_clahe = bool(s.get("use_clahe", True))
    detect_params = rpi_detect_params(s)
    print("RPi detect params:", format_rpi_detect_params(detect_params))

    chunks = list(generate_jobs_rpi_detect(
        video_root_dir  = str(video_local),
        dates           = args.dates,
        chunk_size      = chunk_sz,
        clahe           = use_clahe,
        cam_model_rules = cam_model_rules,
    ))
    if not chunks:
        print("No work to submit.")
        return

    # ---------- group chunks by model type ----------
    from collections import defaultdict
    chunks_by_model = defaultdict(list)
    for ch in chunks:
        mt = ch.get("model_type", "default")
        chunks_by_model[mt].append(ch)

    jobname     = s.get("jobname", "rpi-detect")
    par         = int(settings.k8s["job"].get("parallelism", 1))
    runner_path = settings.k8s.get(
        "runner_path_rpi",
        os.path.join(settings.bb_hpc_dir_hpc, "running_k8s/run_rpi_videos.py"),
    )

    spec_paths = []
    for model_type, model_chunks in sorted(chunks_by_model.items()):
        # Write filelists for this model type into a subdirectory
        fl_host = filelist_dir_host / model_type
        fl_pod  = filelist_dir_pod  / model_type
        for idx, ch in enumerate(model_chunks):
            vids_hpc = map_local_to_hpc(ch["video_paths"], video_local, video_hpc)
            write_filelist(fl_host, idx, vids_hpc)

        # One Indexed Job per model type
        full_job_name = f"{jobname}-{model_type}-{stamp}" if len(chunks_by_model) > 1 else f"{jobname}-{stamp}"

        job_dict = make_indexed_job(
            job_name         = full_job_name,
            completions      = len(model_chunks),
            parallelism      = par,
            filelist_dir_pod = str(fl_pod),
            runner_path      = runner_path,
            use_clahe        = use_clahe,
            model_type       = model_type,
            polo_config      = polo_config if model_type == "polo" else None,
            workers          = args.workers,
            detect_params    = detect_params,
        )

        spec_path = filelist_dir_host / f"{full_job_name}.json"
        spec_path.parent.mkdir(parents=True, exist_ok=True)
        with open(spec_path, "w") as f:
            json.dump(job_dict, f, indent=2)
        print(f"Wrote {spec_path}  (model={model_type}, completions={len(model_chunks)}, parallelism={par})")
        spec_paths.append(spec_path)

    if args.dry_run:
        print("Dry run: not applying Job(s).")
        return

    # ---------- apply ----------
    for spec_path in spec_paths:
        subprocess.run(
            ["kubectl", "apply", "-f", str(spec_path), "-n", settings.k8s["namespace"]],
            check=True,
        )
        print(f"Submitted Job from {spec_path.name} in ns {settings.k8s['namespace']}")

    print(f"Filelists dir (host): {filelist_dir_host}")
    print(f"Filelists dir (pod) : {filelist_dir_pod}")


if __name__ == "__main__":
    main()
