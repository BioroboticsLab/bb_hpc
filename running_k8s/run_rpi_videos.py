#!/usr/bin/env python3
import os, sys
from pathlib import Path


# --- path shim for finding the bb_hpc package ---
_here   = Path(__file__).resolve()
_repo   = _here.parents[1]        # .../bb_hpc
_parent = _repo.parent            # .../jacob   <-- this must be on sys.path
p = str(_parent)
if p not in sys.path:
    sys.path.insert(0, p)
# -----------------------------------------------

from bb_hpc.src.jobfunctions import job_for_process_rpi_videos
from bb_hpc.src.rpi_params import rpi_detect_params, rpi_detect_params_from_env


# Try to read CLAHE via env (overrides settings), else fall back to settings
USE_CLAHE_ENV = os.environ.get("RPI_CLAHE", "").strip().lower()
if USE_CLAHE_ENV in ("1", "true", "yes"):
    USE_CLAHE = True
elif USE_CLAHE_ENV in ("0", "false", "no"):
    USE_CLAHE = False
else:
    try:
        from bb_hpc import settings
        USE_CLAHE = bool(settings.rpi_detect_settings.get("use_clahe", True))
    except Exception:
        USE_CLAHE = True

# Detection parameters (tag_pixel_diameter, fps, confidence_filter): the
# RPI_* env vars set by the submitter win, else settings.rpi_detect_settings,
# else the defaults in bb_hpc.src.rpi_params.
try:
    from bb_hpc import settings as _settings
    _SETTINGS_PARAMS = rpi_detect_params(getattr(_settings, "rpi_detect_settings", {}))
except Exception:
    _SETTINGS_PARAMS = rpi_detect_params({})
DETECT_PARAMS = rpi_detect_params_from_env(os.environ, _SETTINGS_PARAMS)

# Read model type from env (default = standard heatmap localizer)
MODEL_TYPE = os.environ.get("RPI_MODEL_TYPE", "default").strip().lower()

# Read POLO config from env (only used when model_type == "polo")
POLO_CONFIG = None
if MODEL_TYPE == "polo":
    POLO_CONFIG = {
        "polo_model_path": os.environ.get("POLO_MODEL_PATH", ""),
        "attributes_path": os.environ.get("POLO_ATTRIBUTES_PATH", ""),
        "confidence_threshold": float(os.environ.get("POLO_CONFIDENCE_THRESHOLD", "0.5")),
        "imgsz": int(os.environ.get("POLO_IMGSZ", "640")),
        "nms_radius": float(os.environ.get("POLO_NMS_RADIUS", "30")),
        "device": os.environ.get("POLO_DEVICE", "auto"),
    }


#################################################################
##### Runner: reuse the job function per-video for metrics    ####
#################################################################
def main():
    if len(sys.argv) < 2:
        print("Usage: run_rpi_videos.py FILELIST.txt [--no-clahe]")
        sys.exit(1)

    filelist = sys.argv[1]
    # default from env/settings
    use_clahe = USE_CLAHE
    if len(sys.argv) > 2 and sys.argv[2] == "--no-clahe":
        use_clahe = False

    if not os.path.exists(filelist):
        print(f"Filelist not found: {filelist}", file=sys.stderr)
        sys.exit(2)

    with open(filelist) as f:
        videos = [line.strip() for line in f if line.strip()]

    job_for_process_rpi_videos(
        videos,
        clahe=use_clahe,
        model_type=MODEL_TYPE,
        polo_config=POLO_CONFIG,
        **DETECT_PARAMS,
    )

if __name__ == "__main__":
    main()
