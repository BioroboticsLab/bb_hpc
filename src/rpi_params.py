"""RPi detection parameters: one place for their defaults and env-var names.

The values live in settings.rpi_detect_settings. The Slurm submitter passes
them to job_for_process_rpi_videos directly. The k8s and Docker submitters pass
them to the container as RPI_* env vars, which running_k8s/run_rpi_videos.py
reads back.

The defaults equal the values that used to be hardcoded in
src/jobfunctions.py (and still are its keyword defaults, because that module
must stay self-contained). Settings files written before these keys existed
therefore produce identical output.
"""

# key -> (default, cast, env var)
_PARAMS = {
    "tag_pixel_diameter": (60.0, float, "RPI_TAG_PIXEL_DIAMETER"),
    "fps": (10, int, "RPI_FPS"),
    "confidence_filter": (0.001, float, "RPI_CONFIDENCE_FILTER"),
}

RPI_DETECT_DEFAULTS = {k: d for k, (d, _c, _e) in _PARAMS.items()}


def rpi_detect_params(rpi_detect_settings):
    """The three detection parameters from a rpi_detect_settings dict, defaults filled in."""
    s = rpi_detect_settings or {}
    return {k: cast(s.get(k, default)) for k, (default, cast, _e) in _PARAMS.items()}


def rpi_detect_params_to_env(params):
    """{env var: str value} for passing the parameters into a container."""
    return {env: str(params[k]) for k, (_d, _c, env) in _PARAMS.items()}


def rpi_detect_params_from_env(environ, fallback):
    """Read the parameters from env vars; a missing or empty var falls back to `fallback[key]`."""
    out = {}
    for k, (_d, cast, env) in _PARAMS.items():
        raw = (environ.get(env) or "").strip()
        out[k] = cast(raw) if raw else fallback[k]
    return out


def format_rpi_detect_params(params):
    return " ".join(f"{k}={params[k]}" for k in _PARAMS)
