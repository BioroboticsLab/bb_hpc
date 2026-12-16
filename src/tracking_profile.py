"""Names shared by submission, catalog generation and progress reporting."""
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from bb_hpc.src.slurm_utils import deep_merge


@dataclass(frozen=True)
class TrackingProfile:
    untagged: bool = False
    threshold: float = 0.5
    mm_per_pixel: float = 432 / 4833

    tracklet_speed_limit_mm_s: float = 30.0
    max_seconds_gap: float = 4.0

    def __post_init__(self):
        for name in ("tracklet_speed_limit_mm_s", "max_seconds_gap"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not isfinite(self.mm_per_pixel) or self.mm_per_pixel <= 0:
            raise ValueError("mm_per_pixel must be finite and positive")
        if not 0 <= self.threshold <= 1:
            raise ValueError("tracklet join threshold must be between 0 and 1")
        if not self.untagged and self.threshold != 0.5:
            raise ValueError("The legacy tagged output uses a fixed threshold of 0.5")

    @property
    def key(self):
        key = str(float(self.threshold) or 0.0)
        if self.tracklet_speed_limit_mm_s != 30 or self.max_seconds_gap != 4:
            key += f"_speed_{float(self.tracklet_speed_limit_mm_s)}_gap_{float(self.max_seconds_gap)}"
        return key

    @classmethod
    def from_directory_name(cls, name):
        threshold, sep, limits = name.removeprefix("join_").partition("_speed_")
        if sep:
            speed, gap = limits.split("_gap_")
            profile = cls(True, float(threshold), tracklet_speed_limit_mm_s=float(speed),
                          max_seconds_gap=float(gap))
        else:
            profile = cls(True, float(threshold))
        if profile.directory.name != name:
            raise ValueError(f"Unknown tracking directory: {name}")
        return profile

    @property
    def worker_options(self):
        return dict(tracklet_join_threshold=self.threshold,
                    tracklet_speed_limit_mm_s=self.tracklet_speed_limit_mm_s,
                    max_seconds_gap=self.max_seconds_gap)

    @property
    def cli_flags(self):
        return " ".join(f"--{name.replace('_', '-')} {value}" for name, value in self.worker_options.items())

    @property
    def job_key(self):
        return "tracking-untagged-" + self.key.replace(".", "-").replace("_", "-") if self.untagged else "tracking"

    @property
    def directory(self):
        if self.untagged:
            return Path("data_tracked_untagged") / ("join_" + self.key)
        return Path("data_tracked")

    @property
    def catalog(self):
        if self.untagged:
            return "save_tracking_untagged_join_" + self.key + "_outinfo"
        return "save_tracking_outinfo"


def add_tracking_options(parser):
    parser.add_argument("--tracklet-join-threshold", type=float, help="Untagged tracklet joining probability.")
    parser.add_argument("--tracklet-speed-limit-mm-s", type=float, help="Untagged detection-linking speed limit in mm/s.")
    parser.add_argument("--max-seconds-gap", type=float, help="Maximum gap when joining untagged tracklets, in seconds.")


def tracking_options_from_args(args):
    return {name: getattr(args, name, None) for name in
            ("tracklet_join_threshold", "tracklet_speed_limit_mm_s", "max_seconds_gap")}


def tracking_settings(settings, untagged=False, tracklet_join_threshold=None,
                      tracklet_speed_limit_mm_s=None, max_seconds_gap=None):
    threshold = tracklet_join_threshold
    config = dict(settings.track_settings)
    calibration = config.get("mm_per_pixel", TrackingProfile.mm_per_pixel)
    if untagged:
        overrides = getattr(settings, "track_untagged_settings", {})
        config = deep_merge(config, overrides)
        if threshold is None:
            threshold = overrides.get("tracklet_join_threshold", 0.4)
        if tracklet_speed_limit_mm_s is None:
            tracklet_speed_limit_mm_s = overrides.get("tracklet_speed_limit_mm_s", 30.0)
        if max_seconds_gap is None:
            max_seconds_gap = overrides.get("max_seconds_gap", 4.0)
        profile = TrackingProfile(True, float(threshold), calibration,
                                  float(tracklet_speed_limit_mm_s), float(max_seconds_gap))
        config["jobname"] = overrides.get("jobname", "tracking-untagged") + "-" + profile.key.replace(".", "-").replace("_", "-")
    else:
        if any(value is not None for value in (threshold, tracklet_speed_limit_mm_s, max_seconds_gap)):
            raise ValueError("A tracking parameter override requires untagged tracking")
        profile = TrackingProfile(mm_per_pixel=calibration)
    return profile, config
