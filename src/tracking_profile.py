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

    def __post_init__(self):
        if not isfinite(self.mm_per_pixel) or self.mm_per_pixel <= 0:
            raise ValueError("mm_per_pixel must be finite and positive")
        if not 0 <= self.threshold <= 1:
            raise ValueError("tracklet join threshold must be between 0 and 1")
        if not self.untagged and self.threshold != 0.5:
            raise ValueError("The legacy tagged output uses a fixed threshold of 0.5")

    @property
    def key(self):
        return str(float(self.threshold) or 0.0)

    @property
    def job_key(self):
        return "tracking-untagged-" + self.key.replace(".", "-") if self.untagged else "tracking"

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


def tracking_settings(settings, untagged=False, threshold=None):
    config = dict(settings.track_settings)
    calibration = config.get("mm_per_pixel", TrackingProfile.mm_per_pixel)
    if untagged:
        overrides = getattr(settings, "track_untagged_settings", {})
        config = deep_merge(config, overrides)
        if threshold is None:
            threshold = overrides.get("tracklet_join_threshold", 0.4)
        profile = TrackingProfile(True, float(threshold), mm_per_pixel=calibration)
        config["jobname"] = overrides.get("jobname", "tracking-untagged") + "-" + profile.key.replace(".", "-")
    else:
        if threshold is not None:
            raise ValueError("A joining threshold override requires untagged tracking")
        profile = TrackingProfile(mm_per_pixel=calibration)
    return profile, config
