"""Names shared by submission, catalog generation and progress reporting."""
from dataclasses import dataclass
from pathlib import Path

from bb_hpc.src.slurm_utils import deep_merge


@dataclass(frozen=True)
class TrackingProfile:
    untagged: bool = False
    threshold: float = 0.5

    def __post_init__(self):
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
    if untagged:
        overrides = getattr(settings, "track_untagged_settings", {})
        config = deep_merge(config, overrides)
        if threshold is None:
            threshold = overrides.get("tracklet_join_threshold", 0.4)
        profile = TrackingProfile(True, float(threshold))
        config["jobname"] = overrides.get("jobname", "tracking-untagged") + "-" + profile.key.replace(".", "-")
    else:
        if threshold is not None:
            raise ValueError("A joining threshold override requires untagged tracking")
        profile = TrackingProfile()
    return profile, config
