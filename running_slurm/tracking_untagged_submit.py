"""Submit untagged-only tracking jobs."""
from bb_hpc.running_slurm.tracking_submit import main


if __name__ == "__main__":
    main(untagged=True)
