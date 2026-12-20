#!/bin/bash
# Reports what the detected symbols are worth and queues the report as an e-mail. Submit it with a dependency:
#
#   sbatch --dependency=afterany:<detector job>:<validation draft jobs> slurm/detector-report.sh
#
# afterany: it also reports when the detector job failed.
#SBATCH -J phased-report
#SBATCH -o /lnet/troja/work/people/shatri/phased-omr/logs/%x.%j.out
#SBATCH -e /lnet/troja/work/people/shatri/phased-omr/logs/%x.%j.err
#SBATCH -p cpu-troja,cpu-ms
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=01:00:00

set -euo pipefail
source /lnet/work/home-students-external/shatri/phased-omr/slurm/env.sh
export OMP_NUM_THREADS=2
if ! python "$REPO/scripts/detector_report.py" --outbox "$@"; then
    mkdir -p "$WORK/logs/outbox"
    { echo "Subject: OMR detector: the report failed"; echo
      echo "The symbol detector job ended, but the script that compares its results failed."
      echo "Log: $WORK/logs/phased-report.$SLURM_JOB_ID.err"; } > "$WORK/logs/outbox/failed-$SLURM_JOB_ID.txt"
    exit 1
fi
