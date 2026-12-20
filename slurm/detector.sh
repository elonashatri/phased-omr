#!/bin/bash
# Trains the symbol detector (scripts/detect_symbols.py) at each input height in turn, on one GPU.
#
#   sbatch slurm/detector.sh                      # both heights
#   HEIGHTS=96 sbatch slurm/detector.sh --limit 12 --epochs 2   # a quick test
#
# Settings (environment variables): HEIGHTS (default "96 192"), INIT (a checkpoint with a MuSViT backbone),
# NAME (default detector; outputs go to $WORK/runs/$NAME-<height>). Arguments go to the script.
#SBATCH -J phased-detect
#SBATCH -o /lnet/troja/work/people/shatri/phased-omr/logs/%x.%j.out
#SBATCH -e /lnet/troja/work/people/shatri/phased-omr/logs/%x.%j.err
#SBATCH -p gpu-troja,gpu-ms
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --constraint=gpuram24G|gpuram40G|gpuram48G
#SBATCH --exclude=tdll-8gpu1,tdll-3gpu4,tdll-3gpu1,dll-3gpu1

set -euo pipefail
source /lnet/work/home-students-external/shatri/phased-omr/slurm/env.sh
export OMP_NUM_THREADS=2

for HEIGHT in ${HEIGHTS:-96 192}; do
    python "$REPO/scripts/detect_symbols.py" \
        --init "${INIT:-$WORK/runs/musvit-tfdec-orig3-s42/best.pt}" \
        --height "$HEIGHT" --output-dir "$WORK/runs/${NAME:-detector}-$HEIGHT" --jobs 6 "$@"
done
