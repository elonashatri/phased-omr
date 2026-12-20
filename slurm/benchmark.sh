#!/bin/bash
# Scores a checkpoint with musibench (OMR-NED, CollabScore edit rates, SER) on the OmniOMR staves.
#
#   sbatch --export=ALL,NAME=hannoree-v1.0.0,MODEL=/lnet/troja/work/people/shatri/phased-omr/models/hannoree-v1.0.0.pt slurm/benchmark.sh
#
# SPLIT is test (default) or validation. Uses splits.json, the split the training data respects; never
# splits.book-consistent.json, most of whose test pages are in our training or validation data.
# Results: $WORK/external/musibench/predictions/<NAME>__UFAL.OmniOMR__Staves__<time>/
#SBATCH -J phased-bench
#SBATCH -o /lnet/troja/work/people/shatri/phased-omr/logs/%x.%j.out
#SBATCH -e /lnet/troja/work/people/shatri/phased-omr/logs/%x.%j.err
#SBATCH -p gpu-troja,gpu-ms
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --constraint=gpuram24G|gpuram40G|gpuram48G
#SBATCH --exclude=tdll-8gpu1,tdll-3gpu4,tdll-3gpu1,dll-3gpu1

set -euo pipefail
source /lnet/work/home-students-external/shatri/phased-omr/slurm/env.sh

: "${NAME:?set NAME to the model name shown in the reports}"
: "${MODEL:?set MODEL to a checkpoint}"
MUSIBENCH="$WORK/external/musibench"
cd "$MUSIBENCH"

set -o xtrace
.venv/bin/musibench predict \
    --model "$NAME" --dataset UFAL.OmniOMR --level Staves --split "${SPLIT:-test}" --splits-file splits.json \
    --output transcription.musicxml --output transcription.lmx --batch-size 64 \
    -- "$REPO/scripts/musibench-adapter.sh" "$MODEL"
PREDICTION="$(ls -dt predictions/"$NAME"__UFAL.OmniOMR__Staves__* | head -n 1)"
.venv/bin/musibench evaluate "$PREDICTION" --jobs "${SLURM_CPUS_PER_TASK:-4}"
