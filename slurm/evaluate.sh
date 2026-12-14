#!/bin/bash
# Evaluates a checkpoint on the whole test suite of data/mixes.yaml (SER per test set), or with SPLIT=selection on
# the selection split.
#
#   sbatch --export=ALL,MODEL=/lnet/troja/work/people/shatri/phased-omr/models/hannoree-v1.0.0.pt slurm/evaluate.sh
#
# OUTPUT defaults to <checkpoint>.<SPLIT>.json. Extra arguments are passed to `hannoree evaluate`.
#SBATCH -J phased-eval
#SBATCH -o /lnet/troja/work/people/shatri/phased-omr/logs/%x.%j.out
#SBATCH -e /lnet/troja/work/people/shatri/phased-omr/logs/%x.%j.err
#SBATCH -p gpu-troja,gpu-ms
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --constraint=gpuram24G|gpuram40G|gpuram48G
# Nodes where CUDA fails to initialize or that were unreliable in earlier runs
#SBATCH --exclude=dll-8gpu1,tdll-8gpu1,tdll-3gpu4,tdll-3gpu1

set -euo pipefail
source /lnet/work/home-students-external/shatri/phased-omr/slurm/env.sh

: "${MODEL:?set MODEL to a checkpoint}"
SPLIT="${SPLIT:-test}"
OUTPUT="${OUTPUT:-${MODEL%.pt}.${SPLIT}.json}"

mapfile -t PICKLES < <(python scripts/mix_pickles.py "$SPLIT")

set -o xtrace
hannoree evaluate \
    --model "$MODEL" \
    --datasets "${PICKLES[@]}" \
    --output "$OUTPUT" \
    --num-workers "${SLURM_CPUS_PER_TASK:-4}" \
    "$@"
