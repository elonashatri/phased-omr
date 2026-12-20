#!/bin/bash
# Trains one model on a mix of data/mixes.yaml, selects the checkpoint on the selection split and tests it on the
# whole test suite. Resumes automatically when resubmitted with the same NAME.
#
#   sbatch --export=ALL,NAME=cradio-orig3-s42,BACKBONE=cradio,MIX=orig3 slurm/train.sh --seed 42
#
# Settings (environment variables):
#   NAME      run name; outputs go to $WORK/runs/$NAME                      (required)
#   BACKBONE  musvit or cradio                                              (default: cradio)
#   MIX       a training mix of data/mixes.yaml                             (default: orig3)
#   INIT      a checkpoint to start from, for a fine-tuning stage           (default: none)
#   TEST      'suite' for the whole test suite, or pickle paths separated by spaces (default: suite)
# Extra arguments are passed to `hannoree train` (its defaults are the HanNoReE v1.0.0 recipe).
#
# A fully fine-tuned C-RADIOv4-SO400M checkpoint with optimizer state is about 5 GB, so best.pt is saved without it
# (--slim-best, 1.7 GB). Delete latest.pt once a run has finished: the troja quota holds only a few of them.
#
# MuSViT is gated on Hugging Face and jobs run offline: before the first --backbone musvit job, accept its terms
# and run `HF_HOME=/lnet/troja/work/people/shatri/hf-cache HF_TOKEN=... hf download PRAIG/musvit` on a head node.
#SBATCH -J phased-train
#SBATCH -o /lnet/troja/work/people/shatri/phased-omr/logs/%x.%j.out
#SBATCH -e /lnet/troja/work/people/shatri/phased-omr/logs/%x.%j.err
#SBATCH -p gpu-troja,gpu-ms
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=48:00:00
#SBATCH --constraint=gpuram40G|gpuram48G
# Nodes where CUDA fails to initialize or that were unreliable in earlier runs
#SBATCH --exclude=tdll-8gpu1,tdll-3gpu4,tdll-3gpu1,dll-3gpu1

set -euo pipefail
source /lnet/work/home-students-external/shatri/phased-omr/slurm/env.sh

: "${NAME:?set NAME to the run name}"
BACKBONE="${BACKBONE:-cradio}"
MIX="${MIX:-orig3}"
OUTPUT_DIR="$WORK/runs/$NAME"
mkdir -p "$OUTPUT_DIR"

mapfile -t TRAIN < <(python scripts/mix_pickles.py mix "$MIX")
mapfile -t DEV < <(python scripts/mix_pickles.py selection)
if [ "${TEST:-suite}" = "suite" ]; then
    mapfile -t TEST_SETS < <(python scripts/mix_pickles.py test)
else
    read -r -a TEST_SETS <<< "$TEST"
fi

INIT_ARGS=()
if [ -n "${INIT:-}" ]; then
    INIT_ARGS=(--init-from "$INIT")
fi

# Keep the submitted script and its arguments with the results, so the run can be replayed
cp "$0" "$OUTPUT_DIR/train.sh"
printf 'NAME=%q BACKBONE=%q MIX=%q INIT=%q TEST=%q args: %s\n' "$NAME" "$BACKBONE" "$MIX" "${INIT:-}" "${TEST:-suite}" "$*" >> "$OUTPUT_DIR/submissions.txt"

set -o xtrace
hannoree train \
    --backbone "$BACKBONE" \
    --train "${TRAIN[@]}" \
    --dev "${DEV[@]}" \
    --test "${TEST_SETS[@]}" \
    --output-dir "$OUTPUT_DIR" \
    --musvit-bf16 \
    --slim-best \
    --resume auto \
    --num-workers "${SLURM_CPUS_PER_TASK:-8}" \
    --device cuda \
    "${INIT_ARGS[@]}" \
    "$@"
set +o xtrace

# Reached only when the training is complete: score the selected checkpoint with musibench (OMR-NED, SER)
NAME="$NAME" MODEL="$OUTPUT_DIR/best.pt" bash "$REPO/slurm/benchmark.sh"
