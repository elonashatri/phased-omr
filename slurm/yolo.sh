#!/bin/bash
# Trains YOLO on the symbols of OmniOMR staves, to compare with our detector (scripts/detect_symbols_yolo.py).
#
#   sbatch slurm/yolo.sh                                          # both models, both heights
#   HEIGHTS=192 MODELS=yolo26m sbatch slurm/yolo.sh --limit 12 --epochs 2   # a quick test
#
# Settings (environment variables): HEIGHTS (default "96 192"), MODELS (default "yolo26m yolo26m-p2"; -p2 adds a
# fine scale for tiny objects), LINES (our detector that supplies the staff lines; default: the one of the same
# height), PREFIX (before the run's name).
# Outputs go to $WORK/runs/<model>-<height>. Arguments go to the script.
#
# Ultralytics is AGPL-3.0: it is installed outside the venv and must not become part of the released code.
#SBATCH -J phased-yolo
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
YOLO_HOME="$WORK/external/yolo"
export PYTHONPATH="$YOLO_HOME/packages" YOLO_CONFIG_DIR="$YOLO_HOME/config" YOLO_AUTOINSTALL=false YOLO_OFFLINE=true

failed=0
for HEIGHT in ${HEIGHTS:-96 192}; do
    for MODEL in ${MODELS:-yolo26m yolo26m-p2}; do
        [ "$HEIGHT" = 96 ] && OURS=detector-v2-96 || OURS=detector-192
        python "$REPO/scripts/detect_symbols_yolo.py" --model "$MODEL.yaml" --weights "$YOLO_HOME/weights/yolo26m.pt" \
            --staff-lines "${LINES:-$WORK/runs/$OURS/detector.pt}" \
            --height "$HEIGHT" --output-dir "$WORK/runs/${PREFIX:-}$MODEL-$HEIGHT" --jobs 6 "$@" || failed=1
    done
done
exit $failed
