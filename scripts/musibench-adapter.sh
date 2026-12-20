#!/usr/bin/env bash
# Runs a HanNoReE checkpoint (any backbone and decoder) on a batch of samples for musibench.
# Usage: musibench-adapter.sh CHECKPOINT SAMPLE_DIR [SAMPLE_DIR ...]
# Needs the environment of slurm/env.sh. Writes transcription.lmx and transcription.musicxml into each sample folder.
set -u
model="$1"; shift

images=()
for dir in "$@"; do images+=("$dir/image.jpg"); done
hannoree transcribe --model "$model" --bf16 "${images[@]}"
status=$?

# Keep whatever was written even after a failure: an LMX that does not decode still counts for SER
for dir in "$@"; do
    for ext in lmx musicxml; do
        if [ -f "$dir/image.$ext" ]; then mv "$dir/image.$ext" "$dir/transcription.$ext"; fi
    done
done
exit $status
