# Shared settings of the UFAL cluster jobs; sourced by the slurm/*.sh scripts.
# Everything large (venv, checkpoints, runs, logs) lives on troja scratch: the home and Mala Strana quotas are full.

REPO=/lnet/work/home-students-external/shatri/phased-omr
WORK=/lnet/troja/work/people/shatri/phased-omr
VENV="$WORK/venv"

# C-RADIOv4 is already cached here; jobs only read it. Compute nodes are used offline.
export HF_HOME=/lnet/troja/work/people/shatri/hf-cache
export HF_HUB_OFFLINE=1

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

cd "$REPO"
source "$VENV/bin/activate"

echo "Job ${SLURM_JOB_ID:-N/A} on $(hostname), $(date)"
python -c "import torch; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
