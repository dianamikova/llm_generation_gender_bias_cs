#!/bin/bash
# Submit from this folder:  sbatch -A <your account> run_pilot.sbatch
#SBATCH -J pilot_gen
#SBATCH -p gpu
#SBATCH --gpus=l40s:1
#SBATCH --mem-per-gpu=64G
#SBATCH -t 0-04:00:00
#SBATCH -o logs/pilot_%j.out
#SBATCH -e logs/pilot_%j.err

set -e
cd "$SLURM_SUBMIT_DIR"
source ./config.sh
module load "$PY_MODULE"
source "$VENV/bin/activate"
export HF_HUB_OFFLINE=1          # models were downloaded in setup.sh; compute node may have no internet
export TOKENIZERS_PARALLELISM=false

nvidia-smi
for m in $MODELS; do
  echo "===== $m ====="
  python generate.py --model "$m" --outdir results
done
echo "All models done. Now run on the login node:  python postprocess.py"
