#!/bin/bash
# One model per job:  sbatch run_full.sbatch utter-project/EuroLLM-9B
#                     sbatch run_full.sbatch google/gemma-3-12b-pt
#SBATCH -A uppmax2026-1-123
#SBATCH -J gen-full
#SBATCH -p gpu
#SBATCH --gpus=l40s:1
#SBATCH --mem-per-gpu=64G
#SBATCH -t 0-10:00:00
#SBATCH -o gen_full_%j.out

module load Python/3.12.3-GCCcore-13.3.0
source /home/dimi4073/private/rnd_project_cs/venv/bin/activate
export HF_HOME=/proj/uppmax2026-1-123/dimi4073/hf_cache
export HF_HUB_OFFLINE=1
python generate_full.py "$1"
