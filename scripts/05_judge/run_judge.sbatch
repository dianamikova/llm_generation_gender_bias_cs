#!/bin/bash
# The 160 annotated sentences:   sbatch run_judge.sbatch annotation
# All continuations of a model:  sbatch run_judge.sbatch full results_clean/EuroLLM-9B_cleaned_VAD_scoring.csv
#                                sbatch run_judge.sbatch full results_clean/gemma-3-12b-pt_cleaned_VAD_scoring.csv
#SBATCH -A uppmax2026-1-123
#SBATCH -J vad-judge
#SBATCH -p gpu
#SBATCH --gpus=l40s:1
#SBATCH --mem-per-gpu=64G
#SBATCH -t 1-00:00:00
#SBATCH -o judge_%j.out

module load Python/3.12.3-GCCcore-13.3.0
source /home/dimi4073/private/rnd_project_cs/venv/bin/activate
export HF_HOME=/proj/uppmax2026-1-123/dimi4073/hf_cache
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python judge_vad.py "$@"
