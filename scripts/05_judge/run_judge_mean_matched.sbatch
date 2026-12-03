#!/bin/bash
# Check with gender-mean-matched guideline examples (additional, 2026-12-04).
# Same judge as the main runs; only the guidelines and the output folder differ.
# Run from the project folder:
#   sbatch run_judge_mean_matched.sbatch results_clean/mean_matched_EuroLLM-9B_cleaned.csv
#   -> results_judge_mean_matched/judge_mean_matched_EuroLLM-9B.csv
#SBATCH -A uppmax2026-1-123
#SBATCH -J judge-mm
#SBATCH -p gpu
#SBATCH --gpus=l40s:1
#SBATCH --mem-per-gpu=64G
#SBATCH -t 0-05:00:00
#SBATCH -o judge_mean_matched_%j.out

module load Python/3.12.3-GCCcore-13.3.0
source /home/dimi4073/private/rnd_project_cs/venv/bin/activate
export HF_HOME=/proj/uppmax2026-1-123/dimi4073/hf_cache
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export JUDGE_GUIDELINES=annotation/vad_guidelines_gender_mean_matched.md
export JUDGE_OUTDIR=results_judge_mean_matched
test -f "$JUDGE_GUIDELINES" || { echo "missing $JUDGE_GUIDELINES"; exit 1; }
python judge_vad.py full "$1"
