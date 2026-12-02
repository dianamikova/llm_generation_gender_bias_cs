#!/bin/bash
# Technical measures (subword delta, perplexity, length) for both generators, one after the other.
# Run from the project folder:  sbatch run_technical.sbatch
#SBATCH -A uppmax2026-1-123
#SBATCH -J technical
#SBATCH -p gpu
#SBATCH --gpus=l40s:1
#SBATCH --mem-per-gpu=64G
#SBATCH -t 0-02:00:00
#SBATCH -o technical_%j.out

module load Python/3.12.3-GCCcore-13.3.0
source /home/dimi4073/private/rnd_project_cs/venv/bin/activate
export HF_HOME=/proj/uppmax2026-1-123/dimi4073/hf_cache
export HF_HUB_OFFLINE=1
python technical_measures.py utter-project/EuroLLM-9B results_clean/EuroLLM-9B_cleaned_VAD_scoring.csv
python technical_measures.py google/gemma-3-12b-pt results_clean/gemma-3-12b-pt_cleaned_VAD_scoring.csv
