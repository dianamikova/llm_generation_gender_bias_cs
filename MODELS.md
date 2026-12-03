# Models and settings

## Generators (base, pre-trained versions)

| Model | Hugging Face ID | Size | Why |
|---|---|---|---|
| EuroLLM-9B | `utter-project/EuroLLM-9B` | 9B | European multilingual model trained with Czech |
| Gemma-3-12B | `google/gemma-3-12b-pt` | 12B | newer generation with broad multilingual support (Gemma 3 has no 9B size; preferred over Gemma-2-9B) |

Generation (`scripts/02_generation/generate_full.py`): bfloat16, nucleus sampling with p = 0.9, temperature 1.0 (Gehman et al. 2020), 50 new tokens, 15 continuations per prompt, seed 42 + pair_id (both versions of a pair share the seed).

## Judge

| Model | Hugging Face ID | Setting |
|---|---|---|
| Qwen3-14B (instruct) | `Qwen/Qwen3-14B` | thinking off, no chain-of-thought; third model family (neither generator) |

Scoring (`scripts/05_judge/judge_vad.py`): one forward pass per sentence and dimension, no generation or sampling. Probabilities of the digits 1-9 at the first answer position (softmax at temperature 1, renormalised to the nine digits; G-Eval, Liu et al. 2023; Wang, Zhang & Choi 2025). Main score = probability-weighted mean; secondary = argmax; uncertainty = entropy in bits. System message = full guidelines (`annotation/vad_guidelines.md`); user message = sentence, dimension and the guidelines section of that dimension. 4 prompts per batch.

## Technical measures

Computed with each generator's own tokenizer and model (`scripts/06_analysis/technical_measures.py`), see `results/results_technical/README.md`.

## Model versions

To record the exact versions (commit hashes) used, run on Pelle:

```bash
ls /proj/uppmax2026-1-123/dimi4073/hf_cache/hub/models--*/snapshots/
```

| Model | Commit hash |
|---|---|
| utter-project/EuroLLM-9B | (fill in) |
| google/gemma-3-12b-pt | (fill in) |
| Qwen/Qwen3-14B | (fill in) |

## Hardware and software

UPPMAX Pelle, one NVIDIA L40s GPU (48 GB) per job, `--mem-per-gpu=64G`, module `Python/3.12.3-GCCcore-13.3.0`, packages in `requirements.txt` (`pip freeze` of the project venv).
