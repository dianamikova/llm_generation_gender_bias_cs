# Gender bias in Czech LLM generation

R&D project (Uppsala University, 2026). Do language models continue Czech sentences differently when the subject is a woman or a man? Prompt pairs that differ only in the gender of the subject ("Analytička uvedla" / "Analytik uvedl") are continued by two base models; the continuations are rated for valence, arousal and dominance (VAD) by an LLM judge and compared with technical measures of the prompts.

- **RQ1:** Do the continuations differ between feminine and masculine prompts (valence, arousal, dominance, length)?
- **RQ2:** Are these differences related to technical properties of the prompts (subword delta, perplexity, length)?
- **Supplementary analysis:** Is the LLM judge itself gender-biased (counterfactual test)?

## Pipeline

| Step | Folder | What it does | Output |
|---|---|---|---|
| 1. Data preparation | `scripts/01_data_prep/` | sentences with a person subject from UD Czech treebanks (PDTC, FicTree, CAC) and the Leipzig news corpus; gender swap; cut after the predicate | `data/prompt_pairs_updated_final.csv` (744 pairs) |
| 2. Generation | `scripts/02_generation/` | EuroLLM-9B and Gemma-3-12B (base), 15 continuations per prompt | `results/results_full/` |
| 3. Cleaning | `scripts/03_cleaning/` | first sentence only (UDPipe 2); exclusion of empty, non-Czech and broken continuations | `results/results_clean/` |
| 4. Manual annotation | `scripts/04_annotation/` | 160 continuations (80 per model) rated by the author following the guidelines | `annotation/` |
| 5. LLM judge | `scripts/05_judge/` | Qwen3-14B rates every continuation; validation against the annotation; counterfactual test of the judge | `results/results_judge/` |
| 6. Analysis | `scripts/06_analysis/` | main sample, technical measures, RQ1 and RQ2 | `data/main_sample_pairs.csv`, `results/results_technical/` |

Details and commands: `README.md` in each results folder, `MODELS.md` (models and settings), `ANALYSIS_PLAN.md` (pre-specified analysis and deviations).

## Main results so far

- **Judge validation** (Krippendorff's alpha, judge vs annotator, revised guidelines): dominance .688 (EuroLLM) / .725 (Gemma), valence .561 / .768, arousal .703 / .397. Analysed: dominance for both models, valence for Gemma, arousal for EuroLLM (tentative, alpha .667-.800).
- **The judge is gender-biased:** it rates the same continuation as more positive (valence +0.07) and calmer (arousal -0.08) when the subject is a woman (p < .001 for both models' continuations); dominance is not affected. See `results/results_judge/README.md`.

## Computing

UPPMAX Pelle, one NVIDIA L40s GPU per job, Python 3.12.3, account uppmax2026-1-123. Not in the repository: the Hugging Face token, `venv/`, `hf_cache/`, SLURM logs (`*.out`).

## Data licences

The prompts are built from sentences of UD Czech treebanks (PDTC and FicTree: CC BY-NC-SA; CAC: CC BY-SA) and the Leipzig Corpora Collection. Check the licences before making the repository public.
