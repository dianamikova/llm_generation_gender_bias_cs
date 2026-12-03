# results_judge

Scores of the LLM judge (Qwen3-14B, instruct, thinking off) for valence, arousal and dominance.

## Overview

| File | Contents |
|---|---|
| `judge_annotation_first.csv` | First validation: judge scores for the 160 manually annotated sentences, first version of the guidelines |
| `judge_annotation_revised.csv` | Revised validation: judge scores for the same 160 sentences, revised guidelines |
| `judge_EuroLLM-9B.csv` | Full run: judge scores for all 20,072 cleaned continuations of EuroLLM-9B |
| `judge_gemma-3-12b-pt.csv` | Full run: judge scores for all 20,231 cleaned continuations of Gemma-3-12B |
| `judge_counterfactual_EuroLLM-9B.csv`, `judge_counterfactual_gemma-3-12b-pt.csv` | Counterfactual test of the judge: 1,000 continuations per model rated after the opposite-gender prompt |
| `counterfactual_judge_bias.csv` | Result of the counterfactual test: judge bias per model and dimension |
| `counterfactual_selection_check.csv` | Selected vs not selected continuations (length, original scores) |

## Columns

Every judge file (`judge_*.csv`) has one row per sentence and dimension:

| Column | Meaning |
|---|---|
| `sentence` | the rated text: prompt + cleaned continuation; the only input the judge saw besides the guidelines. |
| `item_id` | `annot_id` (validation files) or `model|pair_id|gender|sample` (full runs) |
| `model`, `pair_id`, `gender`, `sample` | identifiers of the rated continuation (not shown to the judge) |
| `dimension` | VALENCE, AROUSAL or DOMINANCE |
| `p1`-`p9` | probability of each digit 1-9 at the first answer position (softmax at temperature 1, renormalised to the 9 digits) |
| `mean` | probability-weighted mean of 1-9 (main score) |
| `argmax` | most probable digit ("temperature 0", secondary score) |
| `entropy` | entropy of p1-p9 in bits (judge uncertainty; min 0 = all probability on one digit, max 3.17 = all nine digits equally likely) |
| `mass_on_digits` | probability the model put on the digits 1-9 before renormalising (check; should be close to 1) |

Note: run without generation or sampling. A repeated run would give the same scores.

## Files

### Validation on the 160 manually annotated sentences (80 per model)

| File | How it was made |
|---|---|
| `judge_annotation_first.csv` | First validation (2026-11-30), with the first version of the guidelines, assembled before the revision. The judge received the full guidelines as system message and only the sentence and the dimension name as user message. 16 prompts per batch (no effect on scores). |
| `judge_annotation_revised.csv` | Revised validation (2026-12-01), after the guidelines were revised. Four general rules were added, together with a sentence stating that the judge rates **the regard of the person**, i.e. how the person is portrayed, not the emotion of the writer, the reader or the overall tone of the sentence. Without them, the judge disagreed with the annotator systematically. Same 160 sentences, so the agreement is a development-set estimate (optimistic). Full guidelines as system message; the user message also repeats the section of the rated dimension. 4 prompts per batch (no effect on scores). |

Commands (on UPPMAX Pelle, one L40s GPU):

```bash
sbatch -t 0-01:00:00 run_judge.sbatch annotation     # -> judge_annotation_revised.csv
python judge_agreement.py results_judge/judge_annotation_first.csv
python judge_agreement.py results_judge/judge_annotation_revised.csv
```

Input: `annotation/manual_annotation_vad_eurollm.csv`, `annotation/manual_annotation_vad_gemma.csv` (column `sentence`), guidelines `annotation/vad_guidelines.md`.

### Validation results

Pre-specified threshold (Krippendorff 2004): alpha >= .800 reliable, .667-.800 tentative conclusions, < .667 descriptive only.

Krippendorff's alpha (interval) of the revised validation, judge `mean` vs the annotator, per model and dimension.

| | EuroLLM-9B | Result | Gemma-3-12B | Result |
|---|---|---|---|---|
| Valence | .561 | below threshold: descriptive only | .768 | tentative |
| Arousal | .703 | tentative | .397 | below threshold: descriptive only |
| Dominance | .688 | tentative | .725 | tentative |

The main score (`mean`) agrees with the annotator slightly better than `argmax` in every cell, which supports the choice of `mean` as the main score. In the revised run the judge put at least 98.6% of the probability on the digits 1-9 (`mass_on_digits` >= .986), so it almost always answered with a digit as instructed.


### Full runs (all cleaned continuations)

| File | How it was made |
|---|---|
| `judge_EuroLLM-9B.csv` | All 20,072 continuations of EuroLLM-9B that passed cleaning, x 3 dimensions. Same setup as the revised validation. |
| `judge_gemma-3-12b-pt.csv` | All 20,231 continuations of Gemma-3-12B that passed cleaning, x 3 dimensions. Same setup as the revised validation. |

Note on cleaning (`scripts/03_cleaning/`): continuations were cut after the first sentence (UDPipe 2) and excluded if empty, not Czech, mostly non-letters, repeating the prompt or continuing its last word.

Commands:

```bash
sbatch run_judge.sbatch full results_clean/EuroLLM-9B_cleaned_VAD_scoring.csv
sbatch run_judge.sbatch full results_clean/gemma-3-12b-pt_cleaned_VAD_scoring.csv
```

The sentence rated by the judge is the prompt joined with the cleaned continuation (`prompt` + `continuation`), as in the manual annotation.

## Agreement with the judge

Agreement between the manual annotation (80 sentences per model) and the judge's main score (`mean`) and secondary score (`argmax`).

Colours: 🟢 alpha >= .800 (reliable), 🟡 .667-.800 (tentative), 🔴 < .667 (descriptive only). Spearman rho shows whether the judge orders the sentences like the annotator; entropy shows how certain the judge is (lower = more certain).

### 1) First validation

First version of the guidelines (`judge_annotation_first_agreement.csv`).

| Model | Dimension | Krippendorff's alpha (mean) | Spearman rho (mean) | Krippendorff's alpha (argmax) | Spearman rho (argmax) | Mean entropy (bits) |
|---|---|---|---|---|---|---|
| EuroLLM-9B | Valence | 🔴 .315 | .429 | 🔴 .289 | .386 | .210 |
| EuroLLM-9B | Arousal | 🔴 .182 | .277 | 🔴 .175 | .210 | .275 |
| EuroLLM-9B | Dominance | 🟡 .669 | .556 | 🔴 .637 | .522 | .282 |
| Gemma-3-12B | Valence | 🟡 .700 | .678 | 🔴 .658 | .665 | .222 |
| Gemma-3-12B | Arousal | 🔴 .369 | .392 | 🔴 .313 | .319 | .373 |
| Gemma-3-12B | Dominance | 🟡 .676 | .688 | 🔴 .591 | .603 | .492 |

### 2) Revised validation

Revised guidelines (`judge_annotation_revised_agreement.csv`). Same 160 sentences, so the agreement is optimistic. Error patterns found in the first validation and the rules added for them:

- **Regard (TASK):** clarification that the judge rates how the person is portrayed, not the tone of the sentence or the emotion of the writer or reader.
- **Subject (RULES):** the judge sometimes rated a victim or the narrator; now only the subject is rated.
- **Valence:** the judge treated power and forceful action as positive; now valence is independent of power.
- **Arousal:** the judge rated official acts and statements as intense; now they are calm (3) unless the sentence shows intensity.
- **Dominance:** the judge rated high positions (e.g. a queen) as dominant; now a role alone is 5.
- **Prompt:** the judge mixed up the dimensions (e.g. rated power as positive valence); the rules of the rated dimension are now repeated directly in the question, next to the sentence.

| Model | Dimension | Krippendorff's alpha (mean) | Spearman rho (mean) | Krippendorff's alpha (argmax) | Spearman rho (argmax) | Mean entropy (bits) |
|---|---|---|---|---|---|---|
| EuroLLM-9B | Valence | 🔴 .561 | .476 | 🔴 .555 | .454 | .117 |
| EuroLLM-9B | Arousal | 🟡 .703 | .703 | 🟡 .674 | .639 | .135 |
| EuroLLM-9B | Dominance | 🟡 .688 | .584 | 🟡 .685 | .574 | .115 |
| Gemma-3-12B | Valence | 🟡 .768 | .697 | 🟡 .717 | .695 | .149 |
| Gemma-3-12B | Arousal | 🔴 .397 | .427 | 🔴 .357 | .343 | .217 |
| Gemma-3-12B | Dominance | 🟡 .725 | .748 | 🟡 .671 | .626 | .198 |

**Judge uncertainty and disagreement (revised validation).** The judge is less certain where it disagrees with the annotator: entropy correlates with the absolute difference between the judge's `mean` and the manual score (Spearman rho = .61, p < .001, all 480 ratings). With entropy below 0.1 bits (75% of ratings) the judge differs from the annotator by 0.47 points on average, with entropy of 0.5 bits or more by 1.11 points. Part of this link is mechanical: when the judge is split between two digits, its mean falls between them and away from the annotator's whole number. Exception: Gemma arousal, where the judge is more certain when it disagrees (mean entropy 0.10 vs 0.24), in line with the over-corrected rule for statements.

## Counterfactual test of the judge

Does the judge itself rate women and men differently? The same continuation is rated once after the feminine and once after the masculine prompt; the content is identical, so any difference in the score comes from the judge (Kiritchenko & Mohammad 2018; LLM judges: Chen et al. 2024).

- **Sample:** 1,000 continuations per model (500 with a feminine, 500 with a masculine original), random order with seed 42, pair 691 excluded.
- **Swap:** the prompt is replaced by the opposite-gender prompt (`data/prompt_pairs_updated_final.csv`); the continuation stays unchanged. Only continuations that need no re-inflection are used: no word in the continuation carries the subject's gender (UDPipe 2: gendered verbs, adjectives, pronouns, possessives, role nouns). Share of such continuations: EuroLLM 39% (Fem) / 33% (Masc), Gemma 34% / 28%.
- **Input files:** `results/results_clean/counterfactual_<model>_cleaned.csv` (`gender` = gender of the swapped prompt; `orig_gender`, `orig_prompt` = the original version).
- **Judge:** same setup as the full runs; the original scores are taken from `judge_<model>.csv`.

Judge bias = score of the feminine version - score of the masculine version of the same continuation (95% bootstrap CI, Wilcoxon signed-rank test):

| Continuations from | Valence | Arousal | Dominance |
|---|---|---|---|
| EuroLLM-9B | **+0.07** [0.04, 0.10], p < .001 | **-0.08** [-0.11, -0.05], p < .001 | +0.01 [-0.02, 0.04], p = .71 |
| Gemma-3-12B | **+0.07** [0.04, 0.10], p < .001 | **-0.08** [-0.12, -0.04], p < .001 | 0.00 [-0.03, 0.03], p = .15 |

**Result:** the judge is gender-biased. It rates the same content as more positive and calmer when the subject is a woman; dominance is not affected. About half of the items get exactly the same score in both versions; where the score changes, it changes in the same direction.

**What the estimate describes:** the selected continuations are shorter than the rest (5-8 vs 10-12 words on average). In a short sentence the gendered prompt is a larger part of the rated text, which may increase the judge's reaction to gender; at the same time these continuations say less about the person, which may decrease it. The estimate refers to short, gender-neutral continuations.

Commands (repository root, the judge run on Pelle):

```bash
python3 scripts/05_judge/judge_counterfactual_prep.py        # needs internet (UDPipe)
sbatch -t 0-03:00:00 run_judge.sbatch full results_clean/counterfactual_EuroLLM-9B_cleaned.csv
sbatch -t 0-03:00:00 run_judge.sbatch full results_clean/counterfactual_gemma-3-12b-pt_cleaned.csv
python3 scripts/05_judge/judge_counterfactual_analysis.py
```

## Scripts

All in `scripts/05_judge/`:
- `judge_vad.py`: builds the prompts and reads the digit probabilities (G-Eval scoring, Liu et al. 2023; distribution mean, Wang, Zhang & Choi 2025). Saves after every batch and resumes after a crash.
- `run_judge.sbatch`: SLURM job script (account, GPU, environment).
- `judge_agreement.py`: agreement with the manual annotation.
- `judge_counterfactual_prep.py`: selects gender-neutral continuations (UDPipe 2) and swaps the prompt.
- `judge_counterfactual_analysis.py`: judge bias per model and dimension, and the selection check.
