# results_judge_mean_matched

Additional check: is the judge's gender bias the same when the examples in the guidelines are matched by gender?

In `annotation/vad_guidelines.md` the examples with a female and a male subject have different mean scores (valence 4.8 vs 5.3, arousal 6.0 vs 4.5, dominance 5.7 vs 5.0). `annotation/vad_guidelines_gender_mean_matched.md` is identical except that the subject's gender is swapped in 4 of the 30 examples, so that the means are matched:

| Dimension | Examples with a woman | Examples with a man |
|---|---|---|
| Valence | 5.0 (n = 5) | 5.0 (n = 4) |
| Arousal | 5.0 (n = 4) | 5.0 (n = 5) |
| Dominance | 5.5 (n = 6) | 5.3 (n = 6) |

Swapped examples: valence 4 (Kolegyně → Kolega), valence 5 (Strýc → Teta), arousal 2 (Strýc → Teta), dominance statement example 7 (Starostka → Starosta).

The counterfactual test of the judge (`results/results_judge/README.md`) is repeated with these guidelines on the same 1,000 continuations per model. Both versions of each continuation (original and swapped prompt) are rated again, because the existing scores were made with the first guidelines. Everything else is the same as in the main runs.

## Files

| File | Contents |
|---|---|
| `judge_mean_matched_EuroLLM-9B.csv`, `judge_mean_matched_gemma-3-12b-pt.csv` | judge scores, 2,000 sentences (1,000 continuations x 2 versions) x 3 dimensions; columns as in `results/results_judge/`; `item_id` = `model|pair_id|gender|sample|version` |
| `mean_matched_judge_bias.csv` | judge bias with the first and with the mean-matched guidelines, and the change, per model and dimension |

Input: `results/results_clean/mean_matched_<model>_cleaned.csv`.

## Commands

```bash
python3 scripts/05_judge/judge_mean_matched_prep.py                                    # repository root
sbatch run_judge_mean_matched.sbatch results_clean/mean_matched_EuroLLM-9B_cleaned.csv     # Pelle
sbatch run_judge_mean_matched.sbatch results_clean/mean_matched_gemma-3-12b-pt_cleaned.csv # Pelle
python3 scripts/05_judge/judge_mean_matched_analysis.py                                # repository root
```

`run_judge_mean_matched.sbatch` runs the same `judge_vad.py` as the main runs (its default settings are unchanged) with `JUDGE_GUIDELINES=annotation/vad_guidelines_gender_mean_matched.md` and `JUDGE_OUTDIR=results_judge_mean_matched`, so the main results are not touched.

## Result

(to be added after the run)
