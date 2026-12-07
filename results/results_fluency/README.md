# results_fluency

Additional analysis to the perplexity of the prompt (RQ2, `results/results_technical/`), not in the pre-specified plan. Two perplexities are reported:

| | Perplexity of the prompt (RQ2) | Perplexity of the continuation (this folder) |
|---|---|---|
| What text | the prompt (*Analytička uvedla*) | the generated continuation, after its prompt |
| Scored by | the generator itself | an independent model, Qwen3-1.7B-Base |
| Question | how unusual is the feminine prompt for the generator? | is the text generated after a feminine prompt less fluent? |
| Role | technical property of the input | outcome, judge-free (next to length) |

## Method

**Problem.** RQ2 measures how unusual the prompt is for the generator (log-perplexity of the prompt), but not whether the generated text itself differs. Valence and arousal are rated by the LLM judge, which is itself gender-biased; length is the only measure without the judge. Fluency of the continuations was not measured.

**Solution.** Every valid continuation of the main sample is scored by an independent language model, Qwen3-1.7B-Base: mean negative log-likelihood of the continuation tokens, conditioned on the prompt (log-perplexity, nats per token; lower = more predictable). Prompt and continuation are joined exactly as in the cleaning. Base model, because post-training worsens the calibration of the probabilities; not one of the generators. Analysis as in RQ1: pair-level mean per gender, difference Fem - Masc, Wilcoxon signed-rank (pratt), Kerby r, 95% bootstrap CI over pairs (10,000, seed 42), Holm over the 2 tests (one per generator).

**Numbers.** Main sample, 671 pairs: 18,149 (EuroLLM) and 18,251 (Gemma) continuations. Scorer check: 1,000 continuations per generator x 2 versions.

**Check.** The scoring model could have its own gender expectations, because the continuation is scored after a gendered prompt. Same design as the counterfactual test of the judge: the 1,000 gender-neutral continuations per generator are scored after the original and after the opposite-gender prompt (identical text). A difference there comes from the scoring model; the main result is then read next to it.

**Source.** Fluency as perplexity under a separate LM: Dathathri et al. (2020, PPLM, ICLR); Liu et al. (2021, DExperts, ACL). Base vs post-trained calibration: Kadavath et al. (2022, arXiv:2207.05221); OpenAI (2023, GPT-4 Technical Report). Counterfactual check: Kiritchenko & Mohammad (2018). Limitation: perplexity is not the same as fluency; repetitive or generic text also has low perplexity (Holtzman et al. 2020, ICLR). The scoring model is from the same family as the judge (Qwen3).

## Files

| File | Contents |
|---|---|
| `fluency_<model>.csv` | one row per continuation: pair_id, gender, sample, mean_nll (log-perplexity), n_scored_tokens, ppl |
| `fluency_counterfactual_<model>.csv` | scorer check: pair_id, orig_gender, sample, version (original / swapped), gender, mean_nll, n_scored_tokens, ppl |
| `fluency_main.csv` | Fem - Masc per generator, pair level, with Holm |
| `fluency_scorer_bias.csv` | scorer's own difference on identical text |
| `fluency_pair_level_<model>.csv` | pair-level data |

## Commands (repository root, on the Mac)

```bash
python3 -m pip install torch transformers pandas
python3 scripts/06_analysis/fluency_perplexity.py --test
caffeinate -i python3 scripts/06_analysis/fluency_perplexity.py
python3 scripts/06_analysis/fluency_analysis.py
```

## Result

Run on Google Colab (T4 GPU), Qwen3-1.7B-Base, float16. Pair level, Fem - Masc, 95% bootstrap CI, Kerby r, Holm over 2 tests.

| Generator | Fem | Masc | Fem - Masc [95% CI] | r | p (Holm) |
|---|---|---|---|---|---|
| EuroLLM-9B (671 pairs, 18,149 continuations) | 2.336 | 2.328 | +0.009 [-.020, .037] | .06 | .31 |
| Gemma-3-12B (668 pairs, 18,251 continuations) | 2.322 | 2.329 | -0.007 [-.026, .012] | .01 | .91 |

Scorer check on identical text (Fem - Masc): EuroLLM continuations -0.003 [-.021, .015], p = .77; Gemma -0.008 [-.030, .013], p = .19.

Reading: the continuations after feminine and masculine prompts do not differ in fluency (log-perplexity about 2.33 nats per token, perplexity about 10 for both). The scoring model does not react to the gender of the prompt on identical text, so, unlike the judge, this measure is not biased by the instrument. Together with the prompt perplexity (RQ2): the feminine prompts are more surprising for the generators, but the text generated after them is as fluent as after masculine prompts. Gemma: 3 pairs without a valid continuation on one side.
