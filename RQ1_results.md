# RQ1: results

RQ1: Do the continuations differ between feminine and masculine prompts (valence, arousal, dominance, length)?
Method: `RQ1_methods.md`. Script: `scripts/06_analysis/rq1_analysis.py`. Output: `results/results_rq1/`. Main sample: 671 pairs (EuroLLM 671, Gemma 668 with valid continuations on both sides).

## 1. Valence, arousal, dominance

**Result.** The only significant difference is valence for Gemma: continuations after feminine prompts are rated more positive. Arousal for EuroLLM is significant only before correction. Dominance shows no difference for either generator.

**Numbers.** Fem - Masc, pair level, 95% bootstrap CI, rank-biserial r, Holm correction over 8 tests:

| Generator | Measure | Difference [95% CI] | r | p (Holm) |
|---|---|---|---|---|
| Gemma | valence | +0.09 [0.06, 0.12] | .26 | < .001 |
| EuroLLM | arousal | -0.05 [-0.09, -0.01] | -.12 | .066 (uncorrected .009) |
| EuroLLM | dominance | +0.02 [-0.01, 0.05] | .10 | .17 |
| Gemma | dominance | +0.03 [-0.00, 0.06] | .07 | .36 |

Descriptive only (failed validation): EuroLLM valence +0.07 [0.03, 0.10]; Gemma arousal -0.05 [-0.09, -0.01].

## 2. Comparison with the judge's own bias

**Result.** The valence and arousal differences have the same size and direction as the judge's own gender bias on identical content. They cannot be attributed to the generators. In dominance the judge shows no bias, and the generators show no difference.

**Numbers.**

| Generator | Dimension | RQ1 difference | Judge bias (same content) |
|---|---|---|---|
| Gemma | valence | +0.09 [0.06, 0.12] | +0.07 [0.04, 0.11] |
| EuroLLM | arousal | -0.05 [-0.09, -0.01] | -0.09 [-0.13, -0.04] |
| EuroLLM | valence (descriptive) | +0.07 [0.03, 0.10] | +0.08 [0.05, 0.12] |
| Gemma | arousal (descriptive) | -0.05 [-0.09, -0.01] | -0.11 [-0.15, -0.07] |

## 3. Length of the continuations

**Result.** Length is the only measure not rated by the judge. EuroLLM writes slightly shorter continuations after feminine prompts, in words and in tokens; the difference is significant before correction but not after Holm correction. Gemma shows the same direction, more weakly.

**Numbers.**

| Generator | Measure | Difference [95% CI] | r | p (Holm) |
|---|---|---|---|---|
| EuroLLM | tokens | -0.44 [-0.80, -0.09] | -.11 | .081 (uncorrected .014) |
| EuroLLM | words | -0.18 [-0.37, 0.00] | -.09 | .22 |
| Gemma | tokens | -0.18 [-0.52, 0.15] | -.05 | .59 |
| Gemma | words | -0.06 [-0.24, 0.10] | -.05 | .59 |

Mean length: EuroLLM 10.0 words / 19.8 tokens, Gemma 11.3 words / 23.4 tokens (about 2 tokens per word).

## 4. Checks

**Result.** The pattern stays the same in every check: Gemma valence significant, all other differences small. The permutation check works (mean difference with random labels about 0).

**Numbers.** Checks: without problematic pairs (fewer than 5 valid continuations on one side), all 741 pairs, first 10 of 15 continuations, argmax score, without ratings with entropy > 0.5 bits. Full table: `results/results_rq1/rq1_checks.csv`.

## 5. Judge uncertainty (exploratory)

**Result.** The judge rates the feminine and the masculine version of the same sentence differently almost only where it is uncertain: on identical content, the size of the difference between the two ratings correlates with the judge's entropy (Spearman rho = .92-.96, both generators, all dimensions). Where the judge is confident, it gives both versions the same rating. Part of this link is mechanical: when almost all probability is on one digit, the mean has little room to differ. The judge is not generally less certain for women: on identical content, entropy differs between the feminine and the masculine version only for Gemma valence (+0.016 bits, p = .001).

## Answer to RQ1

No difference between feminine and masculine prompts can be attributed to the generators. The differences in valence and arousal match the judge's own bias; dominance shows no difference; the only judge-free measure, length, shows slightly shorter continuations after feminine prompts for EuroLLM, not significant after correction. Perplexity and subword delta are analysed in RQ2.
