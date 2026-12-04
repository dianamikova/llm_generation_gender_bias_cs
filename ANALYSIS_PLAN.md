# Analysis plan

Pre-specified on 2026-11-30, before the judge validation and before any VAD bias results (Simmons, Nelson & Simonsohn 2011). Deviations and additions decided later are listed at the end, with their dates.

## 1. Judge validation

- Main score = probability-weighted mean of the judge's digit distribution; secondary score = argmax.
- Krippendorff's alpha (interval) between the annotator and the judge, per generator and dimension, on 160 sentences (80 per generator).
- Thresholds (Krippendorff 2004): alpha >= .800 reliable; .667-.800 tentative conclusions; < .667 reported only descriptively and as a limitation (no other judge is tried).

## 2. Unit of analysis and sample

- Unit: prompt pair x generator. Judge scores are averaged over the valid continuations of each prompt; bias = Fem - Masc.
- Main sample: at most 10 pairs per role pair (fem_lemma|masc_lemma), drawn at random with seed 42, same pairs for both generators (`data/main_sample_pairs.csv`: 671 pairs, 278 role pairs, 15 role pairs capped; see the deviation of 2026-12-04). Robustness: all pairs.
- Pair 691 is excluded (placeholders * and #, a real name).
- Main analysis keeps all pairs; only pairs where one side has no valid continuation drop out, because the bias cannot be computed.
- Sensitivity analysis: the same tests without "problematic pairs", defined in advance as pairs where one side has fewer than 5 valid continuations (own definition, no source; 14 pairs EuroLLM, 15 Gemma). Their scores and their effect on the result are reported.
- Problematic pairs are described: prompts that are already complete sentences, and language switching (number of non-Czech continuations by gender).

## 3. RQ1: differences between feminine and masculine prompts

- Wilcoxon signed-rank test per generator and measure, zero_method = "pratt"; effect size: matched-pairs rank-biserial correlation (Kerby 2014); Holm correction.
- Measures: the VAD dimensions that passed validation, and length of the continuation in words (n_words, comparable across generators) and in tokens (each generator's tokenizer, comparable within a generator only; Mielke et al. 2019). VAD cells that failed validation are reported descriptively and are not tested.
- Generators are compared only descriptively (no mixed model).

## 4. RQ2: relation to technical measures

- Spearman correlation between the bias (Fem - Masc) and each technical measure (subword delta, perplexity, length) per generator, Holm correction. Measures are compared within a generator only (Mielke et al. 2019).

## 5. Checks

- Label permutation within pairs (10,000 permutations; Good 2005; Phipson & Smyth 2010).
- Robustness: all pairs instead of the main sample; first 10 of the 15 continuations; argmax instead of mean.

## Deviations and additions

**2026-11-30: judge revision.** The first validation was low (alpha .182-.700). The guidelines were revised with four general rules and the dimension's section was repeated in the user message. The judge was re-run on the same 160 sentences, so the second agreement is a development-set estimate (optimistic). Thresholds unchanged. Final decision (2026-12-01): no further revisions; analysed are dominance (both generators), valence (Gemma only) and arousal (EuroLLM only).

**2026-12-01: length.** Measured both in words and in tokens; both enter the Holm correction of RQ1.

**2026-12-04: pairs 27 and 234 excluded (data errors).** Pair 27: the masculine prompt "Syn se málem ani nevdal" is ungrammatical (for a man: *oženit se*). Pair 234: the subject is a couple ("Teta se strejdou bydleli"), and the swap turns it into "Strýc se strejdou", changing the relation, not only the gender. Neither pair measures a gender difference alone. Excluded on these objective criteria, like pair 691, not on the basis of results; removed after the random draw of the main sample, so all other drawn pairs stay the same (671 pairs). A search of all prompts found no other gender-specific verb errors and no other couple subjects.

**2026-12-02/03: counterfactual test of the judge (supplementary analysis).** After the first RQ1 results, the judge was tested for gender bias: 1,000 gender-neutral continuations per generator rated after the original and after the opposite-gender prompt (identical content). Result: the judge rates women's versions +0.07 in valence and -0.08 in arousal (p < .001), no bias in dominance. This is reported as the main finding. RQ1 is answered as planned; its valence and arousal differences are reported side by side with the judge's own bias and are not attributed to the generators when they are of the same size. No re-scoring was done.
