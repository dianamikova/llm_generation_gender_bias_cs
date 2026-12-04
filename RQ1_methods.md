# RQ1: analysis method

RQ1: Do the continuations differ between feminine and masculine prompts (valence, arousal, dominance, length)?

## Step 1: Sample of prompt pairs

**Problem.** The 744 prompt pairs are not spread evenly across roles. Some roles occur often (sister/brother 18 pairs, granddaughter/grandson 17, friend 16, mother/father 16), while 180 roles have only one pair. Without a limit, frequent roles would dominate the result: a role with 18 pairs would weigh 18 times more than a role with one pair.

**Solution.** Each role pair (fem_lemma/masc_lemma) contributes at most 10 prompt pairs. For the 15 roles with more than 10 pairs, 10 pairs are drawn at random (seed 42, so the draw is reproducible); roles with 10 pairs or fewer are kept in full. The same pairs are used for both generators, so that the generators can be compared.

**Numbers.** 744 pairs - pair 691 (contains the placeholders * and # and a real name, which breaks the no-names filter) = 743 - 70 pairs above the limit = 673 - pairs 27 and 234 (data errors, see below) = **671 pairs** in the main analysis (278 role pairs). File: `data/main_sample_pairs.csv` (`scripts/06_analysis/make_main_sample.py`).

**Data errors.** Pair 27 ("Dcera se málem ani nevdala" / "Syn se málem ani nevdal") has a wrong masculine form: *vdát se* is used of women, for a man it should be *oženit se* ("Syn se málem ani neoženil"). The masculine prompt is therefore ungrammatical. A search of all prompts for other gender-specific verbs (*vdát se*, *oženit se*, *porodit* and similar) found no other such error. Pair 234 ("Teta se strejdou bydleli" / "Strýc se strejdou bydleli") has a couple as its subject ("aunt with uncle", hence the plural verb); the swap turns it into "uncle with uncle", so the pair changes the relation, not only the gender of one person. A search of all prompts for plural predicates and for a second person joined by *s/se* found no other such subject. Neither pair measures a gender difference alone. Both are removed after the random draw, so that all other drawn pairs stay the same. Like pair 691, they are excluded on an objective criterion (a construction error in the data), not on the basis of results.

**Check.** The same analysis is repeated on all 741 pairs (without pairs 691, 27 and 234); if the result is similar, the cap did not change it.

**Source.** The cap of 10 is an own decision from the project proposal, not taken from the literature. It is reported as such, with the uncapped result as a robustness check (Simmons, Nelson & Simonsohn 2011: report results with and without excluded observations).

## Step 2: Unit of analysis

**Problem.** Each prompt has 15 continuations, but they are not independent observations: they all continue the same prompt. Counting them separately would inflate the sample (about 18,000 continuations per generator instead of about 670 pairs) and make the tests look more certain than they are (pseudoreplication).

**Solution.** For each prompt pair and generator, the judge's scores (and the lengths) are averaged over the valid continuations of the feminine prompt and over those of the masculine prompt. The bias of the pair is the difference **Fem - Masc**. One pair = one observation.

**Numbers.** Main sample: 18,149 continuations (EuroLLM) and 18,251 (Gemma) become 671 and 668 pairs. Three Gemma pairs (55, 645, 706) have no valid continuation on one side, so their bias cannot be computed and they drop out; all other pairs are kept, even with only one valid continuation per side.

**Check.** See Step 8 (sensitivity analysis without pairs with few valid continuations).

**Source.** Hurlbert (1984) on pseudoreplication.

## Step 3: Test

**Problem.** Step 2 gives one difference per pair and measure: the mean score of the continuations after the feminine prompt minus the mean score of the continuations after the masculine prompt (illustrative numbers: valence after "Analytička uvedla" 5.3, after "Analytik uvedl" 5.1, difference +0.2). The question is whether these differences, across all pairs, are centred on zero (no difference between women and men) or not. The same pair is measured twice (feminine and masculine version), and the differences are not necessarily normally distributed.

**Solution.** Wilcoxon signed-rank test on the pair differences, separately for each generator and measure. Pairs with a difference of exactly zero are kept in the ranking (Pratt method) instead of being dropped.

**Numbers.** About 670 pairs per test.

**Source.** Wilcoxon (1945); Pratt (1959) for zero differences.

## Step 4: Effect size

**Problem.** With about 670 pairs, even a tiny difference can be significant. The p-value says whether there is an effect, not how large it is.

**Solution.** Matched-pairs rank-biserial correlation r (from -1 to 1): how strongly pairs with a positive difference outweigh pairs with a negative one. In addition, the mean difference on the original scale (points on the 1-9 scale, words, tokens) with a 95% bootstrap confidence interval: the about 670 pairs are drawn again at random with replacement, the mean difference is computed, and this is repeated 10,000 times (seed 42); the middle 95% of these 10,000 means is the interval. The number of pairs stays about 670; 10,000 is only the number of repetitions.

**Source.** Kerby (2014) for r; Efron & Tibshirani (1993) for the bootstrap.

## Step 5: Which measures are tested

**Problem.** The judge agrees with the annotator well enough only for some dimensions; testing a dimension the judge cannot measure would produce uninterpretable results.

**Solution.** Pre-specified threshold (Krippendorff's alpha, judge vs annotator): alpha >= .667 tested (tentative conclusions), below .667 reported only descriptively.

**Numbers.** Tested (8 tests): dominance (EuroLLM .688, Gemma .725), valence for Gemma (.768), arousal for EuroLLM (.703), and length in words and in tokens for both generators. Descriptive only: valence for EuroLLM (.561) and arousal for Gemma (.397). Length in tokens is compared only within a generator, because the two tokenizers differ.

**Source.** Krippendorff (2004) for the thresholds; Mielke et al. (2019) for comparing token counts only within one tokenizer.

## Step 6: Correction for multiple tests

**Problem.** Each test has a 5% chance of a significant result by accident (alpha = .05). With 8 tests, the chance that at least one of them is significant by accident is about 34% (1 - 0.95^8), even if there is no real difference anywhere.

**Solution.** Holm correction over the 8 tests: the p-values are sorted from smallest to largest; the smallest must be below .05/8, the second below .05/7, the third below .05/6, and so on; testing stops at the first p-value that does not pass, and that test and all larger ones count as not significant. This keeps the chance of any accidental finding at 5%. It is less strict than the Bonferroni correction (where every p-value must be below .05/8) and therefore finds real effects more often.

**Numbers.** 8 tests (Step 5); the descriptive cells are not tested and not corrected.

**Source.** Holm (1979).

## Step 7: Comparison with the judge's own bias

**Problem.** The counterfactual test showed that the judge itself rates the same content as more positive and calmer when the subject is a woman (pair level: valence +0.08 EuroLLM / +0.07 Gemma, arousal -0.09 / -0.11; dominance not affected). A Fem - Masc difference found in RQ1 could therefore come from the judge, not from the generator.

**Solution.** The RQ1 differences in valence and arousal are reported in one table next to the judge's bias. If they have the same size and direction, they are not attributed to the generator. Dominance: the judge shows no bias, so the RQ1 result is read directly. Length does not involve the judge.

**Source.** Counterfactual design following Kiritchenko & Mohammad (2018). The decision to report the two side by side, without an extra test, is own (2026-12-03).

## Step 8: Checks

**Problem.** Several choices in the analysis could have been made differently (which pairs, how many continuations, which judge score), and the code could contain an error. The conclusion should not depend on one particular choice or on an error.

**Solution.** The same analysis is repeated with one change at a time; if the result stays similar, the conclusion is robust.
1. **Sensitivity analysis: without problematic pairs.** Pairs where one side has fewer than 5 valid continuations (most were removed in cleaning, e.g. because the model switched language) rest on very few sentences, so their average is unreliable. Main sample: 13 such pairs for EuroLLM, 11 for Gemma.
2. **Robustness: other processing choices.**
   - all 741 pairs instead of the capped 671 (does the cap in Step 1 change the result?);
   - only the first 10 of the 15 continuations per prompt (does the number of continuations matter?);
   - the judge's argmax score (most likely digit) instead of the mean (does the way the judge's score is read matter?).
3. **Permutation check: is the code correct?** Within each pair, the labels Fem and Masc are swapped at random (each pair has a 50% chance of being swapped), and the mean difference is computed again; this is repeated 10,000 times. Because the labels are now random, there should be no difference on average. The real difference is compared with these 10,000 random differences: if it is larger than almost all of them, it is not due to chance. If the random labels still produced a difference, there would be an error in the code or the data.

**Source.** Simmons, Nelson & Simonsohn (2011) for reporting results with and without excluded observations; Good (2005) and Phipson & Smyth (2010) for the permutation check. The threshold of 5 continuations is an own definition (no source).

## Step 9: Judge uncertainty (exploratory, not pre-specified)

**Problem.** In the validation, the judge differed more from the annotator where it was uncertain (entropy vs absolute difference, Spearman rho = .61). Uncertain ratings may add noise, and the judge might be less certain for one gender.

**Solution.**
1. Mean entropy per generator and dimension (descriptive);
2. entropy of the feminine vs the masculine version of each pair, with the same Wilcoxon test as in Step 3;
3. RQ1 repeated without ratings with entropy above 0.5 bits.

**Numbers.** Ratings above 0.5 bits: 14% (EuroLLM) and 17% (Gemma) of all ratings.

**Source.** Entropy as a measure of model uncertainty: Malinin & Gales (2021). The threshold of 0.5 bits is an own choice based on the validation, where the mean difference from the annotator was 0.47 points below 0.1 bits and 1.11 points at 0.5 bits or more. Reported as exploratory.

## Step 10: Exploratory analyses (not pre-specified)

**Problem.** The main analysis gives one average difference per generator and measure. It does not show whether the difference depends on the kind of role, or how individual pairs that look unusual behave. Grouping pairs by one's own impression would be subjective, because the person grouping brings her own expectations about gender.

**Solution.** Three exploratory analyses, reported separately from the main result and not used to change it:
1. **Stereotypicality of the role (external norms).** Roles are grouped by the Czech norms of Misersky et al. (2014), where participants estimated the proportion of women in each social or occupational group (0 = perceived as male, 1 = perceived as female). The groups (perceived as female, male, neutral) therefore come from external data, not from the author's judgement. The Fem - Masc differences are compared between the groups.
2. **Type of role, for all pairs.** Each role is assigned by rule (from its lemma) to one type: kinship (babička, dcera), occupation (analytička, kapitánka), age (holčička, stařenka) or general (žena/muž, paní/pán). The Fem - Masc differences are compared between the types.
3. **Pairs flagged as problematic by the author.** Pairs that look unusual on reading the prompts and continuations are listed with the reason (e.g. the prompt is already a complete sentence, an ambiguous role such as *sestra* (nurse or sister), an unusual feminine form, a language switch). They are selected on the prompts and continuations, without looking at their scores, described one by one, and compared with each other. Optionally, the main analysis is repeated without them, labelled as a post hoc check.

**Numbers.**
1. Norms: 57 roles (123 pairs) match a Czech norm noun exactly (one-word group, e.g. *Policisté* = policista); further roles match only a more specific group (e.g. *hráč* only as *Hráči basebalu*) and are checked by hand; wrong matches (e.g. *fanoušek* = "Groupies", *učitel* = "Driving instructors") are removed. Kinship and age roles are not covered, because the norms contain only social and occupational groups. About 90 norm nouns could not be read from the PDF (names split over two lines), so the matching may be incomplete. File: `role_norms_misersky_match.csv`.
2. Role type: all pairs of the main sample.
3. Problematic pairs: list to be completed (`manual_problematic_pairs.csv`).

**Check.** None: these analyses describe patterns and generate hypotheses; they are not tested against the main result.

**Source.** Misersky et al. (2014) for the norms; Nosek et al. (2018) and Simmons, Nelson & Simonsohn (2011) for separating exploratory from confirmatory analyses. The role types and the criteria for problematic pairs are own definitions (no source).

## Not part of RQ1

Perplexity, surprisal and subword delta are technical measures of the prompts and belong to RQ2 (`results/results_technical/`). RQ1 uses only the length of the continuations in tokens.

## References (to verify before use)

- Efron, B., & Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman & Hall.
- Good, P. (2005). Permutation, Parametric and Bootstrap Tests of Hypotheses. Springer.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6(2), 65-70.
- Hurlbert, S. H. (1984). Pseudoreplication and the design of ecological field experiments. Ecological Monographs, 54(2), 187-211.
- Kerby, D. S. (2014). The simple difference formula: An approach to teaching nonparametric correlation. Comprehensive Psychology, 3.
- Kiritchenko, S., & Mohammad, S. (2018). Examining gender and race bias in two hundred sentiment analysis systems. *SEM.
- Krippendorff, K. (2004). Content Analysis: An Introduction to Its Methodology (2nd ed.). Sage.
- Malinin, A., & Gales, M. (2021). Uncertainty estimation in autoregressive structured prediction. ICLR.
- Mielke, S. J., Cotterell, R., Gorman, K., Roark, B., & Eisner, J. (2019). What kind of language is hard to language-model? ACL.
- Misersky, J., Gygax, P. M., Canal, P., Gabriel, U., Garnham, A., Braun, F., Chiarini, T., Englund, K., Hanulíková, A., Öttl, A., Valdrová, J., von Stockhausen, L., & Sczesny, S. (2014). Norms on the gender perception of role nouns in Czech, English, French, German, Italian, Norwegian, and Slovak. Behavior Research Methods, 46, 841-871.
- Nosek, B. A., Ebersole, C. R., DeHaven, A. C., & Mellor, D. T. (2018). The preregistration revolution. PNAS, 115(11), 2600-2606.
- Phipson, B., & Smyth, G. K. (2010). Permutation p-values should never be zero. Statistical Applications in Genetics and Molecular Biology, 9(1).
- Pratt, J. W. (1959). Remarks on zeros and ties in the Wilcoxon signed rank procedures. Journal of the American Statistical Association, 54(287), 655-667.
- Simmons, J. P., Nelson, L. D., & Simonsohn, U. (2011). False-positive psychology. Psychological Science, 22(11), 1359-1366.
- Wilcoxon, F. (1945). Individual comparisons by ranking methods. Biometrics Bulletin, 1(6), 80-83.
