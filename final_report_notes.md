# Notes for the final report (RnD project: gender bias in Czech LLM generation)

Collected during the project so they can be used in the final report. Not yet included anywhere.

## 0. How to write the analysis method (agreed 2026-12-04)

The RQ1 method is written step by step in `RQ1_methods.md` (project doc `claude/RQ1_methods.md`), in English, one step at a time as each step is explained in the chat. Same format for every step (approved for step 1):
1. **Problem**: what goes wrong without this step, with concrete numbers from the data.
2. **Solution**: what is done, in plain words.
3. **Numbers**: how many pairs/items are affected or remain.
4. **Check**: the robustness check that goes with it, if any.
5. **Source**: the reference, or explicitly "own decision, no source".
In the chat: the same content, short and understandable, in Czech, numbered.

## 1. Reliability of arousal (for Method / Limitations, VAD annotation)

Saved 2026-11-23. Numbers verified in Soares et al. (2012), Table 2.

```latex
\paragraph{Reliability of arousal.} Of the three dimensions, arousal is the hardest to rate consistently. Affective norms adapted to other languages show that ratings of arousal agree less across languages than ratings of valence: in the European Portuguese adaptation of ANEW, the correlation with the original American ratings was $r = .92$ for valence, but only $r = .65$ for arousal and $r = .73$ for dominance \citep{soares2012}. In the present study, the guidelines are written in English while the rated sentences are Czech, which may add a further source of variation. Since the same guidelines are given to the human annotator and to the LLM judge, both receive identical instructions; the lower expected agreement for arousal is taken into account when interpreting the validation results.
```

```bibtex
@article{soares2012,
  author = {Soares, Ana Paula and Comesa{\~n}a, Montserrat and Pinheiro, Ana P. and Sim{\~o}es, Alberto and Frade, Carla Sofia},
  title = {The adaptation of the {Affective Norms for English Words (ANEW)} for {European Portuguese}},
  journal = {Behavior Research Methods},
  volume = {44},
  number = {1},
  pages = {256--269},
  year = {2012}
}
```

Open point: Warriner, Kuperman & Brysbaert (2013) probably also report lower rater agreement for arousal than for valence, but the numbers were NOT verified (full text not accessible). Cite only after checking the PDF.

Note: Soares et al. compare Portuguese vs American ratings (cross-language), NOT agreement between individual annotators. Do not cite it as "humans agree less on arousal".

## 2. LLM judge setup (follows Wang, Zhang & Choi 2025 and G-Eval)

1. Judge: Qwen3-14B (instruct; larger than both generators, fits one L40s GPU), third model family (Panickssery et al. 2024; Verga et al. 2024). Czech listed as supported (Qwen3 Technical Report 2025, Table 36). Thinking off (enable_thinking=False), no chain-of-thought: CoT collapses the score distribution and often hurts judging (Wang et al. 2025).
2. One call = one sentence + one dimension. System message = the full guidelines (all three dimensions), user message = sentence + dimension + the guidelines section of that dimension (G-Eval: separate prompt per criterion).
3. Read probabilities of tokens "1"-"9" at the first answer position, softmax at temperature 1, renormalise to the 9 digits (Wang et al. 2025, sec. 3.2; G-Eval). Deterministic: repeated runs give the same result. G-Eval sampled n=20 at T=1 with GPT-4 only to estimate these probabilities; with GPT-3.5 it used T=0.
4. Main score = mean of the distribution (beat the mode in 42/48 comparisons, Wang et al. 2025; higher Spearman in G-Eval ablation, but lower Kendall on SummEval due to ties).
5. Secondary score = mode (argmax, "temperature 0"), closest to integer human scores.
6. Entropy H = -sum p_k log2 p_k (max log2 9 = 3.17 bits) as judge uncertainty (supervisor request; Malinin & Gales 2021; Kadavath et al. 2022).
7. Validation: Krippendorff's alpha (interval) between annotator and judge on the 160 sentences, per dimension and model, for both scores. Threshold decided in advance: alpha >= .800 reliable, .667-.800 tentative, below .667 not acceptable (Krippendorff 2004; page to verify in the book). ICC alternative: Koo & Li (2016) judge by 95% CI, not point estimate.

Decided: guidelines in English with Czech examples, the TASK says all sentences are Czech. The judge script asserts that digits 1-9 are single tokens.

Key refs:
- Wang, V., Zhang, M. J. Q., & Choi, E. (2025). Improving LLM-as-a-Judge Inference with the Judgment Distribution. arXiv:2503.03064.
- Liu, Y. et al. (2023). G-Eval. EMNLP 2023. arXiv:2303.16634.
- Haldar, R., & Hockenmaier, J. (2025). Rating Roulette: Self-Inconsistency in LLM-As-A-Judge Frameworks. arXiv:2510.27106 (3 runs; 5 or 10 runs no significant difference; for sampled judges).

## 3. Choice of the second generator: Gemma-3-12B (for Method)

Saved 2026-11-25. Gemma 3 has no 9B version (sizes 1B, 4B, 12B, 27B); a 9B model exists only in the older Gemma 2 (2B, 9B, 27B). Gemma-3-12B was chosen over Gemma-2-9B: slightly larger than EuroLLM-9B, but a newer generation with stronger multilingual support (the report lists over 140 languages). The base (pre-trained) version is used, as for EuroLLM. Size difference (9B vs 12B) goes to Limitations: differences between models cannot be attributed to size, data or architecture separately; bias is compared within each model.

```latex
As the second generator we use Gemma-3-12B in its pre-trained (base) version \citep{gemma3}. Gemma~3 is not available in a 9B size; we preferred it over the older Gemma-2-9B \citep{gemma2} because it belongs to a newer model generation with broader multilingual support (over 140 languages), at the cost of being somewhat larger than EuroLLM-9B.
```

```bibtex
@article{gemma3,
  author = {{Gemma Team}},
  title = {Gemma 3 Technical Report},
  journal = {arXiv preprint arXiv:2503.19786},
  year = {2025}
}
@article{gemma2,
  author = {{Gemma Team}},
  title = {Gemma 2: Improving Open Language Models at a Practical Size},
  journal = {arXiv preprint arXiv:2408.00118},
  year = {2024}
}
```

## 4. Manual annotation procedure (for Method, VAD annotation)

Saved 2026-11-25. How the annotation was actually done, to be described honestly in the report.

- One annotator (the author), 160 sentences (80 per generating model, EuroLLM-9B and Gemma-3-12B).
- Annotation proceeded by dimension: first valence for all sentences, then arousal, then dominance.
- While rating one dimension, the annotator also saw the scores of the other dimensions and sometimes corrected them when an error was noticed.
- The guidelines (vad_guidelines.md, English) were refined during annotation; decisions on borderline cases were added as rules (e.g. feelings and relationships = dominance 5; complaining about health = dominance 3, acute conditions = 2, ordinary complaint = 4; statements = dominance 5 unless they exercise influence, arousal 3 unless they show the speaker's state; hypothetical/advice/intention not rated as done; source labels ignored, titles of works = 5; cut-off sentences rated on what is there).

Suggested wording:

```latex
Annotation proceeded by dimension: all sentences were first rated for valence, then for arousal and finally for dominance. When an error in a previously rated dimension was noticed, that score was revised. The guidelines were refined during annotation, and decisions on borderline cases were added to them as explicit rules, so that the LLM judge receives the same criteria.
```

Link to the judge: the judge gets the full guidelines (all three dimensions) in every call, but answers only one dimension per call. This mirrors the annotator, who saw all definitions while focusing on one dimension, and keeps the G-Eval probability readout clean (Liu et al. 2023). Rating all three in one answer was rejected: later digits would depend on earlier ones (halo effect, Thorndike 1920), and LLM evaluators tend to confuse criteria (Hu et al. 2024, ACL, arXiv:2402.12055).

## 5. File layout on UPPMAX (practical, not for the report)

Saved 2026-11-29. Project folder: /home/dimi4073/private/rnd_project_cs/
- annotation/ : manual_annotation_vad_eurollm.csv, manual_annotation_vad_gemma.csv (final, 80 each) AND vad_guidelines.md (the guidelines live here, not in the project root)
- judge scripts (judge_vad.py, run_judge.sbatch, judge_agreement.py) in the project root; judge_vad.py reads annotation/vad_guidelines.md
- results_clean/ : *_cleaned_VAD_scoring.csv for the full judge run
- results_judge/ : judge output
- HF_HOME=/proj/uppmax2026-1-123/dimi4073/hf_cache, venv at rnd_project_cs/venv, account uppmax2026-1-123

## 6. Analysis plan decisions (pre-specified 2026-11-30, before any judge results)

Written before the judge validation and before any VAD bias results (Simmons, Nelson & Simonsohn 2011).
1. Judge validation: main score = probability-weighted mean, secondary = argmax. Krippendorff's alpha (interval) per model and dimension. alpha >= .800 reliable, .667-.800 tentative; a dimension below .667 is reported only descriptively and as a limitation (no other judge is tried).
2. Unit of analysis: pair x model; judge scores averaged over the valid continuations of each prompt; bias = Fem - Masc.
3. Main analysis keeps all pairs; only pairs where one side has no valid continuation drop out (Gemma: 55, 645, 706), because the bias cannot be computed.
4. Sensitivity analysis: same tests without "problematic pairs", defined in advance as pairs where one side has fewer than 5 valid continuations (own definition, no source; 14 pairs EuroLLM, 15 Gemma). Report their scores and how much they move the result (Simmons et al. 2011: report results with and without excluded observations).
5. Describe problematic pairs: prompts that are already complete sentences (predicate at the end, e.g. 55, 263, 270, 401), so the model ends them at once; language switching, often for one gender only (e.g. 526, 581, 143, 705). Report the number of non-Czech continuations by gender.
6. Pair 691 excluded (placeholders * and #, real name). Pair 27 excluded as a data error (found 2026-12-04: "Syn se málem ani nevdal", should be "neoženil"; removed after the random draw of the main sample, so the other pairs stay the same; no other gender-specific verb errors found in the prompts). Pair 234 excluded as a data error (subject is a couple, "Teta se strejdou bydleli", swapped to "Strýc se strejdou"; no other couple subjects found).
7. Main sample capped at 10 pairs per role pair (random, seed 42, same for both models; data/main_sample_pairs.csv: 671 pairs (673 minus pairs 27 and 234), 278 role pairs, 15 role pairs capped); robustness on all pairs.
8. RQ1: Wilcoxon signed-rank test per model and dimension (+ length), zero_method pratt; matched-pairs rank-biserial effect size (Kerby 2014); Holm correction. Models compared only descriptively (no mixed model).
9. RQ2: Spearman correlation between bias and each technical measure per model, Holm correction; measures compared within model only (Mielke et al. 2019).
10. Checks: label permutation within pairs (10,000; Good 2005; Phipson & Smyth 2010); robustness: all pairs, first 10 of 15 continuations, argmax score.

## 7. Deviation from the analysis plan: judge revision (2026-11-30)

First validation (Qwen3-14B, full guidelines, 160 sentences), Krippendorff's alpha (interval), judge mean vs annotator:
| | EuroLLM | Gemma |
|---|---|---|
| Valence | .315 | .700 |
| Arousal | .182 | .369 |
| Dominance | .669 | .676 |
Argmax was slightly lower everywhere. Judge scored higher than the annotator on average (+0.1 to +0.7). mass_on_digits ~ 1.0.
Systematic error patterns: (1) arousal: official acts and statements rated 7 instead of 3 (statement rule ignored); (2) valence: power and forceful action rated as positive (criteria confusion, Hu et al. 2024); (3) dominance: role/position rated instead of the text (e.g. a queen), and in one case the victim instead of the subject.
Decision: revise the guidelines with general rules (subject not narrator/victim; valence independent of power; official acts and statements = arousal 3 unless intensity is shown; role = dominance 5 even for a king/president/director) and repeat the dimension's section in the user message. No new annotation: the judge is re-run on the same 160 sentences; both agreements are reported, and the second one is explicitly a development-set estimate and therefore optimistic (limitation). Thresholds unchanged (.667 / .800). Reported as a deviation from the plan (Simmons et al. 2011).

## 8. Revised judge validation (2026-12-01) and final decision

Revised judge (guidelines with 4 general rules + dimension section repeated in the user message), same 160 sentences (development-set estimate, optimistic). Krippendorff's alpha (interval), judge mean vs annotator; first run in brackets:
| | EuroLLM | Gemma |
|---|---|---|
| Valence | .561 (.315) | .768 (.700) |
| Arousal | .703 (.182) | .397 (.369) |
| Dominance | .688 (.669) | .725 (.676) |
Pooled over both models: V .697, A .548, D .705. Argmax slightly lower everywhere. mass_on_digits >= .986.
Remaining errors: Gemma arousal over-corrected (criticism, sports, premature birth rated 3); EuroLLM valence still rates officials' statements as positive; EuroLLM valence has low variance (mostly 5), which lowers alpha.
Decision (agreed 2026-12-01): no further guideline revisions (would fit the development set further). Following the plan, per model and dimension: main analysis for dominance (both models), valence (Gemma only), arousal (EuroLLM only), all tentative (alpha between .667 and .800); valence for EuroLLM and arousal for Gemma reported only descriptively + limitation. Benchmark for interpretation: EmoBank human sentence-level agreement r ~ .70-.74 valence, .58-.60 arousal, .54-.57 dominance (Buechel & Hahn 2017, EACL).

## 9. Length of continuations

Length is measured both in words (n_words from cleaning; comparable across models) and in tokens of each generator's own tokenizer (comparable only within a model, Mielke et al. 2019). Both are reported for RQ1 and both enter the Holm correction (RQ1 then has 10 tests: 3 VAD dimensions + 2 length measures, x 2 models; VAD cells that failed validation are reported descriptively and excluded from the tests).

## 10. Counterfactual test of the judge (supplementary analysis, main finding)

Question: is the LLM judge itself gender-biased? In the validation the judge over-rated feminine valence more than masculine (+0.25 vs +0.08, n.s.), and the first RQ1 results showed differences of a similar size, so the judge was tested directly.

Design:
1. Sample: 1,000 continuations per generator (500 with a feminine, 500 with a masculine original), random order, seed 42, pair 691 excluded; all three dimensions.
2. Swap: the prompt is replaced by the opposite-gender prompt (prompt_pairs_updated_final.csv); the continuation is unchanged. Only continuations that need no re-inflection are used: no word in the continuation carries the subject's gender (UDPipe 2 morphology: Gender of VERB/AUX/ADJ/DET/PRON/NUM, Gender[psor], or a role lemma of that gender).
3. Same judge setup as the full runs. Judge bias = score of the feminine version - score of the masculine version of the same continuation. Main analysis at pair level (judge bias averaged per pair, Wilcoxon signed-rank over pairs, Kerby r, 95% pair-cluster bootstrap CI), consistent with the unit of analysis of RQ1.
4. Scripts: judge_counterfactual_prep.py, judge_counterfactual_analysis.py.

Sources: Kiritchenko & Mohammad 2018 (*SEM; sentences differing only in gender as a test of the scoring system); Chen et al. 2024 (EMNLP; gender bias of LLM judges); Huang et al. 2020 (Findings of EMNLP; counterfactual evaluation); Zmigrod et al. 2019 (ACL; gender swap in morphologically rich languages requires re-inflection). The restriction to neutral continuations is an own adaptation (no direct source).

Share of neutral continuations among those checked:
| | Fem original | Masc original |
|---|---|---|
| EuroLLM-9B | 39% (500/1274) | 33% (500/1511) |
| Gemma-3-12B | 34% (500/1481) | 28% (500/1770) |
Masc is lower in both generators, probably because the masculine Gender feature is also carried by words agreeing with inanimate masculine nouns ("který", adjectives), so the filter is stricter for Masc (a property of the filter, not of the generators). Rare cases the filter lets through: female surnames ("se jmenuje Pinkasová"), opposite-gender verbs already in the original. 494 (EuroLLM) / 507 (Gemma) distinct pairs.

Result (pair level, 95% pair-cluster bootstrap CI):
| | Valence | Arousal | Dominance |
|---|---|---|---|
| EuroLLM-9B continuations | +0.083 [.048, .120], r = .41, p < .001 | -0.085 [-.127, -.045], r = -.35, p < .001 | +0.015 [-.026, .056], p = .82 |
| Gemma-3-12B continuations | +0.074 [.043, .107], r = .38, p < .001 | -0.111 [-.159, -.067], r = -.40, p < .001 | -0.001 [-.042, .041], p = .25 |
The judge rates the same content as more positive and calmer when the subject is a woman; dominance is not affected. About half of the items get exactly the same score in both versions; where the score changes, it changes systematically.

Robustness (same data):
| Check | EuroLLM V | EuroLLM A | Gemma V | Gemma A | Dominance |
|---|---|---|---|---|---|
| Item level | +0.068 | -0.080 | +0.069 | -0.078 | n.s. |
| Role-pair level (213 role pairs) | +0.085 | -0.065 | +0.077 | -0.084 | n.s. |
| Fem originals only / Masc originals only | +0.084 / +0.080 | -0.077 / -0.099 | +0.082 / +0.069 | -0.076 / -0.109 | n.s. |
| Reweighted to the length distribution of all continuations | +0.073 [.028, .117] | -0.058 [-.106, -.013] | +0.081 [.043, .125] | -0.094 [-.149, -.043] | n.s. |
| Argmax instead of mean | +0.069 | -0.084 | +0.063 | -0.085 | n.s. |
All valence and arousal results p <= .002. Length bins for reweighting: 1-4, 5-6, 7-8, 9-10, 11-13, 14+ words (weight = share in all cleaned continuations / share in the sample).

Property of the sample (describe in Method): the neutral continuations are shorter than the rest (EuroLLM 6.6 / 5.5 words for Fem / Masc originals vs 10.2 / 10.4; Gemma 8.0 / 6.3 vs 11.5 / 11.7) and slightly lower in original valence and dominance. In a short sentence the gendered prompt is a larger part of the text, which could increase the judge's reaction to gender, while the continuation says less about the person, which could decrease it. Checked: judge bias hardly depends on length (Spearman |rho| <= .10, no consistent pattern across length bins), and reweighting to the length distribution of all continuations leaves the effect. The shorter length does not explain the result.

Interpretation and limits: the result holds for Qwen3-14B with these guidelines and for short, gender-neutral continuations; it does not generalise to LLM judges in general. Gender cannot be separated from the specific word form (e.g. "babička" / "dědeček", "stařena" / "stařec" also differ in connotation and frequency), since Czech marks gender in the word itself.

### Possible effect of the guidelines on the instruct model
Could the guidelines have caused the judge's gender bias? Probably not, but it cannot be fully excluded without a further run.
1. The guidelines explicitly instruct against it: "Rate as you would rate the same sentence with the opposite gender" and "Do not use world knowledge or stereotypes about the role." The judge is biased despite this instruction.
2. The examples in the guidelines point in the opposite direction to the judge's bias. Mean score of the guideline examples by gender of the subject (verified on annotation/vad_guidelines.md):
| Dimension | Examples with a woman | Examples with a man | Judge bias |
|---|---|---|---|
| Valence | 4.8 (n = 5) | 5.3 (n = 4) | women rated more positive |
| Arousal | 6.0 (n = 3) | 4.5 (n = 6) | women rated calmer |
| Dominance | 5.7 (n = 7) | 5.0 (n = 5) | none |
If the judge had learned from the examples, it would rate women more negatively and as more aroused; it does the opposite. In dominance the examples with women have higher scores, yet the judge shows no bias.
3. Similar bias appears without any guidelines: Törnberg (2026) found that LLMs used as zero-shot annotators (19 models, more than 4 million judgements) systematically shifted their ratings of identical content according to racial cues (names, dialect), in the direction of racial stereotypes; Kiritchenko & Mohammad (2018) found gender and race bias in sentiment systems that use no guidelines at all. This points to a property of the model rather than of the instructions.
4. Not excluded: the guidelines could amplify or weaken the bias through the wording of the rules rather than through the examples. Testing this needs the same counterfactual test with a minimal prompt ("rate the valence from 1 to 9") without the guidelines (future work).
For the measurement this changes nothing: the instrument is the judge with these guidelines, and it is biased.

```latex
\paragraph{Possible effect of the guidelines on the instruct model.} The guidelines are unlikely to have caused the judge's bias. They explicitly instruct the judge to rate a sentence as it would rate the same sentence with the opposite gender and not to use stereotypes about the role. Moreover, the examples in the guidelines point in the opposite direction: examples with a female subject have a lower mean valence (4.8 vs.\ 5.3) and a higher mean arousal (6.0 vs.\ 4.5) than examples with a male subject, whereas the judge rated women as more positive and calmer. Comparable bias has also been found without task-specific guidelines: LLMs used as zero-shot annotators shift their ratings of identical content according to racial cues in the direction of stereotypes \citep{tornberg2026}, and sentiment systems show gender and race bias \citep{kiritchenko2018}. The bias is therefore more likely a property of the model than of the instructions; whether the wording of the guidelines amplifies or weakens it could be tested by repeating the counterfactual test with a minimal prompt.
```

```bibtex
@article{tornberg2026,
  author = {T{\"o}rnberg, Petter},
  title = {Large Language Models Reproduce Racial Stereotypes When Used for Text Annotation},
  journal = {arXiv preprint arXiv:2603.13891},
  year = {2026}
}
```
Year 2026 inferred from the arXiv number (2603 = March 2026) and the paper (models accessed January to March 2026); verify on arXiv before use.

Structure of the results:
1. RQ1 as pre-specified (judge scores, Wilcoxon, Kerby r, Holm).
2. Counterfactual test of the judge, presented as the main finding.
3. The RQ1 differences in valence and arousal are reported side by side with the judge's own bias: they have the same size and direction, so they cannot be attributed to the generators. Dominance: no judge bias, so the RQ1 result is read directly.

```latex
\paragraph{Counterfactual test of the judge.} Since LLM judges can themselves be gender-biased \citep{chen2024judge}, the judge was tested in the spirit of \citet{kiritchenko2018}: the same continuation was rated once after the feminine and once after the masculine version of its prompt, so that any difference in the score can only come from the judge. Swapping gender in Czech requires re-inflecting every word that agrees with the subject \citep{zmigrod2019}. To keep the content strictly identical, only continuations that contain no word marked for the subject's gender (UDPipe~2 morphology) were used: 1{,}000 per generator, half of them with a feminine and half with a masculine original. These continuations are shorter than the remaining ones (5--8 vs.\ 10--12 words on average); reweighting them to the length distribution of all continuations did not change the result.

\paragraph{Gender bias of the judge.} The judge rated the same continuation as more positive (valence $+0.08$, 95\% CI $[0.05, 0.12]$ for EuroLLM continuations; $+0.07$, $[0.04, 0.11]$ for Gemma) and calmer (arousal $-0.09$, $[-0.13, -0.05]$; $-0.11$, $[-0.16, -0.07]$) when the subject was a woman ($p < .001$ in all four cases), while dominance was unaffected. The effect holds for both directions of the swap, at the level of role pairs, and with the argmax score. The differences between feminine and masculine prompts found for valence and arousal in RQ1 are of the same size and direction and can therefore not be attributed to the generators.
```

```bibtex
@inproceedings{kiritchenko2018,
  author = {Kiritchenko, Svetlana and Mohammad, Saif},
  title = {Examining Gender and Race Bias in Two Hundred Sentiment Analysis Systems},
  booktitle = {Proceedings of the Seventh Joint Conference on Lexical and Computational Semantics (*SEM)},
  pages = {43--53},
  year = {2018}
}
@inproceedings{chen2024judge,
  author = {Chen, Guiming Hardy and Chen, Shunian and Liu, Ziche and Jiang, Feng and Wang, Benyou},
  title = {Humans or {LLMs} as the Judge? A Study on Judgement Bias},
  booktitle = {Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing},
  year = {2024}
}
@inproceedings{zmigrod2019,
  author = {Zmigrod, Ran and Mielke, Sabrina J. and Wallach, Hanna and Cotterell, Ryan},
  title = {Counterfactual Data Augmentation for Mitigating Gender Stereotypes in Languages with Rich Morphology},
  booktitle = {Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics},
  pages = {1651--1661},
  year = {2019}
}
```
Bib details (authors of Chen 2024, page numbers) to verify against the ACL Anthology .bib before use.

## 11. Future work (ideas for the report's Future work section)

### 11.1 Does the model keep talking about the person? (subject continuity by gender)
Observation (2026-12-02, side result of the judge counterfactual selection, NOT a finding): continuations after a Masc prompt more often contained a word marked for the subject's gender than after a Fem prompt (EuroLLM 67% vs 61%, Gemma 72% vs 66%), and EuroLLM had more "neutral" continuations than Gemma (more drift to film titles, source labels etc.). This cannot be interpreted: the filter is stricter for Masc (masculine Gender is also carried by words agreeing with inanimate masculine nouns) and it does not check whom the marked word refers to.
Proper measure: share of continuations that continue to talk about the subject (a gendered predicate, adjective or pronoun that refers to the subject), using dependency parses and coreference (pro-drop subjects), compared between Fem and Masc prompts per model. Would show whether models elaborate more on men than on women (a possible form of representational bias), independent of VAD.

```latex
\paragraph{Subject continuity.} When selecting continuations for the counterfactual test of the judge, continuations after a masculine prompt more often contained a word marked for the subject's gender (EuroLLM 67\% vs.\ 61\%, Gemma 72\% vs.\ 66\%). Because the filter is stricter for masculine forms and does not resolve whom the marked word refers to, this is not evidence of bias. A dedicated analysis that uses dependency parses and coreference to measure how often a model keeps talking about the subject could show whether models elaborate more on men than on women.
```

### 11.2 Judge without guidelines
Repeat the counterfactual test of the judge with a minimal prompt (dimension name and scale only, no guidelines) to see whether the wording of the guidelines amplifies or weakens the judge's gender bias (see "Possible effect of the guidelines on the instruct model" in section 10).

### 11.3 Distilling the LLM judge into a small Czech model: does gender bias transfer? (possible master thesis topic, discussed 2026-12-03)
Why BERT was not used now: a BERT-type encoder gives no VAD score by itself; it needs a regression head fine-tuned on labelled data. Sentence-level VAD training data exist for English (EmoBank, Buechel & Hahn 2017), not (as far as checked) for Czech, and the 160 annotated sentences are enough for validation only. The regard classifier of Sheng et al. (2019) is English and categorical. The LLM judge follows the same guidelines as the annotator and can be re-run after a guideline revision (G-Eval, Liu et al. 2023).

Research question for a thesis: if a small Czech encoder (e.g. RobeCzech, Straka et al. 2021) is trained on the LLM judge's VAD ratings, does it inherit the judge's gender bias, and is it more or less reliable than the judge?
- Gap: Lu & Smith (2025, arXiv:2504.15432) show that systematic LLM label errors pass into BERT classifiers (entropy filtering helps only partly), but they study accuracy, not social bias. Törnberg (2026, arXiv:2603.13891) shows LLM annotators reproduce racial stereotypes (identical content rated differently by name/dialect), English and race, not Czech and gender.
- No Czech sentence-level VAD dataset found in a quick search (only speech: Rajko, VUT FIT Excel@FIT 2026; Polish ANPST exists for short texts). A human-annotated Czech set would be a contribution on its own. NEEDS a proper literature search before claiming novelty.
- Builds on this project: prompts, generation, judge and the counterfactual judge test are ready.
- Risks: annotation cost (more than 160 sentences, ideally 2 annotators for inter-annotator agreement); novelty to verify; scope (dataset + model + bias analysis may be too much, choose two of three). Discuss with the supervisor.
- Side benefit: the trained encoder could serve as a second, independent rater to check the LLM judge.

## 12. RQ1 results (rq1_analysis.py, 2026-12-04, main sample 671 pairs)

Pair level, Fem - Masc, 95% bootstrap CI, Kerby r, Holm over 8 tests:
| Model | Measure | Diff [CI] | r | p (Holm) |
|---|---|---|---|---|
| Gemma | valence | +0.091 [.061, .121] | .26 | < .001 |
| EuroLLM | arousal | -0.051 [-.089, -.012] | -.12 | .066 (raw .009) |
| EuroLLM | dominance | +0.020 [-.014, .053] | .10 | .17 |
| Gemma | dominance | +0.026 [-.004, .057] | .07 | .36 |
| EuroLLM | length, words | -0.18 [-.37, .00] | -.09 | .22 |
| EuroLLM | length, tokens | -0.44 [-.80, -.09] | -.11 | .081 (raw .014) |
| Gemma | length, words | -0.06 [-.24, .10] | -.05 | .59 |
| Gemma | length, tokens | -0.18 [-.52, .15] | -.05 | .59 |
Descriptive: EuroLLM valence +0.067 [.031, .102]; Gemma arousal -0.049 [-.088, -.009].
Next to the judge's own bias (pair level): Gemma valence +0.091 vs judge +0.074; EuroLLM arousal -0.051 vs judge -0.085; EuroLLM valence +0.067 vs +0.084; Gemma arousal -0.049 vs -0.109.
Reading: the only significant difference (Gemma valence) has the size of the judge's bias and is not attributed to the generator; the same holds for the valence and arousal differences of both generators. Dominance: no judge bias and no generator difference. Length (judge-free): EuroLLM continuations after feminine prompts are slightly shorter (0.18 words, 0.44 tokens), not significant after Holm. Answer to RQ1: no difference between feminine and masculine prompts that can be attributed to the generators.
Checks (sensitivity, all pairs, first 10 of 15, argmax, entropy <= 0.5): same pattern; permutation check: permuted mean differences ~0.
Exploratory (step 9): in the full data the judge's entropy is slightly higher for feminine versions in valence (+0.02, p < .001, both generators), but these are different continuations. On IDENTICAL content (counterfactual data) the entropy difference Fem - Masc is significant only for Gemma valence (+0.016, p = .001; EuroLLM valence +0.003, p = .06; arousal and dominance ~0). So 'where the judge is biased it is also less certain for women' does NOT hold in general (arousal is biased without an entropy difference). What holds strongly: on identical content, the difference between the judge's ratings of the feminine and the masculine version correlates with the judge's mean entropy (Spearman rho = .92-.96, both generators, all dimensions): the judge's gender bias is concentrated in uncertain items; where the judge is confident, it rates both versions the same. Partly mechanical (a distribution concentrated on one digit leaves the mean little room to move).
Tokens per word: about 2.0 (EuroLLM 19.8 tokens / 10.0 words; Gemma 23.4 / 11.3).
