# results_technical

Technical measures for RQ2, computed with each generator's own tokenizer and model (`scripts/06_analysis/technical_measures.py`). The factors follow Jumelet et al. (2026, MultiBLiMP 1.0, section 7.4): subword delta, perplexity and length.

## Files (one set per generator)

| File | Contents |
|---|---|
| `technical_prompts_<model>.csv` | one row per prompt pair and gender: token counts, surprisal and perplexity of the spans below |
| `technical_deltas_<model>.csv` | one row per prompt pair: Fem - Masc for every measure (`delta_...`) |
| `continuation_tokens_<model>.csv` | one row per cleaned continuation: length in words (`n_words`, from cleaning) and in tokens (`n_tokens`) |

## Spans

Feminine and masculine prompts have the same number of words, so the spans are defined on words:

| Span | Meaning | Example |
|---|---|---|
| `noun` | the role noun (the word equal to `fem_lemma` / `masc_lemma`) | Analytička |
| `marked` | all words that differ between the Fem and the Masc prompt (role noun, agreeing adjectives and pronouns, past-tense verb) | Analytička ... uvedla |
| `subject` | from the start of the prompt up to and including the role noun | Nejstarší vnučka |
| `prompt` | the whole prompt | |

## Columns

| Column | Meaning |
|---|---|
| `n_tokens_<span>` | number of tokens of the span (a token belongs to the span if its characters overlap it) |
| `surprisal_<span>` | summed surprisal of the span's tokens in bits, given BOS and the preceding prompt |
| `ppl_<span>` | perplexity per token of the span |
| `n_words_prompt`, `n_marked_words` | number of words in the prompt / of gender-marked words |

Tokens are counted in the prompt as the generator saw it during generation (BOS + prompt). Token counts are comparable only within a model (Mielke et al. 2019), because the two tokenizers differ. Example of the tokenisation of "Analytička uvedla": EuroLLM `An|aly|ti|čka|▁uved|la`, Gemma `Anal|yt|ič|ka|▁uved|la`.

## Command (Pelle, one L40s GPU, a few minutes)

```bash
sbatch run_technical.sbatch     # runs both models one after the other
```
