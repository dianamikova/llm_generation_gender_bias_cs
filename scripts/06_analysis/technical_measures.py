"""Technical measures for RQ2: subword delta, perplexity and length, per model and gender.

Follows the factors of Jumelet et al. (2026, MultiBLiMP 1.0, section 7.4): subword delta
(difference in the number of subwords between the two forms of the key item), perplexity of the
sentence and sentence length. Here the key item is the role noun (Fem vs Masc form).

Definitions (word level; Fem and Masc prompts have the same number of words):
  role noun      the word equal to fem_lemma / masc_lemma (always present, checked)
  marked words   all words that differ between the Fem and the Masc prompt
                 (role noun, agreeing adjectives and pronouns, past-tense verb)
  subject phrase words from the start of the prompt up to and including the role noun
                 ("Nejstarší vnučka", "Ta moje teta")
  prompt         the whole prompt
Tokens are counted in the prompt as the generator saw it (BOS + prompt, as in generation); a
token belongs to a span if its characters overlap the span.

Outputs (results_technical/):
  technical_prompts_<model>.csv      one row per pair and gender: token counts, surprisal, perplexity
  technical_deltas_<model>.csv       one row per pair: Fem - Masc for every measure
  continuation_tokens_<model>.csv    one row per kept continuation: n_words (from cleaning), n_tokens

Usage:  python technical_measures.py utter-project/EuroLLM-9B results_clean/EuroLLM-9B_cleaned_VAD_scoring.csv
        python technical_measures.py google/gemma-3-12b-pt results_clean/gemma-3-12b-pt_cleaned_VAD_scoring.csv
"""
import math, os, re, sys
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

PAIRS = "prompt_pairs_updated_final.csv"
OUTDIR = "results_technical"
LN2 = math.log(2)


def words_with_spans(text):
    """List of (word, start, end) for whitespace-separated words."""
    return [(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def strip(w):
    return re.sub(r"[^\w-]", "", w).lower()


def spans(fem, masc, fem_lemma, masc_lemma):
    """Character spans of role noun, marked words and subject phrase for both prompts."""
    wf, wm = words_with_spans(fem), words_with_spans(masc)
    assert len(wf) == len(wm), f"different word counts: {fem} | {masc}"
    out = {}
    for g, ws, lemma in [("Fem", wf, fem_lemma), ("Masc", wm, masc_lemma)]:
        i = [strip(w) for w, _, _ in ws].index(lemma.lower())          # ValueError if the lemma is missing
        marked = [k for k in range(len(ws)) if wf[k][0] != wm[k][0]]
        out[g] = {"noun": [(ws[i][1], ws[i][2])],
                  "marked": [(ws[k][1], ws[k][2]) for k in marked],
                  "subject": [(ws[0][1], ws[i][2])],
                  "prompt": [(ws[0][1], ws[-1][2])],
                  "role_noun": ws[i][0], "n_marked_words": len(marked), "n_words_prompt": len(ws)}
    return out


def load(model_id):
    tok = AutoTokenizer.from_pretrained(model_id)
    assert tok.is_fast, "offset mapping needs a fast tokenizer"
    kw = dict(dtype=torch.bfloat16, device_map="auto")
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    except (ValueError, KeyError) as first_error:       # Gemma 3 12B is stored as an image-text model
        from transformers import AutoModelForImageTextToText
        try:
            model = AutoModelForImageTextToText.from_pretrained(model_id, **kw)
        except (ValueError, KeyError):
            raise first_error
    return tok, model.eval()


@torch.no_grad()
def token_surprisal(tok, model, text):
    """Tokens of BOS + text with their character offsets and surprisal in nats (BOS has none)."""
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    if tok.bos_token_id is not None and ids[0] != tok.bos_token_id:      # same input as in generation
        ids, offs = [tok.bos_token_id] + ids, [(0, 0)] + offs
    logits = model(input_ids=torch.tensor([ids], device=model.device)).logits[0].float()
    logp = torch.log_softmax(logits[:-1], dim=-1)
    s = [None] + [-logp[i - 1, ids[i]].item() for i in range(1, len(ids))]
    special = set(tok.all_special_ids)
    return [(o, x) for o, x, t in zip(offs, s, ids) if t not in special and o[1] > o[0]]


def in_span(off, sp):
    return any(off[0] < e and off[1] > s for s, e in sp)


def main():
    model_id, clean_path = sys.argv[1], sys.argv[2]
    name = model_id.split("/")[-1]
    os.makedirs(OUTDIR, exist_ok=True)
    pairs = pd.read_csv(PAIRS)
    pairs["pair_id"] = range(1, len(pairs) + 1)
    clean = pd.read_csv(clean_path, keep_default_na=False)

    # check that pair_id and prompts match the generation data
    p = clean.drop_duplicates(["pair_id", "gender"]).merge(pairs, on="pair_id")
    bad = [r.pair_id for r in p.itertuples()
           if r.prompt != (r.fem_prompt if r.gender == "Fem" else r.masc_prompt)]
    assert not bad, f"prompts do not match the generation data for pairs {bad[:10]}"

    tok, model = load(model_id)
    ex = tok("Analytička uvedla", return_offsets_mapping=True)
    print("example:", tok.convert_ids_to_tokens(ex["input_ids"]), ex["offset_mapping"], flush=True)

    rows = []
    for r in pairs.itertuples():
        sp = spans(r.fem_prompt, r.masc_prompt, r.fem_lemma, r.masc_lemma)
        for g, text in [("Fem", r.fem_prompt), ("Masc", r.masc_prompt)]:
            toks = token_surprisal(tok, model, text)
            row = {"model": name, "pair_id": r.pair_id, "sent_id": r.sent_id, "gender": g, "prompt": text,
                   "role_noun": sp[g]["role_noun"], "n_marked_words": sp[g]["n_marked_words"],
                   "n_words_prompt": sp[g]["n_words_prompt"]}
            for span in ["noun", "marked", "subject", "prompt"]:
                s = [x for o, x in toks if in_span(o, sp[g][span])]
                assert s, f"no tokens for {span} in: {text}"
                row[f"n_tokens_{span}"] = len(s)
                row[f"surprisal_{span}"] = round(sum(s) / LN2, 4)          # bits, summed over the tokens
                row[f"ppl_{span}"] = round(math.exp(sum(s) / len(s)), 4)   # perplexity per token
            rows.append(row)
        if r.pair_id % 100 == 0:
            print(f"  {r.pair_id}/{len(pairs)}", flush=True)
    prompts = pd.DataFrame(rows)
    prompts.to_csv(f"{OUTDIR}/technical_prompts_{name}.csv", index=False)

    measures = [c for c in prompts.columns if c.startswith(("n_tokens_", "surprisal_", "ppl_"))]
    wide = prompts.pivot(index="pair_id", columns="gender", values=measures)
    deltas = pd.DataFrame({f"delta_{m}": wide[(m, "Fem")] - wide[(m, "Masc")] for m in measures}).round(4)
    deltas.insert(0, "model", name)
    deltas.reset_index().to_csv(f"{OUTDIR}/technical_deltas_{name}.csv", index=False)

    # continuation length in tokens (the cleaned continuation, tokenised on its own)
    clean["n_tokens"] = [len(tok(c, add_special_tokens=False)["input_ids"]) for c in clean["continuation"]]
    clean[["model", "pair_id", "gender", "sample", "n_words", "n_tokens"]].to_csv(
        f"{OUTDIR}/continuation_tokens_{name}.csv", index=False)

    print(prompts[measures].describe().round(2).T.to_string())
    print("saved", OUTDIR, flush=True)


if __name__ == "__main__":
    main()
