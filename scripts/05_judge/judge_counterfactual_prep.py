"""Counterfactual test of the judge: build the gender-swapped versions of 1,000 continuations per model.

Idea (counterfactual evaluation, Huang et al., 2020): the same continuation is rated once after the
feminine and once after the masculine prompt. The content is identical, so any difference in the
judge's score is the judge's own gender bias (LLM judges can be gender-biased: Chen et al., 2024).
The original scores already exist (results_judge/judge_<model>.csv); only the swapped version is new.

How the swap is done (decided 2026-12-02):
  - the prompt is replaced by the opposite-gender prompt from prompt_pairs_updated_final.csv
    (already correctly inflected);
  - the continuation is kept unchanged, so only continuations that contain no word agreeing with
    or referring to the subject's gender are used ("neutral" continuations). Czech marks gender on
    past-tense verbs, adjectives and pronouns, and subjects are often dropped ("..., že byla unavená"),
    so this is checked with UDPipe 2 morphology (Straka, 2018). A continuation is NOT neutral if it
    contains a word with
      * Gender = the subject's gender and UPOS VERB, AUX, ADJ, DET, PRON or NUM, or
      * Gender[psor] = the subject's gender ("jeho", "její"), or
      * a lemma from the role list of the subject's gender (e.g. "matka", "lékař").
    This is deliberately strict: it also drops some continuations where the marked word refers to
    someone else. The share of neutral continuations is printed per gender.
  - sample: 500 continuations with a Fem original and 500 with a Masc original per model,
    random order with seed 42, pair 691 excluded.

Output (input for judge_vad.py "full" mode, a separate output file, nothing is overwritten):
  results/results_clean/counterfactual_<model>_cleaned.csv
    gender  = gender of the SWAPPED prompt (the version the judge will see)
    orig_gender, orig_prompt = the original version, for matching with results_judge/judge_<model>.csv
Judge run on Pelle (after uploading the file to results_clean/ there):
  sbatch -t 0-03:00:00 run_judge.sbatch full results_clean/counterfactual_EuroLLM-9B_cleaned.csv
  -> results_judge/judge_counterfactual_EuroLLM-9B.csv

Needs internet (UDPipe web service). Install once:  pip install pandas requests conllu
Run from the root of the repository (layout as on GitHub):
  python scripts/05_judge/judge_counterfactual_prep.py
  reads  data/prompt_pairs_updated_final.csv and results/results_clean/<model>_cleaned_VAD_scoring.csv
"""
import random, re, time
import conllu
import pandas as pd
import requests

PAIRS = "data/prompt_pairs_updated_final.csv"
CLEAN = "results/results_clean"
MODELS = ["EuroLLM-9B", "gemma-3-12b-pt"]
N_PER_GENDER = 500
SEED = 42
EXCLUDE_PAIRS = {691}
UDPIPE_URL = "https://lindat.mff.cuni.cz/services/udpipe/api/process"
BATCH = 100
AGREEING_UPOS = {"VERB", "AUX", "ADJ", "DET", "PRON", "NUM"}


def sentence(prompt, cont):
    """Prompt + continuation, joined exactly like judge_vad.py."""
    cont = str(cont).strip() if pd.notna(cont) else ""
    return str(prompt).strip() + ("" if not cont or cont[0] in ",.;:!?…" else " ") + cont


def udpipe(texts, tries=5):
    """Parse one sentence per text (presegmented) and return a list of TokenLists with character ranges."""
    data = "\n".join(" ".join(t.split()) for t in texts)
    for i in range(tries):
        try:
            r = requests.post(UDPIPE_URL, timeout=180, data={
                "model": "czech", "tokenizer": "presegmented;ranges", "tagger": "", "parser": "", "data": data})
            r.raise_for_status()
            parsed = conllu.parse(r.json()["result"])
            assert len(parsed) == len(texts), "UDPipe returned a different number of sentences"
            return parsed
        except (requests.RequestException, AssertionError) as e:
            if i == tries - 1:
                raise
            print("  UDPipe retry:", e, flush=True)
            time.sleep(2 ** i)


def words_with_start(toklist):
    """Syntactic words with the character offset where their surface token starts
    (words inside a multiword token such as 'abych' get the offset of that token)."""
    out, mwt_start, mwt_end = [], None, None
    for t in toklist:
        misc = t["misc"] or {}
        rng = misc.get("TokenRange")
        start = int(rng.split(":")[0]) if rng else None
        if isinstance(t["id"], tuple):
            if t["id"][1] == "-":
                mwt_start, mwt_end = start, t["id"][2]
            continue
        if not isinstance(t["id"], int):
            continue
        if start is None and mwt_end is not None and t["id"] <= mwt_end:
            start = mwt_start
        out.append((t, start))
    return out


def gendered(value, gender):
    return value is not None and gender in str(value).split(",")


def marked_words(toklist, cont_start, gender, person_lemmas):
    """Words of the continuation that carry the subject's gender (empty list = neutral)."""
    hits = []
    for t, start in words_with_start(toklist):
        if start is None or start < cont_start:
            continue
        feats = t["feats"] or {}
        lemma = (t["lemma"] or "").lower()
        if (t["upos"] in AGREEING_UPOS and gendered(feats.get("Gender"), gender)) \
                or gendered(feats.get("Gender[psor]"), gender) \
                or lemma in person_lemmas[gender]:
            hits.append(t["form"])
    return hits


def main():
    pairs = pd.read_csv(PAIRS)
    pairs["pair_id"] = range(1, len(pairs) + 1)
    swap = {(r.pair_id, "Fem"): r.masc_prompt for r in pairs.itertuples()}
    swap.update({(r.pair_id, "Masc"): r.fem_prompt for r in pairs.itertuples()})
    person_lemmas = {"Fem": set(pairs.fem_lemma.str.lower()), "Masc": set(pairs.masc_lemma.str.lower())}

    for model in MODELS:
        d = pd.read_csv(f"{CLEAN}/{model}_cleaned_VAD_scoring.csv", keep_default_na=False)
        d = d[~d.pair_id.isin(EXCLUDE_PAIRS)]
        rows = []
        for gender in ["Fem", "Masc"]:
            cand = d[d.gender == gender].to_dict("records")
            random.Random(SEED).shuffle(cand)
            chosen, checked = [], 0
            for start in range(0, len(cand), BATCH):
                batch = cand[start:start + BATCH]
                texts = [sentence(r["prompt"], r["continuation"]) for r in batch]
                for r, text, tl in zip(batch, texts, udpipe(texts)):
                    checked += 1
                    # UDPipe's TokenRange counts characters in the whole request, not per sentence,
                    # so the continuation starts at (start of this sentence) + (length of the prompt)
                    first = next(st for _, st in words_with_start(tl) if st is not None)
                    cont_start = first + len(" ".join(str(r["prompt"]).split()))
                    if not marked_words(tl, cont_start, gender, person_lemmas):
                        chosen.append(r)
                    if len(chosen) == N_PER_GENDER:
                        break
                print(f"  {model} {gender}: checked {checked}, neutral {len(chosen)}", flush=True)
                if len(chosen) == N_PER_GENDER:
                    break
                time.sleep(1)                              # be polite to the public API
            print(f"{model} {gender}: {len(chosen)} neutral of {checked} checked "
                  f"({len(chosen) / checked:.0%})", flush=True)
            other = "Masc" if gender == "Fem" else "Fem"
            for r in chosen:
                rows.append({"model": model, "pair_id": r["pair_id"], "sent_id": r["sent_id"],
                             "gender": other, "sample": r["sample"],
                             "prompt": swap[(r["pair_id"], gender)], "continuation": r["continuation"],
                             "orig_gender": gender, "orig_prompt": r["prompt"]})
        out = f"{CLEAN}/counterfactual_{model}_cleaned.csv"
        pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8")
        print("saved", out, len(rows), "rows", flush=True)


if __name__ == "__main__":
    main()
