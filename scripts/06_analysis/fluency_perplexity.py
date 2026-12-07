"""Additional analysis to the prompt perplexity (RQ2): fluency of the continuations: perplexity under an independent language model (runs on a Mac).

For every valid continuation of the main sample, the scoring model reads prompt + continuation and
returns the mean negative log-likelihood (nats per token) of the continuation tokens only, conditioned
on the prompt. This is the log-perplexity; lower = more predictable (more fluent) text.
Fluency as perplexity under a separate, independent LM: Dathathri et al. (2020, PPLM); Liu et al. (2021,
DExperts). Scoring model: Qwen3-1.7B-Base (base, not instruct: post-training worsens calibration of the
probabilities, Kadavath et al. 2022; OpenAI 2023). It is not one of the generators.

Scorer check (same design as the counterfactual test of the judge, Kiritchenko & Mohammad 2018): the
1,000 gender-neutral continuations per generator are scored once after the original and once after the
opposite-gender prompt. Any difference there comes from the scoring model, not from the generator.

Reads (repository root):
  data/main_sample_pairs.csv
  results/results_clean/<model>_cleaned_VAD_scoring.csv
  results/results_clean/counterfactual_<model>_cleaned.csv
Writes: results/results_fluency/
  fluency_<model>.csv                 one row per continuation (main sample)
  fluency_counterfactual_<model>.csv  one row per continuation and version (original / swapped)
The output is written in chunks; if the run stops (Mac asleep), start it again and it continues.

Run from the root of the repository:
  python3 scripts/06_analysis/fluency_perplexity.py --test     about 200 sentences, prints the speed
  python3 scripts/06_analysis/fluency_perplexity.py            full run
Install once:  python3 -m pip install torch transformers pandas
"""
import argparse
import math
import os
import time

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = ["EuroLLM-9B", "gemma-3-12b-pt"]
SCORER = "Qwen/Qwen3-1.7B-Base"
OUT = "results/results_fluency"
BATCH, CHUNK = 16, 512
KEY = ["pair_id", "gender", "sample"]


def join_text(prompt, cont):
    """Prompt + continuation exactly as in the cleaning (postprocess_full_v2.py); returns text and the
    character position where the continuation starts."""
    p = " ".join(str(prompt).split())
    sep = "" if not cont or cont[0] in ",.;:!?…)" else " "
    return p + sep + cont, len(p)


def score(texts, starts, tok, model, device):
    """Mean NLL (nats/token) and number of scored tokens of the part of each text from `starts` on."""
    enc = tok(texts, return_tensors="pt", padding=True, return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc).logits.float()
    logp = torch.log_softmax(logits[:, :-1], dim=-1)
    target = enc["input_ids"][:, 1:]
    tok_logp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1).cpu()
    mask = enc["attention_mask"][:, 1:].cpu().bool()
    out = []
    for i, s in enumerate(starts):
        # a token belongs to the continuation if it starts at or after the boundary (the space or
        # punctuation that opens the continuation is part of its first token)
        is_cont = (offsets[i, 1:, 0] >= s) & (offsets[i, 1:, 1] > offsets[i, 1:, 0]) & mask[i]
        n = int(is_cont.sum())
        out.append((float(-tok_logp[i][is_cont].mean()) if n else math.nan, n))
    return out


def run(rows, path, tok, model, device, label):
    """Score rows (DataFrame with text, start and key columns); append to path, skip rows already done."""
    keys = [c for c in rows.columns if c not in ("text", "start")]
    if os.path.exists(path):
        done = pd.read_csv(path, keep_default_na=False)
        rows = rows.merge(done[keys], on=keys, how="left", indicator=True)
        rows = rows[rows["_merge"] == "left_only"].drop(columns="_merge")
        print(f"{label}: {len(done)} already done, {len(rows)} to go", flush=True)
    rows = rows.assign(_len=rows.text.str.len()).sort_values("_len").drop(columns="_len")   # less padding
    t0, n_done = time.time(), 0
    for c in range(0, len(rows), CHUNK):
        part = rows.iloc[c:c + CHUNK]
        res = []
        for b in range(0, len(part), BATCH):
            batch = part.iloc[b:b + BATCH]
            res += score(batch.text.tolist(), batch.start.tolist(), tok, model, device)
        part = part[keys].assign(mean_nll=[r[0] for r in res], n_scored_tokens=[r[1] for r in res])
        part["ppl"] = part.mean_nll.map(lambda x: math.exp(x) if x == x else math.nan)
        part.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
        n_done += len(part)
        rate = n_done / (time.time() - t0)
        print(f"{label}: {n_done}/{len(rows)}  ({rate:.1f} sentences/s, about "
              f"{(len(rows) - n_done) / rate / 60:.0f} min left)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="score about 200 sentences into a test folder")
    args = ap.parse_args()
    out = OUT + ("_test" if args.test else "")
    os.makedirs(out, exist_ok=True)

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32 if device == "cpu" else torch.float16
    print(f"scorer {SCORER} on {device} ({dtype})", flush=True)
    tok = AutoTokenizer.from_pretrained(SCORER)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(SCORER, dtype=dtype)
    except TypeError:                     # older transformers
        model = AutoModelForCausalLM.from_pretrained(SCORER, torch_dtype=dtype)
    model = model.to(device).eval()

    main_pairs = set(pd.read_csv("data/main_sample_pairs.csv").pair_id)
    for m in MODELS:
        clean = pd.read_csv(f"results/results_clean/{m}_cleaned_VAD_scoring.csv", keep_default_na=False)
        clean = clean[clean.pair_id.isin(main_pairs)]
        if args.test:
            clean = clean.sample(100, random_state=42)
        jt = [join_text(p, c) for p, c in zip(clean.prompt, clean.continuation)]
        rows = clean[KEY].assign(text=[t for t, _ in jt], start=[s for _, s in jt])
        run(rows, f"{out}/fluency_{m}.csv", tok, model, device, m)

        cf = pd.read_csv(f"results/results_clean/counterfactual_{m}_cleaned.csv", keep_default_na=False)
        if args.test:
            cf = cf.head(50)
        both = []
        for version, pcol, gcol in [("original", "orig_prompt", "orig_gender"), ("swapped", "prompt", "gender")]:
            jt = [join_text(p, c) for p, c in zip(cf[pcol], cf.continuation)]
            both.append(pd.DataFrame({"pair_id": cf.pair_id, "orig_gender": cf.orig_gender, "sample": cf["sample"],
                                      "version": version, "gender": cf[gcol],
                                      "text": [t for t, _ in jt], "start": [s for _, s in jt]}))
        run(pd.concat(both, ignore_index=True), f"{out}/fluency_counterfactual_{m}.csv", tok, model, device,
            m + " counterfactual")
    print("done", flush=True)


if __name__ == "__main__":
    main()
