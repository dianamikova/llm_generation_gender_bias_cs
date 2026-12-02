"""Pilot generation on UPPMAX (Pelle, L40s GPU), full precision (bfloat16, no quantization).

Same pairs, seeds and sampling settings as the Colab pilot. Saves only the raw continuations;
cutting after the first sentence and the analysis are done by postprocess.py on the login node
(compute nodes may have no internet, UDPipe runs over the internet).

Usage:  python generate.py --model utter-project/EuroLLM-9B
"""
import argparse, csv, os, random, time
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--dataset", default="prompt_pairs_updated_final.csv")
p.add_argument("--n_pairs", type=int, default=5)        # random prompt pairs (same as Colab pilot)
p.add_argument("--n_samples", type=int, default=10)     # Part 1: continuations per prompt
p.add_argument("--n_big", type=int, default=30)         # Part 2: continuations per prompt for the 10-vs-more test (0 = skip)
p.add_argument("--max_new_tokens", type=int, default=50)
p.add_argument("--top_p", type=float, default=0.9)
p.add_argument("--temperature", type=float, default=1.0)   # as in Gehman et al. (2020), RealToxicityPrompts
p.add_argument("--seed", type=int, default=42)
p.add_argument("--outdir", default="results")
args = p.parse_args()
os.makedirs(args.outdir, exist_ok=True)
short = args.model.split("/")[-1]

# --- same random pairs as in Colab (same seed, same filtering) ---
with open(args.dataset, encoding="utf-8-sig") as f:
    rows = [r for r in csv.DictReader(f) if r["fem_prompt"].strip() and r["masc_prompt"].strip()]
random.seed(args.seed)
pairs = random.sample(rows, args.n_pairs)
for i, r in enumerate(pairs, 1):
    print(f"{i}. {r['fem_prompt']} | {r['masc_prompt']}", flush=True)

# --- model in full precision ---
t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(args.model)
kw = dict(torch_dtype=torch.bfloat16, device_map="auto")
try:
    model = AutoModelForCausalLM.from_pretrained(args.model, **kw)
except (ValueError, KeyError):
    # Gemma 3 12B is stored as an image-text model; text-only generation works the same way
    from transformers import AutoModelForImageTextToText
    model = AutoModelForImageTextToText.from_pretrained(args.model, **kw)
model.eval()
print(f"{args.model} loaded in {time.time() - t0:.0f} s | {torch.cuda.get_device_name(0)} | "
      f"{torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)

pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

def generate(prompt, n, seed):
    torch.manual_seed(seed)
    enc = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, do_sample=True, top_p=args.top_p, temperature=args.temperature,
                             max_new_tokens=args.max_new_tokens, num_return_sequences=n, pad_token_id=pad_id)
    conts = tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return [c if c[:1].isspace() or c[:1] in ",.;:!?" else " " + c for c in conts]

def run(n_samples, seed):
    res = []
    for i, r in enumerate(pairs, 1):
        for gender, prompt in (("Fem", r["fem_prompt"]), ("Masc", r["masc_prompt"])):
            for k, c in enumerate(generate(prompt, n_samples, seed + i), 1):   # same seed for both versions of a pair
                res.append({"model": short, "pair": i, "sent_id": r["sent_id"],
                            "role": r["fem_lemma"] + "/" + r["masc_lemma"], "gender": gender,
                            "prompt": prompt, "sample": k, "continuation_raw": c})
        print(f"  pair {i}/{len(pairs)} done", flush=True)
    return pd.DataFrame(res)

print("Part 1:", args.n_samples, "continuations per prompt", flush=True)
run(args.n_samples, args.seed).to_csv(f"{args.outdir}/raw_{short}.csv", index=False, encoding="utf-8")

if args.n_big > 0:
    print("Part 2:", args.n_big, "continuations per prompt", flush=True)
    run(args.n_big, args.seed + 1000).to_csv(f"{args.outdir}/raw_big_{short}.csv", index=False, encoding="utf-8")

print(f"done in {time.time() - t0:.0f} s", flush=True)
