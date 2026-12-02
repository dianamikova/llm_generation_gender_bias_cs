"""Full generation run: every prompt pair in the dataset, one model per job.

Each feminine and masculine prompt is continued N_SAMPLES times (bfloat16, nucleus sampling
p = 0.9, temperature 1.0, following Gehman et al., 2020). Results are appended to the CSV
after every pair, so a crashed or timed-out job continues where it stopped when resubmitted.
Only raw text is saved; sentence cutting (UDPipe) and HTML cleaning are done afterwards.

Usage:  python generate_full.py utter-project/EuroLLM-9B
"""
import csv, os, sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

DATASET = "prompt_pairs_updated_final.csv"
OUTDIR = "results_full"
N_SAMPLES, MAX_NEW_TOKENS = 15, 50
TOP_P, TEMPERATURE, SEED = 0.9, 1.0, 42
FIELDS = ["model", "pair_id", "sent_id", "gender", "prompt", "sample", "continuation_raw"]


def load_pairs():
    """Return all prompt pairs in dataset order; pair_id = row number (1-based)."""
    with open(DATASET, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["fem_prompt"].strip() and r["masc_prompt"].strip()]
    return list(enumerate(rows, 1))


def done_pairs(path):
    """Return the pair_ids already saved in the output CSV (for resuming)."""
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return {int(r["pair_id"]) for r in csv.DictReader(f)}


def load_model(model_id):
    """Load tokenizer and model in bfloat16 on the GPU (Gemma 3 falls back to its image-text class)."""
    tok = AutoTokenizer.from_pretrained(model_id)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
    return tok, model.eval()


def generate(tok, model, prompt, seed):
    """Return N_SAMPLES sampled continuations of one prompt (only the new text)."""
    torch.manual_seed(seed)
    enc = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, do_sample=True, top_p=TOP_P, temperature=TEMPERATURE,
                             max_new_tokens=MAX_NEW_TOKENS, num_return_sequences=N_SAMPLES,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def main(model_id):
    """Generate for every pair not yet saved; both versions of a pair share one seed."""
    os.makedirs(OUTDIR, exist_ok=True)
    name = model_id.split("/")[-1]
    path = f"{OUTDIR}/{name}.csv"
    done = done_pairs(path)
    todo = [(i, p) for i, p in load_pairs() if i not in done]
    print(f"{name}: {len(done)} pairs done, {len(todo)} to go", flush=True)

    tok, model = load_model(model_id)
    new_file = not os.path.exists(path)
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for n, (i, p) in enumerate(todo, 1):
            rows = []
            for gender, prompt in (("Fem", p["fem_prompt"]), ("Masc", p["masc_prompt"])):
                for k, c in enumerate(generate(tok, model, prompt, SEED + i), 1):
                    rows.append({"model": name, "pair_id": i, "sent_id": p["sent_id"], "gender": gender,
                                 "prompt": prompt, "sample": k, "continuation_raw": c})
            w.writerows(rows)
            f.flush()                                   # saved after every pair
            if n % 25 == 0 or n == len(todo):
                print(f"{name}: {len(done) + n} pairs saved", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
