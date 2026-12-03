"""LLM judge for valence, arousal and dominance (VAD), G-Eval style.

Setup (decided 2026-11-25/29, see project notes):
  - judge Qwen3-14B (instruct), thinking off, no chain-of-thought (Wang, Zhang & Choi, 2025)
  - one call = one sentence + one dimension; the system message holds the full guidelines
    (annotation/vad_guidelines.md, all three dimensions); the user message gives the sentence,
    names the dimension and repeats that dimension's section of the guidelines (revision 2026-11-30,
    after the first validation showed that the judge mixed up the dimensions)
  - no generation: one forward pass, probabilities of the tokens "1".."9" at the first answer
    position, softmax at temperature 1, renormalised to the 9 digits (Wang et al., 2025; G-Eval)
  - saved per sentence and dimension: p1..p9, mean (main score), argmax ("temperature 0"),
    entropy in bits, and mass_on_digits (how much probability the model put on 1..9 at all)

Modes:
  python judge_vad.py annotation
      scores the 160 manually annotated sentences (annotation/manual_annotation_vad_*.csv)
      -> results_judge/judge_annotation_revised.csv  (the first run is kept as judge_annotation.csv)
  python judge_vad.py full results_clean/EuroLLM-9B_cleaned_VAD_scoring.csv
      scores every continuation of one model
      -> results_judge/judge_<model>.csv
Results are appended after every batch; a stopped job continues where it ended when resubmitted.
Check with gender-mean-matched guideline examples (2026-12-04): run_judge_mean_matched.sbatch sets
JUDGE_GUIDELINES=annotation/vad_guidelines_gender_mean_matched.md and JUDGE_OUTDIR=results_judge_mean_matched.
"""
import csv, glob, os, re, sys, time
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "Qwen/Qwen3-14B"
# defaults = main runs; the mean-matched check sets both through run_judge_mean_matched.sbatch
GUIDELINES = os.environ.get("JUDGE_GUIDELINES", "annotation/vad_guidelines.md")
OUTDIR = os.environ.get("JUDGE_OUTDIR", "results_judge")
DIMS = ["VALENCE", "AROUSAL", "DOMINANCE"]
BATCH = int(os.environ.get("JUDGE_BATCH", "4"))   # prompts per forward pass; 16 ran out of GPU memory with the long prompt
USER_TEMPLATE = ("Sentence: {sentence}\n\n"
                 "Rate the subject person on {dim}, following the guidelines. "
                 "The rules for {dim} are repeated here:\n\n{rules}\n\n"
                 "Answer with a single digit from 1 to 9.")


def sentence(prompt, cont):
    """Prompt + continuation, joined exactly like the manual annotation sheets."""
    cont = str(cont).strip() if pd.notna(cont) else ""
    return str(prompt).strip() + ("" if not cont or cont[0] in ",.;:!?…" else " ") + cont


def load_items(mode, path=None):
    """Return a table with the id columns, the sentence and the output file name."""
    if mode == "annotation":
        parts = []
        for f in sorted(glob.glob("annotation/manual_annotation_vad_*.csv")):
            d = pd.read_csv(f, sep=None, engine="python", encoding="utf-8-sig")
            parts.append(d[["annot_id", "model", "pair_id", "gender", "sample", "sentence"]])
        items = pd.concat(parts, ignore_index=True)
        items["item_id"] = items["annot_id"]
        return items, f"{OUTDIR}/judge_annotation_revised.csv"
    d = pd.read_csv(path, keep_default_na=False)
    d["sentence"] = [sentence(p, c) for p, c in zip(d["prompt"], d["continuation"])]
    if "item_id" not in d.columns:      # the mean-matched input brings its own item_id (with the version)
        d["item_id"] = d["model"] + "|" + d["pair_id"].astype(str) + "|" + d["gender"] + "|" + d["sample"].astype(str)
    name = os.path.basename(path).split("_cleaned")[0]
    return d[["item_id", "model", "pair_id", "gender", "sample", "sentence"]], f"{OUTDIR}/judge_{name}.csv"


def done_keys(path):
    """(item_id, dimension) pairs already saved, for resuming. A row cut off by a crash
    (incomplete last line) is removed first, so it is scored again."""
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        text = f.read()
    rows = list(csv.DictReader(text.splitlines()))
    header = text.splitlines()[0].split(",")
    good = [r for r in rows if r.get("mass_on_digits") not in (None, "")]
    if len(good) < len(rows) or not text.endswith("\n"):
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=header)
            w.writeheader()
            w.writerows(good)
        print(f"removed {len(rows) - len(good)} incomplete row(s) from {path}", flush=True)
    return {(r["item_id"], r["dimension"]) for r in good}


def safe_flush(f, tries=20):
    """Flush the output file; the cluster file system sometimes refuses a write for a moment
    (BlockingIOError), so wait and try again instead of crashing."""
    for i in range(tries):
        try:
            return f.flush()
        except BlockingIOError:
            time.sleep(min(2 ** i, 60))
    f.flush()


def load_judge():
    """Tokenizer (left padding for batches) and model in bfloat16; checks that 1..9 are single tokens."""
    tok = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="auto").eval()
    digit_ids = []
    for d in range(1, 10):
        ids = tok.encode(str(d), add_special_tokens=False)
        assert len(ids) == 1, f"digit {d} is not a single token: {ids}"
        digit_ids.append(ids[0])
    return tok, model, torch.tensor(digit_ids)


def section(guide, dim):
    """Text of one dimension's section of the guidelines (from '## DIM' to the next '## ')."""
    m = re.search(rf"^## {dim}\n(.*?)(?=^## |\Z)", guide, flags=re.M | re.S)
    assert m, f"section {dim} not found in the guidelines"
    return m.group(1).strip()


def build_prompt(tok, guide, sent, dim):
    """Chat prompt: full guidelines as system message; sentence, dimension and that dimension's
    section as user message; thinking off."""
    msgs = [{"role": "system", "content": guide},
            {"role": "user", "content": USER_TEMPLATE.format(sentence=sent, dim=dim, rules=section(guide, dim))}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


@torch.no_grad()
def score_batch(tok, model, digit_ids, prompts):
    """Return one dict per prompt with p1..p9, mean, argmax, entropy and mass_on_digits."""
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    pos = (enc["attention_mask"].cumsum(-1) - 1).clamp_min(0)      # positions ignore the left padding
    hidden = model.model(**enc, position_ids=pos).last_hidden_state[:, -1]   # last position only (saves memory)
    probs_all = torch.softmax(model.lm_head(hidden).float(), dim=-1)  # temperature 1
    p = probs_all[:, digit_ids.to(model.device)]
    mass = p.sum(-1)
    p = p / mass.unsqueeze(-1)
    k = torch.arange(1, 10, device=p.device, dtype=p.dtype)
    out = []
    for i in range(len(prompts)):
        pi = p[i]
        row = {f"p{d}": round(pi[d - 1].item(), 6) for d in range(1, 10)}
        row["mean"] = round((pi * k).sum().item(), 4)
        row["argmax"] = int(pi.argmax().item()) + 1
        row["entropy"] = round(-(pi * pi.clamp_min(1e-12).log2()).sum().item(), 4)
        row["mass_on_digits"] = round(mass[i].item(), 4)
        out.append(row)
    return out


def main():
    mode = sys.argv[1]
    items, path = load_items(mode, sys.argv[2] if len(sys.argv) > 2 else None)
    os.makedirs(OUTDIR, exist_ok=True)
    guide = open(GUIDELINES, encoding="utf-8").read()
    print(f"guidelines: {GUIDELINES} | output: {path}", flush=True)
    done = done_keys(path)
    todo = [(r, dim) for r in items.to_dict("records") for dim in DIMS if (r["item_id"], dim) not in done]
    todo.sort(key=lambda t: len(t[0]["sentence"]))   # similar lengths in one batch: less padding and memory; scores do not depend on the order
    print(f"{len(items)} sentences x {len(DIMS)} dimensions; {len(done)} done, {len(todo)} to go", flush=True)
    if not todo:
        return
    tok, model, digit_ids = load_judge()
    r0, d0 = todo[0]
    print("--- example prompt (end) ---\n" + build_prompt(tok, guide, r0["sentence"], d0)[-400:] + "\n---", flush=True)
    fields = ["item_id", "model", "pair_id", "gender", "sample", "dimension"] + \
             [f"p{d}" for d in range(1, 10)] + ["mean", "argmax", "entropy", "mass_on_digits"]
    new_file = not os.path.exists(path)
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new_file:
            w.writeheader()
        for start in range(0, len(todo), BATCH):
            chunk = todo[start:start + BATCH]
            prompts = [build_prompt(tok, guide, r["sentence"], dim) for r, dim in chunk]
            for (r, dim), s in zip(chunk, score_batch(tok, model, digit_ids, prompts)):
                w.writerow({**{c: r[c] for c in ["item_id", "model", "pair_id", "gender", "sample"]},
                            "dimension": dim, **s})
            safe_flush(f)
            if (start // BATCH) % 50 == 0:
                print(f"  {min(start + BATCH, len(todo))}/{len(todo)}", flush=True)
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
