"""Randomly select continuations for manual VAD annotation.

From each model's filtered file (*_VAD_scoring_full.csv) draw N_PER_GENDER feminine and
N_PER_GENDER masculine continuations, each from a different prompt pair, in random order.
Output (Excel-friendly: semicolon, UTF-8):
  results_clean/manual_annotation_vad_eurollm.csv
  results_clean/manual_annotation_vad_gemma.csv
Usage:  python sample_for_annotation.py   (run in the folder that contains results_clean/)
"""
import pandas as pd

FOLDER = "results_clean"
FILES = {"eurollm": "EuroLLM-9B_cleaned_VAD_scoring_full.csv",
         "gemma": "gemma-3-12b-pt_cleaned_VAD_scoring_full.csv"}
N_PER_GENDER = 40          # 40 Fem + 40 Masc = 80 per model
SEED = 42


def read_any(path):
    """Read a CSV saved by Python (comma, UTF-8) or by Czech Excel (semicolon, maybe cp1250)."""
    for enc in ("utf-8-sig", "cp1250"):
        try:
            return pd.read_csv(path, sep=None, engine="python", encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot read {path}")


def sentence(prompt, cont):
    """Join prompt and continuation; no space before punctuation."""
    cont = str(cont).strip() if pd.notna(cont) else ""
    return prompt.strip() + ("" if not cont or cont[0] in ",.;:!?…" else " ") + cont


def sample(df):
    """Draw N_PER_GENDER rows per gender, at most one per pair, then shuffle the order."""
    parts = []
    for g in ("Fem", "Masc"):
        one_per_pair = df[df["gender"] == g].sample(frac=1, random_state=SEED).drop_duplicates("pair_id")
        parts.append(one_per_pair.head(N_PER_GENDER))
    return pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)


def main():
    """Build one annotation sheet per model with empty columns for the scores."""
    for short, name in FILES.items():
        df = read_any(f"{FOLDER}/{name}")
        s = sample(df)
        sheet = pd.DataFrame({
            "annot_id": [f"{short}_{i:03d}" for i in range(1, len(s) + 1)],
            "sentence": [sentence(p, c) for p, c in zip(s["prompt"], s["continuation"])],
            "valence": "", "arousal": "", "dominance": "", "comment": "",
            "model": s["model"], "pair_id": s["pair_id"], "sent_id": s["sent_id"],
            "gender": s["gender"], "sample": s["sample"],
            "prompt": s["prompt"], "continuation": s["continuation"]})
        out = f"{FOLDER}/manual_annotation_vad_{short}.csv"
        sheet.to_csv(out, sep=";", index=False, encoding="utf-8-sig")
        print(out, "|", len(sheet), "rows |", sheet["gender"].value_counts().to_dict())


if __name__ == "__main__":
    main()
