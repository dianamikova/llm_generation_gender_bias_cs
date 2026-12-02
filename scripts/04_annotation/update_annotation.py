"""Update the manual annotation sheets to the version-2 cleaning, keeping your scores.

For each annotated item (matched by pair_id, gender, sample) the sentence and continuation are
taken from results_clean_v2/<model>_cleaned_v2.csv. Items whose sentence changed or that are now
excluded are listed, so you can re-check or replace them.
Input:  results_clean/manual_annotation_vad_<short>.csv  (your file with scores)
Output: results_clean_v2/manual_annotation_vad_<short>_v2.csv  (nothing is overwritten)
Usage:  python update_annotation.py
"""
import pandas as pd

MODELS = {"eurollm": "EuroLLM-9B", "gemma": "gemma-3-12b-pt"}
KEY = ["pair_id", "gender", "sample"]


def read_any(path):
    """Read a CSV saved by Python (comma, UTF-8) or by Excel (semicolon, maybe cp1250)."""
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


def main():
    """Write the updated sheets and list items to re-check or replace."""
    for short, name in MODELS.items():
        ann = read_any(f"results_clean/manual_annotation_vad_{short}.csv")
        v2 = pd.read_csv(f"results_clean_v2/{name}_cleaned_v2.csv", keep_default_na=False)
        v2 = v2[KEY + ["continuation", "excluded"]].drop_duplicates(KEY)
        new = ann.drop(columns="continuation").merge(v2, on=KEY, how="left")
        new["sentence"] = [sentence(p, c) for p, c in zip(new["prompt"], new["continuation"])]
        changed = new["sentence"].values != ann["sentence"].values
        new = new[list(ann.columns) + ["excluded"]].rename(columns={"excluded": "excluded_now"})
        new.to_csv(f"results_clean_v2/manual_annotation_vad_{short}_v2.csv", sep=";", index=False, encoding="utf-8-sig")
        print(f"{short}: {changed.sum()} sentence(s) changed, re-check:", ", ".join(new.loc[changed, "annot_id"]) or "none")
        print(f"{short}: now excluded, replace:", ", ".join(new.loc[new["excluded_now"].astype(bool), "annot_id"]) or "none")


if __name__ == "__main__":
    main()
