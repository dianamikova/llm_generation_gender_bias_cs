"""Input for the check with gender-mean-matched guideline examples (additional, 2026-12-04).

annotation/vad_guidelines_gender_mean_matched.md is identical to annotation/vad_guidelines.md except
that the subject's gender is swapped in 4 of the 30 examples, so that examples with women and with men
have the same mean score per dimension (valence 5.0 / 5.0, arousal 5.0 / 5.0, dominance 5.5 / 5.3).
The counterfactual test of the judge is repeated with these guidelines on the same 1,000 continuations
per model. Both versions of each continuation (original prompt and swapped prompt) are rated again,
because the existing scores were made with the first guidelines.

Reads:  results/results_clean/counterfactual_<model>_cleaned.csv (judge_counterfactual_prep.py)
Writes: results/results_clean/mean_matched_<model>_cleaned.csv (2,000 rows: original + swapped version;
        item_id = model|pair_id|gender|sample|version)

Run from the root of the repository (no internet needed):
  python3 scripts/05_judge/judge_mean_matched_prep.py
"""
import pandas as pd

CLEAN = "results/results_clean"
MODELS = ["EuroLLM-9B", "gemma-3-12b-pt"]


def main():
    for model in MODELS:
        cf = pd.read_csv(f"{CLEAN}/counterfactual_{model}_cleaned.csv", keep_default_na=False)
        swapped = cf.assign(version="swapped")
        original = cf.assign(version="original", gender=cf.orig_gender, prompt=cf.orig_prompt)
        out = pd.concat([original, swapped], ignore_index=True)
        # the original version of one continuation can have the same pair, gender and sample as the
        # swapped version of another one, so the version is part of the item_id
        out.insert(0, "item_id", out.model + "|" + out.pair_id.astype(str) + "|" + out.gender + "|"
                   + out["sample"].astype(str) + "|" + out.version)
        assert not out.item_id.duplicated().any()
        path = f"{CLEAN}/mean_matched_{model}_cleaned.csv"
        out.to_csv(path, index=False, encoding="utf-8")
        print(f"saved {path}: {len(out)} rows ({len(cf)} continuations x 2 versions)")


if __name__ == "__main__":
    main()
