"""Counterfactual test of the judge: how much does the judge's score change when only the gender
of the prompt changes and the continuation stays identical?

For every selected continuation (judge_counterfactual_prep.py) we have two scores from the same judge:
  original version  results/results_judge/judge_<model>.csv
  swapped version   results/results_judge/judge_counterfactual_<model>.csv
Judge bias per item = score of the Fem version - score of the Masc version (same content).
Per model and dimension: mean judge bias with a 95% bootstrap CI (10,000 resamples, seed 42),
Wilcoxon signed-rank test (zero_method="pratt"), matched-pairs rank-biserial r (Kerby, 2014),
also split by the gender of the original continuation.

Selection check (the selection itself may be biased, see the report notes): selected vs all
continuations, by original gender, on length (n_words) and on the original judge score.

Run from the root of the repository:  python scripts/05_judge/judge_counterfactual_analysis.py
Output: results/results_judge/counterfactual_judge_bias.csv, counterfactual_selection_check.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

MODELS = ["EuroLLM-9B", "gemma-3-12b-pt"]
DIMS = ["VALENCE", "AROUSAL", "DOMINANCE"]
JUDGE, CLEAN = "results/results_judge", "results/results_clean"
SEED, N_BOOT = 42, 10_000


def kerby_r(d):
    d = d[d != 0]
    r = rankdata(np.abs(d))
    return (r[d > 0].sum() - r[d < 0].sum()) / r.sum()


def boot_ci(d, rng):
    means = rng.choice(d, (N_BOOT, len(d)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main():
    rng = np.random.default_rng(SEED)
    bias_rows, check_rows = [], []
    for model in MODELS:
        sel = pd.read_csv(f"{CLEAN}/counterfactual_{model}_cleaned.csv", keep_default_na=False)
        orig = pd.read_csv(f"{JUDGE}/judge_{model}.csv")
        swap = pd.read_csv(f"{JUDGE}/judge_counterfactual_{model}.csv")
        sel["orig_id"] = model + "|" + sel.pair_id.astype(str) + "|" + sel.orig_gender + "|" + sel["sample"].astype(str)
        sel["swap_id"] = model + "|" + sel.pair_id.astype(str) + "|" + sel.gender + "|" + sel["sample"].astype(str)
        for dim in DIMS:
            o = orig[orig.dimension == dim].set_index("item_id")["mean"]
            s = swap[swap.dimension == dim].set_index("item_id")["mean"]
            m = sel.assign(score_orig=sel.orig_id.map(o), score_swap=sel.swap_id.map(s))
            missing = m[["score_orig", "score_swap"]].isna().any(axis=1).sum()
            assert missing == 0, f"{model} {dim}: {missing} items without both scores"
            # Fem version - Masc version of the same continuation
            m["judge_bias"] = np.where(m.orig_gender == "Fem", m.score_orig - m.score_swap, m.score_swap - m.score_orig)
            for subset, part in [("all", m), ("orig Fem", m[m.orig_gender == "Fem"]), ("orig Masc", m[m.orig_gender == "Masc"])]:
                d = part.judge_bias.to_numpy()
                lo, hi = boot_ci(d, rng)
                bias_rows.append({"model": model, "dimension": dim, "subset": subset, "n": len(d),
                                  "mean_judge_bias": d.mean(), "ci_low": lo, "ci_high": hi,
                                  "median": np.median(d), "share_zero": np.mean(np.abs(d) < 1e-4),
                                  "r_rb": kerby_r(d), "p": wilcoxon(d, zero_method="pratt").pvalue})

        # selection check: selected vs all continuations of the same original gender
        allc = pd.read_csv(f"{CLEAN}/{model}_cleaned_VAD_scoring.csv", keep_default_na=False)
        allc["item_id"] = model + "|" + allc.pair_id.astype(str) + "|" + allc.gender + "|" + allc["sample"].astype(str)
        wide = orig.pivot_table(index="item_id", columns="dimension", values="mean")
        allc = allc.join(wide, on="item_id")
        allc["selected"] = allc.item_id.isin(set(sel.orig_id))
        for g in ["Fem", "Masc"]:
            for flag, part in allc[allc.gender == g].groupby("selected"):
                check_rows.append({"model": model, "orig_gender": g, "group": "selected" if flag else "not selected",
                                   "n": len(part), "n_words": part.n_words.mean(),
                                   **{f"orig_{d.lower()}": part[d].mean() for d in DIMS}})

    bias = pd.DataFrame(bias_rows).round(4)
    check = pd.DataFrame(check_rows).round(3)
    bias.to_csv(f"{JUDGE}/counterfactual_judge_bias.csv", index=False)
    check.to_csv(f"{JUDGE}/counterfactual_selection_check.csv", index=False)
    pd.set_option("display.width", 200)
    print(bias[bias.subset == "all"].to_string(index=False))
    print("\nSelection check (selected vs not selected, by original gender):")
    print(check.to_string(index=False))


if __name__ == "__main__":
    main()
