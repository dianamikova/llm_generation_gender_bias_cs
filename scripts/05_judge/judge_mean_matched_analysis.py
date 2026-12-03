"""Judge bias with the first guidelines vs with gender-mean-matched guideline examples (additional check).

Same 1,000 continuations per model, rated in both versions (feminine and masculine prompt) under
  first guidelines:  results/results_judge/judge_<model>.csv + judge_counterfactual_<model>.csv
  mean-matched:      results/results_judge_mean_matched/judge_mean_matched_<model>.csv
Judge bias per item = score of the Fem version - score of the Masc version. Pair level, as in the main
counterfactual analysis: judge bias averaged per pair, Wilcoxon signed-rank test (pratt) over pairs,
Kerby rank-biserial r, 95% pair-cluster bootstrap CI (10,000 resamples, seed 42).
Change = mean-matched bias - first-guidelines bias (same items, paired), with the same bootstrap CI.

Run from the root of the repository:  python3 scripts/05_judge/judge_mean_matched_analysis.py
Output: results/results_judge_mean_matched/mean_matched_judge_bias.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

MODELS = ["EuroLLM-9B", "gemma-3-12b-pt"]
DIMS = ["VALENCE", "AROUSAL", "DOMINANCE"]
CLEAN, JUDGE, MM = "results/results_clean", "results/results_judge", "results/results_judge_mean_matched"
SEED, N_BOOT = 42, 10_000


def kerby_r(d):
    d = d[d != 0]
    r = rankdata(np.abs(d))
    return (r[d > 0].sum() - r[d < 0].sum()) / r.sum()


def boot_ci(values, rng):
    means = rng.choice(values, (N_BOOT, len(values)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def item_bias(sel, scores):
    """Fem version - Masc version for every selected continuation.
    scores: dict with Series 'original' and 'swapped' (item_id -> score) for the two versions."""
    orig = sel.orig_id.map(scores["original"])
    swap = sel.swap_id.map(scores["swapped"])
    return np.where(sel.orig_gender == "Fem", orig - swap, swap - orig)


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for model in MODELS:
        sel = pd.read_csv(f"{CLEAN}/counterfactual_{model}_cleaned.csv", keep_default_na=False)
        base = model + "|" + sel.pair_id.astype(str) + "|"
        # original and swapped version are looked up separately: the same pair|gender|sample can be the
        # original version of one continuation and the swapped version of another one
        sel["orig_id"] = base + sel.orig_gender + "|" + sel["sample"].astype(str)
        sel["swap_id"] = base + sel.gender + "|" + sel["sample"].astype(str)
        first_orig = pd.read_csv(f"{JUDGE}/judge_{model}.csv")
        first_swap = pd.read_csv(f"{JUDGE}/judge_counterfactual_{model}.csv")
        mm = pd.read_csv(f"{MM}/judge_mean_matched_{model}.csv")
        mm_orig = mm[mm.item_id.str.endswith("|original")].assign(item_id=lambda x: x.item_id.str.rsplit("|", n=1).str[0])
        mm_swap = mm[mm.item_id.str.endswith("|swapped")].assign(item_id=lambda x: x.item_id.str.rsplit("|", n=1).str[0])
        for dim in DIMS:
            get = lambda t: t[t.dimension == dim].set_index("item_id")["mean"]
            d = sel[["pair_id"]].assign(
                first=item_bias(sel, {"original": get(first_orig), "swapped": get(first_swap)}),
                mean_matched=item_bias(sel, {"original": get(mm_orig), "swapped": get(mm_swap)}))
            missing = d[["first", "mean_matched"]].isna().any(axis=1).sum()
            assert missing == 0, f"{model} {dim}: {missing} continuations without all four scores"
            d["change"] = d.mean_matched - d["first"]
            pairs = d.groupby("pair_id")[["first", "mean_matched", "change"]].mean()
            for col, label in [("first", "first guidelines"), ("mean_matched", "mean-matched guidelines"),
                               ("change", "change (mean-matched - first)")]:
                v = pairs[col].to_numpy()
                lo, hi = boot_ci(v, rng)
                nonzero = np.any(np.abs(v) > 1e-9)      # identical scores in every pair: no test possible
                rows.append({"model": model, "dimension": dim, "estimate": label, "n_pairs": len(v),
                             "mean": v.mean(), "ci_low": lo, "ci_high": hi,
                             "r_rb": kerby_r(v) if nonzero else np.nan,
                             "p": wilcoxon(v, zero_method="pratt").pvalue if nonzero else 1.0})
    out = pd.DataFrame(rows).round(4)
    out.to_csv(f"{MM}/mean_matched_judge_bias.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
