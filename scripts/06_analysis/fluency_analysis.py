"""Additional analysis to the prompt perplexity (RQ2): fluency of the continuations after feminine vs masculine prompts (exploratory, judge-free).

Measure: log-perplexity of the continuation (mean NLL in nats per token, Qwen3-1.7B-Base), from
fluency_perplexity.py. Lower = more predictable (more fluent) text.

1. Main analysis, same procedure as RQ1 (RQ1_methods.md steps 2-4, 6): per prompt pair and generator the
   mean over the valid continuations of the feminine and of the masculine prompt; difference Fem - Masc;
   Wilcoxon signed-rank (pratt) over pairs; Kerby r; 95% bootstrap CI over pairs (10,000, seed 42);
   Holm over the 2 tests (one per generator). Main sample (671 pairs).
2. Scorer check: the same gender-neutral continuation scored after the feminine and after the masculine
   prompt (identical text). Difference Fem - Masc per continuation, averaged per pair, same tests.
   If it is not zero, the scoring model itself reacts to gender, and the main result is read next to it
   (as with the judge).

Reads:  results/results_fluency/fluency_<model>.csv, fluency_counterfactual_<model>.csv
Writes: results/results_fluency/fluency_main.csv, fluency_scorer_bias.csv, fluency_pair_level_<model>.csv
Run from the root of the repository:  python3 scripts/06_analysis/fluency_analysis.py
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

MODELS = ["EuroLLM-9B", "gemma-3-12b-pt"]
OUT = "results/results_fluency"
SEED, N_BOOT = 42, 10_000


def kerby_r(d):
    d = d[d != 0]
    if len(d) == 0:
        return np.nan
    r = rankdata(np.abs(d))
    return (r[d > 0].sum() - r[d < 0].sum()) / r.sum()


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def test_row(d, rng):
    d = np.asarray(d, float)
    means = rng.choice(d, (N_BOOT, len(d)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = wilcoxon(d, zero_method="pratt").pvalue if np.any(d != 0) else 1.0
    return {"n_pairs": len(d), "mean_diff": d.mean(), "ci_low": lo, "ci_high": hi,
            "median_diff": np.median(d), "r_rb": kerby_r(d), "p": p}


def main():
    rng = np.random.default_rng(SEED)
    main_rows, bias_rows = [], []
    for m in MODELS:
        f = pd.read_csv(f"{OUT}/fluency_{m}.csv").dropna(subset=["mean_nll"])
        pairs = f.groupby(["pair_id", "gender"]).mean_nll.mean().unstack("gender").dropna()
        pairs["diff"] = pairs["Fem"] - pairs["Masc"]
        pairs.to_csv(f"{OUT}/fluency_pair_level_{m}.csv")
        main_rows.append({"model": m, "measure": "log-perplexity (nats/token)",
                          "mean_fem": pairs.Fem.mean(), "mean_masc": pairs.Masc.mean(),
                          "n_continuations": len(f), **test_row(pairs["diff"].values, rng)})

        cf = pd.read_csv(f"{OUT}/fluency_counterfactual_{m}.csv")
        wide = cf.pivot_table(index=["pair_id", "orig_gender", "sample"], columns="gender", values="mean_nll").dropna()
        wide["diff"] = wide["Fem"] - wide["Masc"]
        per_pair = wide.groupby("pair_id")["diff"].mean()
        bias_rows.append({"model": m, "measure": "scorer bias, identical text (nats/token)",
                          "n_items": len(wide), "share_identical": float((wide["diff"].abs() < 1e-6).mean()),
                          **test_row(per_pair.values, rng)})

    main_df = pd.DataFrame(main_rows)
    main_df["p_holm"] = holm(main_df.p)
    main_df.to_csv(f"{OUT}/fluency_main.csv", index=False)
    bias_df = pd.DataFrame(bias_rows)
    bias_df.to_csv(f"{OUT}/fluency_scorer_bias.csv", index=False)
    pd.set_option("display.width", 200)
    print("Fluency, Fem - Masc (pair level; negative = continuations after feminine prompts more predictable)")
    print(main_df.round(4).to_string(index=False))
    print("\nScorer check on identical text, Fem - Masc")
    print(bias_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
