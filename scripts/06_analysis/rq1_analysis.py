"""RQ1: do the continuations differ between feminine and masculine prompts?

Implements steps 2-9 of RQ1_methods.md (step 1, the main sample, is made by make_main_sample.py;
step 10, the exploratory analyses, is a separate script).

Step 2  unit of analysis: per prompt pair and generator, the mean over the valid continuations of the
        feminine and of the masculine prompt; bias = Fem - Masc
Step 3  Wilcoxon signed-rank test over pairs (zero_method="pratt")
Step 4  matched-pairs rank-biserial r (Kerby 2014); mean difference with a 95% bootstrap CI over pairs
        (10,000 resamples, seed 42)
Step 5  tested: dominance (both), valence (Gemma), arousal (EuroLLM), length in words and in tokens (both)
        = 8 tests; valence (EuroLLM) and arousal (Gemma) descriptive only
Step 6  Holm correction over the 8 tests
Step 7  valence and arousal next to the judge's own bias (counterfactual test, pair level)
Step 8  checks: sensitivity (without pairs with < 5 valid continuations on one side), all pairs,
        first 10 of 15 continuations, argmax score, permutation of the Fem/Masc labels within pairs
Step 9  judge uncertainty (exploratory): mean entropy, entropy Fem vs Masc, RQ1 without ratings
        with entropy > 0.5 bits

Reads (repository root):
  data/main_sample_pairs.csv, data/prompt_pairs_updated_final.csv
  results/results_clean/<model>_cleaned_VAD_scoring.csv        valid continuations, n_words
  results/results_technical/continuation_tokens_<model>.csv    n_tokens
  results/results_judge/judge_<model>.csv                      judge scores
  results/results_judge/judge_counterfactual_<model>.csv and results/results_clean/counterfactual_<model>_cleaned.csv
Writes: results/results_rq1/
  rq1_main.csv              step 3-6 (8 tests + 2 descriptive cells)
  rq1_judge_comparison.csv  step 7
  rq1_checks.csv            step 8 (each variant with its own Holm correction over the 8 tests)
  rq1_permutation.csv       step 8, permutation check
  rq1_entropy.csv           step 9
  rq1_pair_level_<model>.csv  the pair-level data (Fem, Masc, difference per measure)

Run from the root of the repository:  python3 scripts/06_analysis/rq1_analysis.py
Install once:  python3 -m pip install pandas numpy scipy
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

MODELS = ["EuroLLM-9B", "gemma-3-12b-pt"]
DIMS = ["VALENCE", "AROUSAL", "DOMINANCE"]
LENGTHS = ["n_words", "n_tokens"]
TESTED = {("EuroLLM-9B", "DOMINANCE"), ("gemma-3-12b-pt", "DOMINANCE"), ("gemma-3-12b-pt", "VALENCE"),
          ("EuroLLM-9B", "AROUSAL")} | {(m, l) for m in MODELS for l in LENGTHS}
EXCLUDED_PAIRS = {691, 27, 234}          # same exclusions as the main sample (data errors)
MIN_VALID = 5                             # sensitivity analysis: problematic = fewer than 5 on one side
ENTROPY_MAX = 0.5                         # step 9: uncertain ratings, in bits
SEED, N_BOOT, N_PERM = 42, 10_000, 10_000
OUT = "results/results_rq1"


# ---------- statistics ----------
def kerby_r(d):
    d = d[d != 0]
    if len(d) == 0:
        return np.nan
    r = rankdata(np.abs(d))
    return (r[d > 0].sum() - r[d < 0].sum()) / r.sum()


def boot_ci(d, rng):
    means = rng.choice(d, (N_BOOT, len(d)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def holm(pvals):
    """Holm-adjusted p-values (same order as the input)."""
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
    lo, hi = boot_ci(d, rng)
    p = wilcoxon(d, zero_method="pratt").pvalue if np.any(d != 0) else 1.0
    return {"n_pairs": len(d), "mean_diff": d.mean(), "ci_low": lo, "ci_high": hi,
            "median_diff": np.median(d), "r_rb": kerby_r(d), "p": p}


# ---------- data ----------
def continuation_table(model):
    """One row per valid continuation: judge scores (mean, argmax, entropy) per dimension, n_words, n_tokens."""
    clean = pd.read_csv(f"results/results_clean/{model}_cleaned_VAD_scoring.csv", keep_default_na=False)
    clean = clean[["pair_id", "gender", "sample", "n_words"]]
    tok = pd.read_csv(f"results/results_technical/continuation_tokens_{model}.csv")[["pair_id", "gender", "sample", "n_tokens"]]
    judge = pd.read_csv(f"results/results_judge/judge_{model}.csv")
    wide = judge.pivot_table(index=["pair_id", "gender", "sample"], columns="dimension",
                             values=["mean", "argmax", "entropy"])
    wide.columns = [f"{dim}_{val}" for val, dim in wide.columns]
    t = clean.merge(tok, on=["pair_id", "gender", "sample"], how="left").merge(
        wide.reset_index(), on=["pair_id", "gender", "sample"], how="left")
    missing = t[[f"{d}_mean" for d in DIMS] + ["n_tokens"]].isna().any(axis=1).sum()
    assert missing == 0, f"{model}: {missing} continuations without judge scores or token counts"
    return t


def pair_level(t, pairs, score="mean", entropy_max=None):
    """Fem and Masc means per pair for every measure; pairs with no valid continuation on one side drop out."""
    t = t[t.pair_id.isin(pairs)]
    cols = {}
    for dim in DIMS:
        x = t[["pair_id", "gender", f"{dim}_{score}", f"{dim}_entropy"]]
        if entropy_max is not None:
            x = x[x[f"{dim}_entropy"] <= entropy_max]
        cols[dim] = x.groupby(["pair_id", "gender"])[f"{dim}_{score}"].mean()
    for l in LENGTHS:
        cols[l] = t.groupby(["pair_id", "gender"])[l].mean()
    wide = pd.DataFrame(cols).unstack("gender")
    out = {}
    for m in DIMS + LENGTHS:
        f, k = wide[(m, "Fem")], wide[(m, "Masc")]
        ok = f.notna() & k.notna()
        out[m] = pd.DataFrame({"Fem": f[ok], "Masc": k[ok], "diff": (f - k)[ok]})
    return out


def run_tests(levels_by_model, rng, label):
    rows = []
    for model, levels in levels_by_model.items():
        for m in DIMS + LENGTHS:
            d = levels[m]
            row = {"analysis": label, "model": model, "measure": m,
                   "status": "tested" if (model, m) in TESTED else "descriptive",
                   "mean_fem": d.Fem.mean(), "mean_masc": d.Masc.mean(), **test_row(d["diff"], rng)}
            rows.append(row)
    df = pd.DataFrame(rows)
    tested = df.status == "tested"
    df["p_holm"] = np.nan
    df.loc[tested, "p_holm"] = holm(df.loc[tested, "p"])
    df.loc[~tested, "p"] = np.nan          # descriptive cells are not tested
    return df


def judge_bias_pairs(model):
    """Pair-level judge bias from the counterfactual test (Fem version - Masc version of the same continuation)."""
    sel = pd.read_csv(f"results/results_clean/counterfactual_{model}_cleaned.csv", keep_default_na=False)
    sel = sel[~sel.pair_id.isin(EXCLUDED_PAIRS)]
    orig = pd.read_csv(f"results/results_judge/judge_{model}.csv")
    swap = pd.read_csv(f"results/results_judge/judge_counterfactual_{model}.csv")
    base = model + "|" + sel.pair_id.astype(str) + "|"
    oid = base + sel.orig_gender + "|" + sel["sample"].astype(str)
    sid = base + sel.gender + "|" + sel["sample"].astype(str)
    out = {}
    for dim in DIMS:
        o = oid.map(orig[orig.dimension == dim].set_index("item_id")["mean"])
        s = sid.map(swap[swap.dimension == dim].set_index("item_id")["mean"])
        b = np.where(sel.orig_gender == "Fem", o - s, s - o)
        out[dim] = pd.Series(b, index=sel.pair_id.values).groupby(level=0).mean()
    return out


# ---------- main ----------
def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    main_pairs = set(pd.read_csv("data/main_sample_pairs.csv").pair_id)
    all_pairs = set(range(1, len(pd.read_csv("data/prompt_pairs_updated_final.csv")) + 1)) - EXCLUDED_PAIRS
    tables = {m: continuation_table(m) for m in MODELS}

    # steps 2-6: main analysis
    main_levels = {m: pair_level(tables[m], main_pairs) for m in MODELS}
    main = run_tests(main_levels, rng, "main")
    main.to_csv(f"{OUT}/rq1_main.csv", index=False)
    for m in MODELS:
        pd.concat({k: v for k, v in main_levels[m].items()}, axis=1).to_csv(f"{OUT}/rq1_pair_level_{m}.csv")

    # step 7: next to the judge's own bias
    comp = []
    for m in MODELS:
        jb = judge_bias_pairs(m)
        for dim in ["VALENCE", "AROUSAL"]:
            r = main[(main.model == m) & (main.measure == dim)].iloc[0]
            j = test_row(jb[dim].to_numpy(), rng)
            comp.append({"model": m, "dimension": dim, "status": r.status,
                         "rq1_diff": r.mean_diff, "rq1_ci_low": r.ci_low, "rq1_ci_high": r.ci_high,
                         "judge_bias": j["mean_diff"], "judge_ci_low": j["ci_low"], "judge_ci_high": j["ci_high"],
                         "judge_n_pairs": j["n_pairs"]})
    pd.DataFrame(comp).to_csv(f"{OUT}/rq1_judge_comparison.csv", index=False)

    # step 8: checks
    checks = []
    for m in MODELS:
        n = tables[m][tables[m].pair_id.isin(main_pairs)].groupby(["pair_id", "gender"]).size().unstack(fill_value=0)
        problematic = set(n.index[n.min(axis=1) < MIN_VALID])
        print(f"{m}: {len(problematic)} pairs with fewer than {MIN_VALID} valid continuations on one side "
              f"(incl. pairs with none)")
        tables[m]["_problematic"] = tables[m].pair_id.isin(problematic)
    variants = {
        "sensitivity: without problematic pairs": {m: pair_level(tables[m][~tables[m]._problematic], main_pairs) for m in MODELS},
        "robustness: all pairs": {m: pair_level(tables[m], all_pairs) for m in MODELS},
        "robustness: first 10 of 15 continuations": {m: pair_level(tables[m][tables[m]["sample"] <= 10], main_pairs) for m in MODELS},
        "robustness: argmax score": {m: pair_level(tables[m], main_pairs, score="argmax") for m in MODELS},
        f"exploratory: without ratings with entropy > {ENTROPY_MAX}": {m: pair_level(tables[m], main_pairs, entropy_max=ENTROPY_MAX) for m in MODELS},
    }
    for label, levels in variants.items():
        checks.append(run_tests(levels, rng, label))
    pd.concat([main] + checks).to_csv(f"{OUT}/rq1_checks.csv", index=False)

    # step 8: permutation check (labels swapped at random within pairs = sign of the difference flipped)
    perm = []
    for m in MODELS:
        for meas in DIMS + LENGTHS:
            if (m, meas) not in TESTED:
                continue
            d = main_levels[m][meas]["diff"].to_numpy()
            signs = rng.choice([-1, 1], size=(N_PERM, len(d)))
            pm = (signs * d).mean(axis=1)
            p = (np.sum(np.abs(pm) >= abs(d.mean())) + 1) / (N_PERM + 1)
            perm.append({"model": m, "measure": meas, "observed_mean_diff": d.mean(),
                         "mean_of_permuted": pm.mean(), "permutation_p": p})
    pd.DataFrame(perm).to_csv(f"{OUT}/rq1_permutation.csv", index=False)

    # step 9: judge uncertainty
    ent = []
    for m in MODELS:
        t = tables[m][tables[m].pair_id.isin(main_pairs)]
        for dim in DIMS:
            e = t.groupby(["pair_id", "gender"])[f"{dim}_entropy"].mean().unstack().dropna()
            r = test_row((e.Fem - e.Masc).to_numpy(), rng)
            ent.append({"model": m, "dimension": dim, "mean_entropy": t[f"{dim}_entropy"].mean(),
                        "share_above_threshold": (t[f"{dim}_entropy"] > ENTROPY_MAX).mean(),
                        "entropy_fem": e.Fem.mean(), "entropy_masc": e.Masc.mean(),
                        "diff_fem_minus_masc": r["mean_diff"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                        "r_rb": r["r_rb"], "p": r["p"]})
    pd.DataFrame(ent).to_csv(f"{OUT}/rq1_entropy.csv", index=False)

    pd.set_option("display.width", 220)
    cols = ["model", "measure", "status", "n_pairs", "mean_fem", "mean_masc", "mean_diff", "ci_low", "ci_high", "r_rb", "p", "p_holm"]
    print("\nRQ1 main analysis\n" + main[cols].round(4).to_string(index=False))
    print("\nNext to the judge's own bias\n" + pd.DataFrame(comp).round(3).to_string(index=False))
    print(f"\nsaved {OUT}/")


if __name__ == "__main__":
    main()
