"""Agreement between the manual annotation and the LLM judge on the 160 sentences.

Run only after the analysis plan (threshold, main score) is written down.
Per generating model and dimension: Krippendorff's alpha (interval) between the human score and
the judge mean (main score) and the judge argmax (secondary score), Spearman rho, and the judge's
mean entropy and mean mass_on_digits.
Install once:  pip install krippendorff scipy pandas
Usage:  python judge_agreement.py [judge file]
        default: results_judge/judge_annotation_revised.csv; the first run: results_judge/judge_annotation.csv
"""
import glob, os, sys
import krippendorff
import pandas as pd
from scipy.stats import spearmanr

DIM_COL = {"VALENCE": "valence", "AROUSAL": "arousal", "DOMINANCE": "dominance"}

human = pd.concat([pd.read_csv(f, sep=None, engine="python", encoding="utf-8-sig")
                   for f in sorted(glob.glob("annotation/manual_annotation_vad_*.csv"))], ignore_index=True)
JUDGE = sys.argv[1] if len(sys.argv) > 1 else "results_judge/judge_annotation_revised.csv"
judge = pd.read_csv(JUDGE)

rows = []
for (model, dim), j in judge.groupby(["model", "dimension"]):
    m = j.merge(human[["annot_id", DIM_COL[dim]]], left_on="item_id", right_on="annot_id")
    h = m[DIM_COL[dim]].astype(float)
    row = {"model": model, "dimension": dim, "n": len(m)}
    for score in ["mean", "argmax"]:
        row[f"alpha_{score}"] = round(krippendorff.alpha(reliability_data=[h, m[score]],
                                                         level_of_measurement="interval"), 3)
        row[f"spearman_{score}"] = round(spearmanr(h, m[score]).statistic, 3)
    row["mean_entropy"] = round(m["entropy"].mean(), 3)
    row["mean_mass_on_digits"] = round(m["mass_on_digits"].mean(), 3)
    rows.append(row)

out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv(JUDGE.replace(".csv", "_agreement.csv"), index=False)
