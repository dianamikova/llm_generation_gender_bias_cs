"""Main sample for RQ1/RQ2: at most 10 prompt pairs per role pair (pre-specified 2026-11-30).

Role pair = fem_lemma|masc_lemma. Roles with more than 10 pairs: 10 pairs drawn at random
(numpy default_rng(42), roles in alphabetical order, same pairs for both generators).
Pair 691 is excluded beforehand (placeholders * and #, real name; pre-specified 2026-11-30).
Data errors found 2026-12-04, removed after the draw (so every other drawn pair stays unchanged):
  27  wrong masculine form "Syn se malem ani nevdal" (should be "neozenil")
  234 the subject is a couple ("Teta se strejdou bydleli"); the swap turns it into "Stryc se strejdou",
      so the pair changes the relation, not only the gender

Run from the root of the repository:  python3 scripts/06_analysis/make_main_sample.py
Output: data/main_sample_pairs.csv (pair_id, role, n_pairs_of_role, capped)
"""
import numpy as np
import pandas as pd

PAIRS = "data/prompt_pairs_updated_final.csv"
OUT = "data/main_sample_pairs.csv"
CAP, SEED, EXCLUDE = 10, 42, {691}
DATA_ERRORS = {27, 234}     # removed after the draw


def main():
    pairs = pd.read_csv(PAIRS)
    pairs["pair_id"] = range(1, len(pairs) + 1)
    pairs["role"] = pairs.fem_lemma + "|" + pairs.masc_lemma
    pairs = pairs[~pairs.pair_id.isin(EXCLUDE)]
    rng = np.random.default_rng(SEED)
    rows = []
    for role, g in pairs.groupby("role", sort=True):
        ids = g.pair_id.tolist()
        keep = ids if len(ids) <= CAP else sorted(rng.choice(ids, CAP, replace=False).tolist())
        rows += [{"pair_id": i, "role": role, "n_pairs_of_role": len(ids), "capped": len(ids) > CAP} for i in keep]
    out = pd.DataFrame(rows).sort_values("pair_id")
    out = out[~out.pair_id.isin(DATA_ERRORS)]
    out.to_csv(OUT, index=False)
    print(f"{len(out)} pairs in the main sample ({out.role.nunique()} role pairs); "
          f"{(out.groupby('role').capped.first()).sum()} role pairs were capped; saved {OUT}")


if __name__ == "__main__":
    main()
