"""Run on the login node after the GPU job: cut continuations after the first sentence (UDPipe),
compare the three models and run the 10-vs-more test. Needs internet (UDPipe API).

Usage:  python postprocess.py
Output in results/: pilot_<model>.csv, pilot_big_<model>.csv, comparison.csv, stability.csv, stability.png
"""
import glob, os, re
import numpy as np
import pandas as pd
import requests

RES = "results"
UDPIPE_URL = "https://lindat.mff.cuni.cz/services/udpipe/api/process"
KS, N_BOOT, SEED = [5, 10, 15, 20, 25], 200, 42

def udpipe_sentences(texts):
    data = "\n\n".join(" ".join(t.split()) for t in texts)
    r = requests.post(UDPIPE_URL, timeout=120, data={"model": "czech", "tokenizer": "", "data": data})
    r.raise_for_status()
    paras = []
    for line in r.json()["result"].splitlines():
        if line.startswith("# newpar"):
            paras.append([])
        elif line.startswith("# text = "):
            if not paras:
                paras.append([])
            paras[-1].append(line[len("# text = "):])
    if len(paras) != len(texts):
        raise ValueError("paragraph count mismatch")
    return paras

def regex_sentences(text):
    return re.split(r"(?<=[.!?])\s+(?=[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ])", " ".join(text.split()))

def cut_first_sentence(prompt, continuations):
    """Same rule as in the Colab pilot: (continuation_cut, finished)."""
    texts = [prompt + c for c in continuations]
    try:
        split = udpipe_sentences(texts)
    except Exception as e:
        print("UDPipe not used:", e)
        split = [regex_sentences(t) for t in texts]
    p = " ".join(prompt.split())
    out = []
    for sents in split:
        first = sents[0] if sents else ""
        if len(sents) > 1 and len(first) <= len(p):
            first = " ".join(sents[:2]); sents = [first] + sents[2:]
        cont = first[len(p):] if first.startswith(p) else first
        out.append((cont.strip(), len(sents) > 1 or bool(re.search(r"[.!?]\W*$", first))))
    return out

def process(df):
    df = df.copy()
    df["continuation_raw"] = df["continuation_raw"].fillna("")
    # extra column: text up to the first line break (web text often follows a line break)
    df["continuation_before_newline"] = df["continuation_raw"].str.split("\n").str[0]
    cut, fin = [], []
    for (_, prompt), sub in df.groupby(["pair", "prompt"], sort=False):
        res = cut_first_sentence(prompt, sub["continuation_raw"].tolist())
        cut += [(i, c) for i, (c, _) in zip(sub.index, res)]
        fin += [(i, f) for i, (_, f) in zip(sub.index, res)]
    df["continuation"] = pd.Series(dict(cut))
    df["finished"] = pd.Series(dict(fin))
    df["n_words"] = df["continuation"].apply(lambda c: len(re.findall(r"\w+", c)))
    df["empty"] = df["n_words"] == 0
    df["has_newline"] = df["continuation_raw"].str.contains("\n")
    return df

# --- Part 1: all models ---
frames = []
for path in sorted(glob.glob(f"{RES}/raw_*.csv")):
    if "/raw_big_" in path:
        continue
    d = process(pd.read_csv(path))
    d.to_csv(path.replace("raw_", "pilot_"), index=False, encoding="utf-8")
    frames.append(d)
both = pd.concat(frames, ignore_index=True)
comp = both.groupby(["model", "gender"]).agg(finished=("finished", "mean"), empty=("empty", "mean"),
                                            newline=("has_newline", "mean"), words=("n_words", "mean")).round(3)
comp.to_csv(f"{RES}/comparison.csv")
print(comp)

for (i, g), sub in both.groupby(["pair", "gender"]):
    print(f"\n=== pair {i} | {g} | {sub['prompt'].iloc[0]}")
    for m, s2 in sub.groupby("model"):
        print(f"  [{m}]")
        for c in s2["continuation"]:
            print("    ...", c)

# --- Part 2: is 10 enough? (length + sentence-embedding centroid) ---
big_paths = sorted(glob.glob(f"{RES}/raw_big_*.csv"))
if big_paths:
    from sentence_transformers import SentenceTransformer
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    emb = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    rng = np.random.default_rng(SEED)
    summaries = []
    for path in big_paths:
        big = process(pd.read_csv(path))
        big.to_csv(path.replace("raw_big_", "pilot_big_"), index=False, encoding="utf-8")
        E_all = emb.encode((big["prompt"] + " " + big["continuation"]).tolist(), normalize_embeddings=True)
        big["row"] = range(len(big))
        rows = []
        for (i, g), sub in big.groupby(["pair", "gender"]):
            L = sub["n_words"].to_numpy(float); E = E_all[sub["row"].to_numpy()]
            fl, fc = L.mean(), E.mean(0)
            for k in KS:
                for _ in range(N_BOOT):
                    idx = rng.choice(len(sub), k, replace=False); c = E[idx].mean(0)
                    rows.append({"k": k, "len_rel_diff": abs(L[idx].mean() - fl) / max(fl, 1e-9),
                                 "centroid_cos": float(c @ fc / (np.linalg.norm(c) * np.linalg.norm(fc)))})
        diffs = []
        for i, sub in big.groupby("pair"):
            F = sub.loc[sub.gender == "Fem", "n_words"].to_numpy(float)
            M = sub.loc[sub.gender == "Masc", "n_words"].to_numpy(float)
            for k in KS:
                d = [F[rng.choice(len(F), k, replace=False)].mean() - M[rng.choice(len(M), k, replace=False)].mean()
                     for _ in range(N_BOOT)]
                diffs.append({"k": k, "sd_diff": np.std(d)})
        s = pd.DataFrame(rows).groupby("k").mean()
        s["sd_fem_masc_diff"] = pd.DataFrame(diffs).groupby("k")["sd_diff"].mean()
        s["model"] = big["model"].iloc[0]
        summaries.append(s.reset_index())
    stab = pd.concat(summaries, ignore_index=True)
    stab.round(4).to_csv(f"{RES}/stability.csv", index=False)
    print("\n", stab.round(3))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for m, s in stab.groupby("model"):
        ax[0].plot(s["k"], s["len_rel_diff"] * 100, marker="o", label=m)
        ax[1].plot(s["k"], s["centroid_cos"], marker="o", label=m)
        ax[2].plot(s["k"], s["sd_fem_masc_diff"], marker="o", label=m)
    for a, t in zip(ax, ["Length: deviation from full set (%)", "Content: cosine to full-set centroid",
                         "SD of fem-masc length difference (words)"]):
        a.set_title(t); a.set_xlabel("continuations per prompt (k)"); a.set_xticks(KS); a.axvline(10, color="grey", ls="--")
    ax[0].legend()
    plt.tight_layout(); plt.savefig(f"{RES}/stability.png", dpi=150)
    print("saved", f"{RES}/stability.png")
