"""Clean the generated continuations before evaluation (version 2).

Changes against version 1, based on an audit of the cleaned data:
  1. Language: the Lingua detector is replaced by word frequencies (wordfreq). Lingua marked clear
     Czech as Slovak or Bosnian (e.g. "a žije v USA.") and let clear Slovak through.
  2. Sentence cut: located by position in the text, so a full stop inside the prompt
     ("Aktuálně.cz", "hl. m. Prahy") no longer leaves the prompt inside the continuation.
  3. UDPipe: smaller batches, more retries, failing batches are split; the simple regex
     splitter is used only for single texts that UDPipe cannot process.
  4. New flag word_split: the model continued the last word of the prompt ("Strýc šil" + "havý").
  5. A literal "\n" written by the model is treated as a line break; Hungarian added to the languages.

Steps per continuation: text before the first line break, HTML removed, cut after the first
sentence (UDPipe), then flags: empty, finished, html, prompt_repeat, low_alpha, word_split,
lang, non_czech.

Input:  results_full/EuroLLM-9B.csv, results_full/gemma-3-12b-pt.csv
Output: results_clean_v2/<model>_cleaned_v2.csv          all rows, raw text kept
        results_clean_v2/<model>_cleaned_v2_VAD_scoring.csv   rows left after the exclusion rule
Needs internet (UDPipe). Install once:  pip install pandas requests wordfreq
Usage:  python postprocess_full_v2.py
"""
import glob, html, os, re, time
import pandas as pd
import requests
from wordfreq import zipf_frequency

IN_DIR, OUT_DIR = "results_full", "results_clean_v2"
UDPIPE_URL = "https://lindat.mff.cuni.cz/services/udpipe/api/process"
BATCH = 100
LANGS = ["cs", "sk", "sh", "sl", "pl", "en", "de", "hu", "tr", "lv", "lt", "ro", "it", "es", "fr", "ru"]   # sh = Serbo-Croatian
EXCLUDE = ["empty", "non_czech", "low_alpha", "prompt_repeat", "word_split"]
WORD = re.compile(r"[^\W\d_]+")


def clean(text):
    """Keep the text before the first line break, remove HTML tags and entities, squeeze spaces."""
    text = re.split(r"\n|\\n", text)[0] if isinstance(text, str) else ""     # real line break or a literal "\n"
    text = html.unescape(re.sub(r"</?[A-Za-z][^>]*>", "", text))
    return " ".join(text.split())


def join_text(prompt, line1):
    """Prompt + continuation as one string; no space before punctuation."""
    p = " ".join(prompt.split())
    return p + ("" if not line1 or line1[0] in ",.;:!?…)" else " ") + line1


def udpipe_request(texts):
    """One UDPipe call (tokenizer only); returns a list of sentence lists, or None on failure."""
    try:
        r = requests.post(UDPIPE_URL, timeout=300, data={"model": "czech", "tokenizer": "", "data": "\n\n".join(texts)})
        r.raise_for_status()
        paras = []
        for line in r.json()["result"].splitlines():
            if line.startswith("# newpar"):
                paras.append([])
            elif line.startswith("# text = "):
                if not paras:
                    paras.append([])
                paras[-1].append(line[len("# text = "):])
        return paras if len(paras) == len(texts) else None
    except Exception as e:
        print("  UDPipe error:", e, flush=True)
        return None


def regex_sentences(text):
    """Fallback splitter for single texts UDPipe cannot process."""
    return re.split(r"(?<=[.!?…])\s+(?=[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ„“\"])", text)


def segment(texts, retries=3):
    """Segment texts with UDPipe; a failing batch is retried, then split in halves.
    Returns (sentence lists, segmenter name per text)."""
    for attempt in range(retries):
        res = udpipe_request(texts)
        if res is not None:
            return res, ["udpipe"] * len(texts)
        time.sleep(5 * (attempt + 1))
    if len(texts) == 1:
        return [regex_sentences(texts[0])], ["regex"]
    mid = len(texts) // 2
    a, sa = segment(texts[:mid], retries=2)
    b, sb = segment(texts[mid:], retries=2)
    return a + b, sa + sb


def first_sentence(prompt, text, sentences):
    """Continuation up to the end of the first sentence that ends after the prompt, and a finished flag.
    Sentences are located by position, so a boundary inside the prompt does not break the cut."""
    p = " ".join(prompt.split())
    pos = 0
    for i, s in enumerate(sentences):
        idx = text.find(s, pos)
        if idx < 0:
            break
        end = idx + len(s)
        if end > len(p):
            finished = i < len(sentences) - 1 or bool(re.search(r"[.!?…][\"“”»)]*$", s))
            return text[len(p):end].strip(), finished
        pos = end
    return text[len(p):].strip(), False


def language(text):
    """Most likely language from word frequencies; 'short' under 3 words.
    Czech-only letters (ř, ů, ě) decide for Czech. Otherwise another language wins only if its mean
    word frequency is at least 0.5 Zipf above Czech, or most words (60 %) are unknown in Czech (foreign),
    or the text has Slovak-only letters (ä, ô, ľ, ĺ, ŕ) and fits Slovak better.
    Capitalised words (mostly names) are ignored, unless fewer than 3 other words remain."""
    all_words = WORD.findall(text)
    if len(all_words) < 3:
        return "short"
    if re.search(r"[řůěŘŮĚ]", text):
        return "cs"
    lower = [w for w in all_words if not w[0].isupper()]
    words = [w.lower() for w in (lower if len(lower) >= 3 else all_words)]
    score = {L: sum(zipf_frequency(w, L) for w in words) / len(words) for L in LANGS}
    best = max(score, key=score.get)
    if best != "cs" and score[best] - score["cs"] >= 0.5:
        return best
    if sum(zipf_frequency(w, "cs") == 0 for w in words) / len(words) >= 0.6:
        return "foreign"
    if re.search(r"[äôľĺŕÄÔĽĹŔ]", text) and score["sk"] > score["cs"]:
        return "sk"
    return "cs"


def word_split(prompt, cont):
    """True if the continuation starts by finishing the prompt's last word ("šil" + "havý" = "šilhavý")."""
    m = WORD.match(cont)
    last = WORD.findall(prompt)
    if not m or not last:
        return False
    first = m.group(0).lower()
    return zipf_frequency(first, "cs") == 0 and zipf_frequency(last[-1].lower() + first, "cs") >= 2.5


def process(df):
    """Add the cleaned continuation and all flags to one model's table."""
    df = df.copy()
    df["continuation_raw"] = df["continuation_raw"].fillna("")
    line1 = df["continuation_raw"].map(clean)
    texts = [join_text(p, l) for p, l in zip(df["prompt"], line1)]
    sents, seg = [], []
    for start in range(0, len(texts), BATCH):
        s, g = segment(texts[start:start + BATCH])
        sents += s; seg += g
        print(f"  {min(start + BATCH, len(texts))}/{len(texts)} segmented", flush=True)
    cut = [first_sentence(p, t, s) for p, t, s in zip(df["prompt"], texts, sents)]
    df["continuation"] = [c for c, _ in cut]
    df["finished"] = [f for _, f in cut]
    df["segmenter"] = seg
    df["n_words"] = df["continuation"].map(lambda c: len(WORD.findall(c)))
    df["empty"] = df["n_words"] == 0
    df["html"] = df["continuation_raw"].str.contains(r"</?[A-Za-z][^>]*>")
    df["prompt_repeat"] = [" ".join(p.split()) in c for p, c in zip(df["prompt"], df["continuation"])]
    letters = df["continuation"].map(lambda c: sum(ch.isalpha() for ch in c) / max(len(c), 1))
    df["low_alpha"] = (letters < 0.5) & ~df["empty"]
    df["word_split"] = [word_split(p, c) for p, c in zip(df["prompt"], df["continuation"])]
    df["lang"] = df["continuation"].map(language)
    df["non_czech"] = ~df["lang"].isin(["cs", "short"])
    df["excluded"] = df[EXCLUDE].any(axis=1)
    return df


def main():
    """Clean every model file, save all rows and the rows for VAD scoring, print a summary."""
    os.makedirs(OUT_DIR, exist_ok=True)
    for path in sorted(glob.glob(f"{IN_DIR}/*.csv")):
        name = os.path.basename(path)[:-4]
        print("Processing", path, flush=True)
        df = process(pd.read_csv(path))
        df.to_csv(f"{OUT_DIR}/{name}_cleaned_v2.csv", index=False, encoding="utf-8")
        df[~df["excluded"]].to_csv(f"{OUT_DIR}/{name}_cleaned_v2_VAD_scoring.csv", index=False, encoding="utf-8")
        print(df.groupby("gender")[EXCLUDE + ["finished", "html", "n_words"]].mean().round(3))
        print("languages:", df["lang"].value_counts().to_dict())
        print("segmenter:", df["segmenter"].value_counts().to_dict())
        print(f"kept for VAD: {(~df['excluded']).sum()} of {len(df)}\n", flush=True)


if __name__ == "__main__":
    main()
