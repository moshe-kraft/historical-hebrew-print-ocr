"""Score OCR output against the reference texts of the benchmark.

    python score.py data/runs/MODEL [data/runs/OTHER ...] [--data data]

A run is a folder with one UTF-8 file per page, <id>.txt. A missing file counts as an empty transcription.

All metrics are micro-averages: total edits over all pages / total reference length.
    CER_letters  character error rate on Hebrew letters only. The main score: it ignores spacing, punctuation and digits.
    CER_full     character error rate on the whole text, whitespace collapsed; punctuation and quote marks count.
    WER          word error rate, punctuation removed from the words.
    BoW_F1       word overlap that ignores order. High CER with high BoW_F1 means the words are right and the
                 reading order is wrong, for example the left column before the right one.
    len_ratio    letters in the output / letters in the reference.

Before scoring, both texts are normalized: Unicode NFC, vowel points and cantillation removed, Hebrew presentation
forms unfolded, typographic quotes, geresh and gershayim mapped to ' and ", code fences removed.
"""
import argparse, collections, csv, pathlib, re, sys, unicodedata

from rapidfuzz.distance import Levenshtein

MARKS = re.compile("[\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7]")
QUOTES = str.maketrans({**dict.fromkeys("\u05f4\u201c\u201d\u201e\u2033\u00ab\u00bb", '"'),
                        **dict.fromkeys("\u05f3\u2018\u2019\u2032`", "'"), "\u05be": "-"})
FENCE = re.compile(r"^\s*```[^\n]*\n|\n\s*```\s*$")
SPACE_BEFORE = re.compile(r"\s+([.,:;?!)\]])")
SPACE_AFTER = re.compile(r"([(\[])\s+")
NON_LETTER = re.compile("[^\u05d0-\u05ea]")


def normalize(t):
    t = unicodedata.normalize("NFC", FENCE.sub("", t.strip()))
    t = "".join(unicodedata.normalize("NFKC", c) if "\ufb1d" <= c <= "\ufb4f" else c for c in t)
    return MARKS.sub("", t).translate(QUOTES)


def full(t):
    return SPACE_AFTER.sub(r"\1", SPACE_BEFORE.sub(r"\1", " ".join(t.split())))


def letters(t):
    return NON_LETTER.sub("", t)


def words(t):
    return [w for w in map(letters, t.split()) if w]


def score_page(ref, hyp):
    """Edit counts and lengths for one page; summarize() turns a list of them into rates."""
    ref, hyp = normalize(ref), normalize(hyp)
    rf, hf, rl, hl, rw, hw = full(ref), full(hyp), letters(ref), letters(hyp), words(ref), words(hyp)
    return {"ref_chars": len(rf), "ed_full": Levenshtein.distance(rf, hf),
            "ref_letters": len(rl), "hyp_letters": len(hl), "ed_letters": Levenshtein.distance(rl, hl),
            "ref_words": len(rw), "hyp_words": len(hw), "ed_words": Levenshtein.distance(rw, hw),
            "common_words": sum((collections.Counter(rw) & collections.Counter(hw)).values())}


def summarize(pages):
    s = collections.Counter()
    for p in pages:
        s.update(p)
    pr, rc = s["common_words"] / max(s["hyp_words"], 1), s["common_words"] / max(s["ref_words"], 1)
    return {"CER_letters": s["ed_letters"] / max(s["ref_letters"], 1), "CER_full": s["ed_full"] / max(s["ref_chars"], 1),
            "WER": s["ed_words"] / max(s["ref_words"], 1), "BoW_F1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0,
            "len_ratio": s["hyp_letters"] / max(s["ref_letters"], 1)}


def read(p):
    p = pathlib.Path(p)
    return p.read_text(encoding="utf-8") if p.exists() else ""


def load_pages(data):
    return list(csv.DictReader(open(pathlib.Path(data) / "meta.csv", encoding="utf-8-sig")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    pages = load_pages(a.data)
    show = lambda d: "  ".join(f"{k} {v:7.2%}" for k, v in d.items() if k != "len_ratio") + f"  len {d['len_ratio']:.2f}"
    for run in map(pathlib.Path, a.runs):
        rows = [(m, score_page(read(pathlib.Path(a.data) / "gt" / f"{m['id']}.txt"), read(run / f"{m['id']}.txt"))) for m in pages]
        print(f"\n{run.name}\n  {'all pages':<16}{show(summarize([r for _, r in rows]))}")
        for key in ("script", "columns"):
            for v in sorted({m[key] for m, _ in rows}):
                print(f"  {key + ' ' + v:<16}{show(summarize([r for m, r in rows if m[key] == v]))}")
        missing = [m["id"] for m in pages if not (run / f"{m['id']}.txt").exists()]
        if missing:
            print(f"  missing pages, scored as empty: {', '.join(missing)}")


if __name__ == "__main__":
    main()
