"""The "columns in order" score: what a model would score if it had read the two columns in the right order.

Most models return plain text without coordinates, so the order is corrected against the reference text, by one rule
for every model. On a two-column page the output is cut at one word boundary and its two parts are swapped, if that
lowers the letter error of the page by at least MIN_GAIN. The letters themselves are never changed.
This measures reading quality apart from layout. It is not a result a model can reach by itself.
"""
import re

from rapidfuzz.distance import Levenshtein

from score import letters, normalize

MIN_GAIN = 0.05   # share of the reference letters
STEP = 60         # letters between the first, coarse cut points
MAX_RATIO = 3     # output longer than this times the reference is a loop, not a page in the wrong order


def fix_order(ref, hyp):
    """(text, swapped) with the best single swap, or the text as it was."""
    g, h = letters(normalize(ref)), letters(normalize(hyp))
    base = Levenshtein.distance(g, h)
    # a swap keeps the length, so the distance can never fall below the difference in length
    if len(h) < 200 or len(h) > MAX_RATIO * len(g) or base - abs(len(g) - len(h)) < MIN_GAIN * max(1, len(g)):
        return hyp, False
    cuts, n = [], 0                       # (position in hyp, letters before it) for every word
    for m in re.finditer(r"\S+\s*", hyp):
        if n and m.start():
            cuts.append((m.start(), n))
        n += len(letters(normalize(m.group())))
    distance = lambda k, limit: Levenshtein.distance(g, h[k:] + h[:k], score_cutoff=limit)
    coarse, last = [], -STEP
    for pos, k in cuts:
        if k - last >= STEP:
            coarse.append((pos, k))
            last = k
    limit, best = base, None
    for pos, k in coarse:
        d = distance(k, limit)
        if d < limit:
            limit, best = d, (pos, k)
    if best is None:
        return hyp, False
    for pos, k in [c for c in cuts if abs(c[1] - best[1]) <= STEP]:
        d = distance(k, limit)
        if d < limit:
            limit, best = d, (pos, k)
    if base - limit < MIN_GAIN * max(1, len(g)):
        return hyp, False
    return hyp[best[0]:] + "\n" + hyp[:best[0]], True
