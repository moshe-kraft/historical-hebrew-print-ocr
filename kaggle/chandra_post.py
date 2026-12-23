"""Turn the layout HTML of Chandra OCR 2 into plain text.

    python chandra_post.py RAW_DIR OUT_DIR

RAW_DIR holds <id>.json from vllm_ocr_kernel.py. Follows chandra/output.py: top-level layout blocks are kept in the
model's own order. Page headers, page footers and blank pages are dropped, and so are image and figure blocks, whose
content is a description written by the model and not text from the page.
"""
import html, json, pathlib, re, sys

from bs4 import BeautifulSoup

DROP = {"Blank-Page", "Page-Header", "Page-Footer", "Image", "Figure"}
BLOCK = re.compile(r"</?(p|div|h[1-6]|li|ul|ol|tr|table|thead|tbody|caption|pre|hr)\b[^>]*>", re.I)


def to_text(raw):
    soup = BeautifulSoup(raw or "", "html.parser")
    blocks = soup.find_all("div", recursive=False)
    parts = [] if blocks else [raw or ""]
    for d in blocks:
        if d.get("data-label") in DROP:
            continue
        for img in d.find_all("img"):
            img.decompose()
        parts.append(d.decode_contents())
    t = re.sub(r"<br\s*/?>", "\n", "\n".join(parts), flags=re.I)
    t = html.unescape(re.sub(r"<[^>]+>", "", BLOCK.sub("\n", t)))
    t = re.sub(r" *\n *", "\n", re.sub(r"[ \t]+", " ", t))
    return re.sub(r"\n{2,}", "\n", t).strip()


if __name__ == "__main__":
    src, dst = map(pathlib.Path, sys.argv[1:3])
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8")).get("response") or {}
        if "choices" in r:
            (dst / f"{f.stem}.txt").write_text(to_text(r["choices"][0]["message"].get("content")), encoding="utf-8", newline="\n")
