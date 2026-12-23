"""Run a Tesseract model on the benchmark pages (CPU, no API).

    python run_tesseract.py dictarashi --lang DictaRashi --tessdata models [--exe tesseract] [--data data] [--workers 4]

--tessdata is the folder that holds <lang>.traineddata. Each page image is read with
`tesseract page.jpg out --tessdata-dir DIR -l LANG --psm 3`, and the text is kept as returned: Tesseract does not label
running titles and catchwords, so they stay in the output and count as errors.
"""
import argparse, os, pathlib, subprocess
from concurrent.futures import ThreadPoolExecutor

from score import load_pages


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--lang", required=True)
    ap.add_argument("--tessdata", required=True)
    ap.add_argument("--exe", default="tesseract")
    ap.add_argument("--data", default="data")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    data = pathlib.Path(a.data)
    out = data / "runs" / a.run
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}

    def page(pid):
        r = subprocess.run([a.exe, "-", "-", "--tessdata-dir", a.tessdata, "-l", a.lang, "--psm", "3"],
                           input=(data / "images" / f"{pid}.jpg").read_bytes(), capture_output=True, env=env)
        if r.returncode:
            raise SystemExit(f"{pid}: {r.stderr.decode(errors='replace')[-500:]}")
        text = r.stdout.decode("utf-8").replace("\r\n", "\n").replace("\f", "").strip() + "\n"
        (out / f"{pid}.txt").write_text(text, encoding="utf-8", newline="\n")
        print("done", pid)

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(page, [m["id"] for m in load_pages(data)]))


if __name__ == "__main__":
    main()
