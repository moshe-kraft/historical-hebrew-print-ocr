"""Score every complete run and write the leaderboard.

    python leaderboard.py [--data data]

Reads <data>/runs/*/ and writes <data>/results.json (all scores, per model and per page) and <data>/results.csv.
Only runs with all pages are listed. Names and settings come from models.json; a run that is not there is listed
under its folder name.
"""
import argparse, csv, json, pathlib, sys
from multiprocessing import Pool

from column_order import fix_order
from score import load_pages, read, score_page, summarize

HERE = pathlib.Path(__file__).resolve().parent


def job(a):
    data, run, m = a
    ref, hyp = read(f"{data}/gt/{m['id']}.txt"), read(f"{data}/runs/{run}/{m['id']}.txt")
    text, swapped = fix_order(ref, hyp) if m["columns"] == "2" else (hyp, False)
    raw = score_page(ref, hyp)
    return run, m, raw, score_page(ref, text) if swapped else raw, swapped


def table(rows, i):
    """Rates for all pages and for each group; i = 2 as returned, 3 columns in order."""
    pick = lambda **kw: summarize([r[i] for r in rows if all(r[1][k] == v for k, v in kw.items())])
    d = {k: round(v, 6) for k, v in pick().items()}
    for name, kw in (("square", {"script": "square"}), ("rashi", {"script": "rashi"}),
                     ("one_column", {"columns": "1"}), ("two_columns", {"columns": "2"})):
        d[name] = round(pick(**kw)["CER_letters"], 6)
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    data, pages = pathlib.Path(a.data), load_pages(a.data)
    names = json.loads((HERE / "models.json").read_text(encoding="utf-8"))
    runs = sorted(d.name for d in (data / "runs").iterdir() if d.is_dir() and all((d / f"{m['id']}.txt").exists() for m in pages))
    with Pool() as pool:
        res = pool.map(job, [(str(data), r, m) for r in runs for m in pages], chunksize=1)
    out = []
    for run in runs:
        rows = [r for r in res if r[0] == run]
        cer = lambda s: round(s["ed_letters"] / max(s["ref_letters"], 1), 6)
        out.append({"run": run, "name": names.get(run, {}).get("name", run),
                    "as_returned": table(rows, 2), "columns_in_order": table(rows, 3),
                    "pages": {r[1]["id"]: {"as_returned": cer(r[2]), "columns_in_order": cer(r[3]), "swapped": r[4],
                                           "len_ratio": round(r[2]["hyp_letters"] / max(r[2]["ref_letters"], 1), 3)} for r in rows}})
    out.sort(key=lambda r: r["as_returned"]["CER_letters"])
    (data / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    with open(data / "results.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        cols = list(out[0]["as_returned"])
        w.writerow(["rank", "run", "name"] + cols + ["CER_letters_columns_in_order", "pages_reordered"])
        for i, r in enumerate(out, 1):
            w.writerow([i, r["run"], r["name"]] + [r["as_returned"][c] for c in cols] +
                       [r["columns_in_order"]["CER_letters"], sum(p["swapped"] for p in r["pages"].values())])
    print(f"{'':>3} {'model':<24}{'CER letters':>12}{'in order':>10}{'WER':>9}{'BoW F1':>9}")
    for i, r in enumerate(out, 1):
        s = r["as_returned"]
        print(f"{i:>3} {r['name']:<24}{s['CER_letters']:>12.2%}{r['columns_in_order']['CER_letters']:>10.2%}{s['WER']:>9.1%}{s['BoW_F1']:>9.1%}")


if __name__ == "__main__":
    main()
