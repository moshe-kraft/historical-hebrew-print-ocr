"""Kaggle notebook: Surya OCR 2.5 (datalab-to/surya-ocr-2.5) on the benchmark pages.

Surya runs its VLM behind an OpenAI-compatible server. Kaggle has no Docker, so we start
vLLM ourselves (fp16: T4 has no bf16) and point surya at it with SURYA_INFERENCE_URL.
Full-page OCR mode; output blocks are sorted by reading order, PageHeader/PageFooter and
skipped blocks dropped, HTML stripped to plain text. Raw results are kept.
"""
import csv, glob, json, os, pathlib, subprocess, sys, time, urllib.request

OUT = pathlib.Path("/kaggle/working/out/surya-ocr-2.5")
(OUT / "raw").mkdir(parents=True, exist_ok=True)
MODEL = "datalab-to/surya-ocr-2.5"
MAX_TOKENS = 32768


def sh(cmd):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(r.stdout[-4000:], r.stderr[-4000:], flush=True)
    return r.returncode


sh("nvidia-smi")
sh("python -c 'import torch; print(torch.__version__, torch.version.cuda)'")
# vLLM and surya-ocr have conflicting pins -> vLLM (server) lives in its own venv.
VENV = "/kaggle/tmp/vllm-env"
if sh(f"pip install -q uv && uv venv {VENV} && uv pip install -q --python {VENV}/bin/python 'vllm==0.25.1'") != 0:
    sys.exit("vllm install failed")
sh(f"{VENV}/bin/python -c 'import torch, vllm; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), vllm.__version__)'")
if sh("pip install -q 'surya-ocr==0.23.0' beautifulsoup4") != 0:
    sys.exit("surya install failed")

log = open("/kaggle/working/vllm.log", "w")
srv = subprocess.Popen(
    [f"{VENV}/bin/vllm", "serve", MODEL, "--dtype", "float16", "--max-model-len", str(MAX_TOKENS + 12288),
     "--gpu-memory-utilization", "0.85", "--max-num-seqs", "8", "--enable-prefix-caching",
     "--mm-processor-kwargs", json.dumps({"min_pixels": 3136, "max_pixels": 6291456}),
     "--served-model-name", MODEL, "--port", "8000"],
    stdout=log, stderr=subprocess.STDOUT)
t0 = time.time()
while True:
    try:
        urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5)
        break
    except Exception:
        if srv.poll() is not None or time.time() - t0 > 1800:
            log.flush()
            print("vLLM failed to start:\n", open("/kaggle/working/vllm.log").read()[-6000:], flush=True)
            sys.exit(1)
        time.sleep(10)
print(f"vLLM ready after {time.time() - t0:.0f}s", flush=True)

os.environ.update(SURYA_INFERENCE_BACKEND="vllm", SURYA_INFERENCE_URL="http://localhost:8000/v1",
                  SURYA_MAX_TOKENS_FULL_PAGE=str(MAX_TOKENS))
from bs4 import BeautifulSoup  # noqa: E402
from PIL import Image  # noqa: E402
from surya.inference import SuryaInferenceManager  # noqa: E402
from surya.recognition import RecognitionPredictor  # noqa: E402

meta_path = glob.glob("/kaggle/input/**/meta.csv", recursive=True)[0]
base = os.path.dirname(meta_path)
meta = list(csv.DictReader(open(meta_path, encoding="utf-8-sig")))
images = [Image.open(os.path.join(base, "images", m["id"] + ".jpg")).convert("RGB") for m in meta]

predictor = RecognitionPredictor(SuryaInferenceManager())
t1 = time.time()
results = predictor(images, full_page=True)
print(f"OCR of {len(images)} pages took {time.time() - t1:.0f}s", flush=True)

DROP = {"PageHeader", "PageFooter"}
for m, page in zip(meta, results):
    d = page.model_dump()
    json.dump(d, open(OUT / "raw" / f"{m['id']}.json", "w", encoding="utf-8"), ensure_ascii=False)
    parts = []
    for b in sorted(page.blocks, key=lambda b: b.reading_order):
        if b.skipped or b.label in DROP or not b.html:
            continue
        parts.append(BeautifulSoup(b.html, "html.parser").get_text("\n").strip())
    text = "\n".join(p for p in parts if p)
    (OUT / f"{m['id']}.txt").write_text(text, encoding="utf-8")
    print(m["id"], "blocks", len(page.blocks), "labels", sorted({b.label for b in page.blocks}), "chars", len(text), flush=True)

json.dump({"run": "surya-ocr-2.5", "model": MODEL, "backend": "vllm 0.25.1 fp16 on Kaggle T4", "mode": "full_page",
           "max_tokens_full_page": MAX_TOKENS, "dropped_labels": sorted(DROP)}, open(OUT / "run.json", "w"), indent=2)
srv.terminate()
print("done", flush=True)
