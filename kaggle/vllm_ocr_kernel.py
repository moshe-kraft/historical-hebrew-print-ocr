"""Kaggle notebook template for OCR models served with vLLM (dots.mocr, Chandra OCR 2). make_kernels.py fills CONFIG.

vLLM 0.25.1 runs in its own venv. The T4 has no bf16, so fp16 is tried first.
All pages are sent concurrently with the model's official prompt and sampling.
Guard: if the first page comes back mostly non-Hebrew (fp16 overflow), the server is restarted in float32.
Outputs: /kaggle/working/out/<run>/<id>.txt (plain text), raw/<id>.json (full response).
"""
import base64, csv, glob, json, os, pathlib, re, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

CONFIG = {}  # filled by make_kernels.py
RUN, MODEL = CONFIG["run"], CONFIG["model"]
OUT = pathlib.Path(f"/kaggle/working/out/{RUN}")
(OUT / "raw").mkdir(parents=True, exist_ok=True)
VENV = "/kaggle/tmp/vllm-env"
PORT = 8000


def sh(cmd):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
    return r.returncode


def start_server(dtype, tp, extra=()):
    log = open(f"/kaggle/working/vllm_{dtype}.log", "a")
    cmd = [f"{VENV}/bin/vllm", "serve", MODEL, "--dtype", dtype, "-tp", str(tp), "--port", str(PORT),
           "--served-model-name", "model", "--max-model-len", str(CONFIG["max_model_len"]),
           "--gpu-memory-utilization", str(CONFIG.get("gpu_util", 0.88)), "--max-num-seqs", str(CONFIG.get("max_num_seqs", 8))] + CONFIG["serve_args"] + list(extra)
    print("serving:", " ".join(cmd), flush=True)
    srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time()
    while True:
        try:
            urllib.request.urlopen(f"http://localhost:{PORT}/v1/models", timeout=5)
            print(f"vLLM ({dtype}, tp={tp}) ready after {time.time() - t0:.0f}s", flush=True)
            return srv
        except Exception:
            if srv.poll() is not None or time.time() - t0 > 2400:
                print("vLLM failed:\n", open(f"/kaggle/working/vllm_{dtype}.log").read()[-6000:], flush=True)
                srv.kill()
                return None
            time.sleep(10)


def request(m, img_dir):
    b64 = base64.b64encode(open(os.path.join(img_dir, m["id"] + ".jpg"), "rb").read()).decode()
    msgs = []
    if CONFIG.get("system") is not None:
        msgs.append({"role": "system", "content": CONFIG["system"]})
    msgs.append({"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                                             {"type": "text", "text": CONFIG["prompt"]}]})
    body = {"model": "model", "messages": msgs, "max_tokens": CONFIG["max_tokens"], **CONFIG["sampling"]}
    t0 = time.time()
    req = urllib.request.Request(f"http://localhost:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=7200))
    except Exception as e:
        return m, {"error": repr(e)}, time.time() - t0
    return m, r, time.time() - t0


def scale_to_fit(img, max_size=(3072, 2048), min_size=(1792, 28), grid_size=28):
    """chandra/model/util.py (datalab-to/chandra master), verbatim logic."""
    from PIL import Image
    width, height = img.size
    original_ar = width / height
    cur, max_px, min_px = width * height, max_size[0] * max_size[1], min_size[0] * min_size[1]
    scale = 1.0
    if cur > max_px:
        scale = (max_px / cur) ** 0.5
    elif cur < min_px:
        scale = (min_px / cur) ** 0.5
    w_b, h_b = max(1, round(width * scale / grid_size)), max(1, round(height * scale / grid_size))
    while w_b * h_b * grid_size * grid_size > max_px:
        if w_b == 1 and h_b == 1:
            break
        if w_b == 1:
            h_b -= 1; continue
        if h_b == 1:
            w_b -= 1; continue
        if abs((w_b - 1) / h_b - original_ar) < abs(w_b / (h_b - 1) - original_ar):
            w_b -= 1
        else:
            h_b -= 1
    nw, nh = w_b * grid_size, h_b * grid_size
    return img if (nw, nh) == (width, height) else img.resize((nw, nh), resample=Image.Resampling.LANCZOS)


def detect_repeat_token(t, base_max_repeats=4, window_size=500, cut_from_end=0, scaling_factor=3.0):
    """chandra/model/util.py, verbatim logic."""
    if cut_from_end > 0:
        t = t[:-cut_from_end]
    for seq_len in range(1, window_size // 2 + 1):
        cand = t[-seq_len:]
        max_rep = int(base_max_repeats * (1 + scaling_factor / seq_len))
        cnt, pos = 0, len(t) - seq_len
        if pos < 0:
            continue
        while pos >= 0 and t[pos:pos + seq_len] == cand:
            cnt += 1; pos -= seq_len
        if cnt > max_rep:
            return True
    return False


def degenerate_loop(t, min_cover=1500):
    """Early stop (saves T4 time only): the tail is one unit repeated over >= min_cover chars.
    A greedy loop of that length never recovers, so the official end-of-output check would flag it anyway."""
    for seq_len in range(1, 301):
        cand, cnt, pos = t[-seq_len:], 0, len(t) - seq_len
        if pos < 0:
            break
        while pos >= 0 and t[pos:pos + seq_len] == cand:
            cnt += 1; pos -= seq_len
        if cnt * seq_len >= min_cover and cnt >= 4:
            return True
    return False


def chandra_image_b64(path):
    import io
    from PIL import Image
    img = scale_to_fit(Image.open(path).convert("RGB"))
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode(), list(img.size)


def stream_once(m, b64, mime, temperature, top_p):
    body = {"model": "model", "max_tokens": CONFIG["max_tokens"], "temperature": temperature, "top_p": top_p,
            "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                                                      {"type": "text", "text": CONFIG["prompt"]}]}]}
    req = urllib.request.Request(f"http://localhost:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    text, finish, usage, looped, n = [], None, {}, False, 0
    resp = urllib.request.urlopen(req, timeout=7200)
    try:
        for line in resp:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                text.append((ch.get("delta") or {}).get("content") or "")
                finish = ch.get("finish_reason") or finish
            n += 1
            if n % 64 == 0 and degenerate_loop("".join(text)):
                looped, finish = True, "loop_aborted"
                break
    finally:
        resp.close()  # closing the stream makes vLLM abort the request
    return "".join(text), finish, usage, looped


def request_chandra(m, img_dir):
    """chandra/model/vllm.py generate_vllm: temperature 0, top_p 0.1; on a repeat or an error retry up to
    MAX_VLLM_RETRIES (6) times with temperature min(0.2*(k+1), 0.8), top_p 0.95."""
    t0 = time.time()
    b64, size = chandra_image_b64(os.path.join(img_dir, m["id"] + ".jpg"))
    attempts, final = [], None
    for k in range(CONFIG.get("max_retries", 6) + 1):
        temp, top_p = (0.0, 0.1) if k == 0 else (min(0.2 * k, 0.8), 0.95)
        try:
            text, finish, usage, looped = stream_once(m, b64, "image/png", temp, top_p)
            err = None
        except Exception as e:
            text, finish, usage, looped, err = "", None, {}, False, repr(e)
        rep = looped or detect_repeat_token(text) or (len(text) > 50 and detect_repeat_token(text, cut_from_end=50))
        attempts.append({"temperature": temp, "top_p": top_p, "finish": finish, "completion_tokens": usage.get("completion_tokens"),
                         "chars": len(text), "repeat": rep, "error": err, "seconds": round(time.time() - t0, 1)})
        final = {"choices": [{"message": {"content": text}, "finish_reason": finish}], "usage": usage}
        print(f"{m['id']} attempt {k}: t={temp} finish={finish} tokens={usage.get('completion_tokens')} repeat={rep} err={err}", flush=True)
        if not rep and err is None:
            break
        if err is not None:
            time.sleep(2 * (k + 1))
    final["attempts"], final["image_size"] = attempts, size
    return m, final, time.time() - t0


HTML_TAG = re.compile(r"<[^>]+>")


def to_plain(text):
    t = text.replace("<br>", "\n").replace("</p>", "\n").replace("</tr>", "\n")
    t = HTML_TAG.sub(" ", t)
    t = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", t)      # markdown headings
    t = re.sub(r"\*\*|__", "", t)                      # bold
    t = re.sub(r"(?m)^\s*[-*]\s+", "", t)              # list bullets
    return t.strip()


def hebrew_ratio(t):
    letters = [c for c in HTML_TAG.sub(" ", t) if c.isalpha()]
    return sum("א" <= c <= "ת" for c in letters) / max(len(letters), 1)


sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
if sh(f"pip install -q uv && uv venv {VENV} && uv pip install -q --python {VENV}/bin/python 'vllm==0.25.1' {CONFIG.get('extra_pip', '')}") != 0:
    sys.exit("vllm install failed")

meta_path = glob.glob("/kaggle/input/**/meta.csv", recursive=True)[0]
img_dir = os.path.join(os.path.dirname(meta_path), "images")
meta = list(csv.DictReader(open(meta_path, encoding="utf-8-sig")))

if CONFIG.get("chandra"):
    request = request_chandra
attempts = CONFIG.get("attempts") or [("float16", CONFIG.get("fp16_tp", 1), []), ("float32", CONFIG.get("fp32_tp", 1), [])]
results, used = None, None
for dtype, tp, extra in attempts:
    srv = start_server(dtype, tp, extra)
    if srv is None:
        continue
    if CONFIG.get("probe", True):
        probe = request(meta[8], img_dir)  # page 09, a clean single-text page
        content = (probe[1].get("choices") or [{}])[0].get("message", {}).get("content") or ""
        print(f"probe {dtype}: {len(content)} chars, hebrew ratio {hebrew_ratio(content):.2f}: {content[:200]!r}", flush=True)
    else:
        content = "א"
    if hebrew_ratio(content) < 0.5 and dtype == "float16":
        srv.terminate(); srv.wait(); time.sleep(10)
        continue
    used = f"{dtype}, tp={tp} {' '.join(extra)}".strip()
    t0 = time.time()
    with ThreadPoolExecutor(8) as ex:
        results = list(ex.map(lambda m: request(m, img_dir), meta))
    print(f"{len(meta)} pages in {time.time() - t0:.0f}s", flush=True)
    srv.terminate()
    break

if results is None:
    sys.exit("no working configuration")

for m, r, secs in results:
    json.dump({"id": m["id"], "seconds": round(secs, 1), "response": r}, open(OUT / "raw" / f"{m['id']}.json", "w", encoding="utf-8"), ensure_ascii=False)
    if "error" in r:
        print(m["id"], "ERROR", r["error"], flush=True)
        continue
    ch = r["choices"][0]
    content = ch["message"].get("content") or ""
    (OUT / f"{m['id']}.txt").write_text(to_plain(content) if CONFIG.get("plain", True) else content, encoding="utf-8")
    print(f"{m['id']:<36} {secs:6.0f}s finish {ch.get('finish_reason')} out {r.get('usage', {}).get('completion_tokens')} chars {len(content)}", flush=True)

json.dump({"run": RUN, "model": MODEL, "backend": f"vllm 0.25.1 on Kaggle T4, dtype {used}", "prompt": CONFIG["prompt"],
           "system": CONFIG.get("system"), "sampling": CONFIG["sampling"], "max_tokens": CONFIG["max_tokens"],
           "serve_args": CONFIG["serve_args"],
           "postprocess": "HTML tags and markdown markers stripped (raw kept)" if CONFIG.get("plain", True) else "none"},
          open(OUT / "run.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("done", flush=True)
