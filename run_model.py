"""Run one vision model over the benchmark pages and save its transcriptions.

    python run_model.py RUN_NAME [--data data] [--ids 01 05 ...] [--jobs 2] [--dry-run]

RUN_NAME is a key in models.json, which holds the settings that were used for the published results.
Output: <data>/runs/RUN_NAME/<id>.txt (the model's reply, unchanged) and usage.jsonl (tokens, finish reason).
Pages that already have a .txt file are skipped, so an interrupted run can be continued.

Providers and the environment variables that hold their keys:
    openai-compatible   any /chat/completions server: base_url and key_env come from models.json
    openai              OPENAI_API_KEY      Responses API
    gemini              GEMINI_API_KEY      generateContent
    anthropic           ANTHROPIC_API_KEY   Messages API

Every request holds one page: the original JPEG and the text of prompt.txt.
Requests cost money on most providers. --dry-run prints the request without sending it.
"""
import argparse, base64, csv, json, os, pathlib, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
RETRY = {408, 409, 425, 429, 500, 502, 503, 504, 529}
LOCK = threading.Lock()


def post(url, body, headers, tries=6):
    delay = 15
    for i in range(tries):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                         headers={"Content-Type": "application/json", "User-Agent": "hebrew-ocr-benchmark/1.0", **headers})
            with urllib.request.urlopen(req, timeout=1800) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")[:1000]
            if e.code not in RETRY or i == tries - 1:
                raise RuntimeError(f"HTTP {e.code}: {msg}")
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            if i == tries - 1:
                raise RuntimeError(repr(e))
        time.sleep(delay)
        delay = min(delay * 2, 300)


# Each provider: build(cfg, image_b64, prompt) -> (url, headers, body) and parse(response) -> (text, usage)

def build_compatible(c, img, prompt):
    body = {"model": c["model"], "max_tokens": c["max_tokens"],
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}},
                {"type": "text", "text": prompt}]}]}
    for k in ("temperature", "top_p"):
        if k in c:
            body[k] = c[k]
    if "reasoning" in c:
        body["reasoning"] = {"effort": c["reasoning"]}
    key = os.environ.get(c.get("key_env", ""), "")
    return c["base_url"].rstrip("/") + "/chat/completions", {"Authorization": f"Bearer {key}"} if key else {}, body


def parse_compatible(r):
    ch, u = r["choices"][0], r.get("usage") or {}
    return ch["message"].get("content") or "", {
        "finish": ch.get("finish_reason"), "input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens"),
        "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens")}


def build_openai(c, img, prompt):
    return "https://api.openai.com/v1/responses", {"Authorization": "Bearer " + os.environ.get("OPENAI_API_KEY", "")}, {
        "model": c["model"], "reasoning": {"effort": c["reasoning"]}, "max_output_tokens": c["max_tokens"],
        "input": [{"role": "user", "content": [
            {"type": "input_image", "image_url": f"data:image/jpeg;base64,{img}", "detail": "original"},
            {"type": "input_text", "text": prompt}]}]}


def parse_openai(r):
    u = r.get("usage") or {}
    text = "".join(c.get("text", "") for o in r.get("output") or [] if o.get("type") == "message"
                   for c in o.get("content") or [] if c.get("type") == "output_text")
    fin = "stop" if r.get("status") == "completed" else (r.get("incomplete_details") or {}).get("reason") or r.get("status")
    return text, {"finish": fin, "input_tokens": u.get("input_tokens"), "output_tokens": u.get("output_tokens"),
                  "reasoning_tokens": (u.get("output_tokens_details") or {}).get("reasoning_tokens")}


def build_gemini(c, img, prompt):
    image = {"inline_data": {"mime_type": "image/jpeg", "data": img}}
    if "media_resolution" in c:
        image["media_resolution"] = {"level": c["media_resolution"]}
    gen = {"temperature": c["temperature"], "maxOutputTokens": c["max_tokens"],
           "thinkingConfig": {"thinkingLevel": c["reasoning"].upper(), "includeThoughts": True}}
    if "top_p" in c:
        gen["topP"] = c["top_p"]
    return (f"https://generativelanguage.googleapis.com/v1beta/models/{c['model']}:generateContent",
            {"x-goog-api-key": os.environ.get("GEMINI_API_KEY", "")},
            {"contents": [{"role": "user", "parts": [image, {"text": prompt}]}], "generationConfig": gen})


def parse_gemini(r):
    cand, u = (r.get("candidates") or [{}])[0], r.get("usageMetadata") or {}
    text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []) if not p.get("thought"))
    fin = cand.get("finishReason") or (r.get("promptFeedback") or {}).get("blockReason")
    return text, {"finish": fin, "input_tokens": u.get("promptTokenCount"), "output_tokens": u.get("candidatesTokenCount"),
                  "reasoning_tokens": u.get("thoughtsTokenCount")}


def build_anthropic(c, img, prompt):
    return ("https://api.anthropic.com/v1/messages",
            {"x-api-key": os.environ.get("ANTHROPIC_API_KEY", ""), "anthropic-version": "2023-06-01"},
            {"model": c["model"], "max_tokens": c["max_tokens"], "thinking": {"type": "adaptive"},
             "output_config": {"effort": c["reasoning"]},
             "messages": [{"role": "user", "content": [
                 {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": img}},
                 {"type": "text", "text": prompt}]}]})


def parse_anthropic(r):
    u = r.get("usage") or {}
    return "".join(b.get("text", "") for b in r.get("content") or [] if b.get("type") == "text"), {
        "finish": r.get("stop_reason"), "input_tokens": u.get("input_tokens"), "output_tokens": u.get("output_tokens"),
        "reasoning_tokens": (u.get("output_tokens_details") or {}).get("thinking_tokens")}


PROVIDERS = {"openai-compatible": (build_compatible, parse_compatible), "openai": (build_openai, parse_openai),
             "gemini": (build_gemini, parse_gemini), "anthropic": (build_anthropic, parse_anthropic)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--ids", nargs="*", help="page numbers or full ids (default: all pages)")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    cfg = json.loads((HERE / "models.json").read_text(encoding="utf-8"))[a.run]
    if cfg["provider"] not in PROVIDERS:
        raise SystemExit(f"{a.run} was run with {cfg['provider']}, see the README")
    build, parse = PROVIDERS[cfg["provider"]]
    data = pathlib.Path(a.data)
    prompt = (HERE / "prompt.txt").read_text(encoding="utf-8").strip()
    pages = [m["id"] for m in csv.DictReader(open(data / "meta.csv", encoding="utf-8-sig"))]
    if a.ids:
        pages = [p for p in pages if any(p == i or p.startswith(i + "_") for i in a.ids)]
    out = data / "runs" / a.run

    def one(pid):
        img = base64.b64encode((data / "images" / f"{pid}.jpg").read_bytes()).decode()
        url, headers, body = build(cfg, img, prompt)
        if a.dry_run:
            print(pid, url, json.dumps(body, ensure_ascii=False).replace(img, f"<{len(img)} base64 chars>"))
            return True
        t0 = time.time()
        try:
            text, usage = parse(post(url, body, headers))
        except Exception as e:
            print(f"{pid}: failed: {e}", flush=True)
            return False
        with LOCK:
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{pid}.txt").write_text(text, encoding="utf-8", newline="\n")
            with open(out / "usage.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": pid, **usage, "seconds": round(time.time() - t0, 1)}) + "\n")
        print(f"{pid}: {len(text)} characters, {usage}", flush=True)
        return True

    todo = [p for p in pages if a.dry_run or not (out / f"{p}.txt").exists()]
    with ThreadPoolExecutor(a.jobs) as ex:
        ok = sum(ex.map(one, todo))
    print(f"{ok}/{len(todo)} pages done, {len(pages) - len(todo)} were already there")


if __name__ == "__main__":
    main()
