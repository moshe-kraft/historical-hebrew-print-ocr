"""Write the Kaggle notebooks for dots.mocr, Chandra OCR 2 and Surya OCR 2.5.

    KAGGLE_USERNAME=you KAGGLE_DATASET=you/your-copy-of-the-dataset python make_kernels.py

The Kaggle dataset has to hold meta.csv and images/. Push a notebook with: kaggle kernels push -p k_dots
"""
import json, os, pathlib

HERE = pathlib.Path(__file__).resolve().parent
USER, DATASET = os.environ["KAGGLE_USERNAME"], os.environ["KAGGLE_DATASET"]
IMAGES = ["--limit-mm-per-prompt", '{"image":1,"video":0}']

CONFIGS = {
    "dots": {   # official prompt_ocr and sampling (dots_mocr/model/inference.py)
        "run": "dots.mocr", "model": "dots-studio/dots.mocr", "system": None,
        "prompt": "<|img|><|imgpad|><|endofimg|>Extract the text content from this image.",
        "sampling": {"temperature": 0.1, "top_p": 0.9}, "max_tokens": 32768, "max_model_len": 40960, "fp32_tp": 2,
        "serve_args": ["--trust-remote-code", "--chat-template-content-format", "string"]},
    "chandra": {   # official ocr_layout prompt, client pipeline and serve settings, except fp16 and a higher max_tokens
        "run": "chandra-ocr-2", "model": "datalab-to/chandra-ocr-2", "system": None, "chandra": True, "max_retries": 6,
        "prompt": (HERE / "chandra_prompt.txt").read_text(encoding="utf-8").strip(), "plain": False,
        "sampling": {"temperature": 0.0, "top_p": 0.1}, "max_tokens": 32768, "max_model_len": 40960, "gpu_util": 0.90, "max_num_seqs": 8,
        "serve_args": IMAGES + ["--mm-processor-kwargs", '{"min_pixels": 3136, "max_pixels": 6291456}'],
        "attempts": [("float16", 2, []), ("float16", 2, ["--enforce-eager"]), ("float32", 2, ["--enforce-eager"])]},
}

template = (HERE / "vllm_ocr_kernel.py").read_text(encoding="utf-8")
code = {n: template.replace("CONFIG = {}  # filled by make_kernels.py", "CONFIG = " + repr(c)) for n, c in CONFIGS.items()}
code["surya"] = (HERE / "surya_run.py").read_text(encoding="utf-8")
for name, text in code.items():
    d = HERE / f"k_{name}"
    d.mkdir(exist_ok=True)
    (d / "run.py").write_text(text, encoding="utf-8", newline="\n")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/hebrew-ocr-{name}", "title": f"hebrew-ocr-{name}", "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": "true", "enable_gpu": "true", "enable_internet": "true", "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [DATASET], "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
    print("wrote", d)
