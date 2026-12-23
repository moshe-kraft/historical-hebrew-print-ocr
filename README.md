# Historical Hebrew Print OCR Benchmark

Evaluation code for a benchmark of vision-language and OCR models on scanned rabbinic books printed 1794–1935, in Rashi and square script.

[Leaderboard](https://huggingface.co/spaces/moshe-kraft/historical-hebrew-print-ocr) | [Dataset](https://huggingface.co/datasets/moshe-kraft/historical-hebrew-print-ocr)

## Results

| # | Model | Type | CER | CER, column-aligned | CER, Rashi script | CER, square script | Cost / 1K pages |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | Claude Opus 5.6 (low) | Commercial | **0.14%** | 0.14% | 0.13% | 0.16% | $68.63 |
| 2 | Claude Sonnet 5.6 (low) | Commercial | **0.21%** | 0.21% | 0.19% | 0.27% | $34.34 |
| 3 | Claude Fable 5.2 (low) | Commercial | **0.78%** | 0.78% | 0.96% | 0.40% | $137.23 |
| 4 | Claude Opus 5.5 (low) | Commercial | **2.83%** | 2.83% | 3.52% | 1.33% | $68.65 |
| 5 | Gemini 4 Hydrogen (low) | Commercial | **3.59%** | 3.59% | 5.06% | 0.42% | $35.48 |
| 6 | Gemini Helium (low) | Commercial | **4.16%** | 2.36% | 3.24% | 6.13% | $34.75 |
| 7 | [DictaRashi](https://github.com/Dicta-Israel-Center-for-Text-Analysis/dicta_ocr) † | Open | **4.36%** | 4.36% | 1.70% | 10.11% | – |
| 8 | Gemini 4 Neon (low) | Commercial | **8.82%** | 0.69% | 10.07% | 6.12% | $78.73 |
| 9 | GPT-6.3 Astra (low) | Commercial | **10.54%** | 10.54% | 14.34% | 2.33% | $87.28 |
| 10 | [Soncino_Mini](https://huggingface.co/moshe-kraft/Soncino_Mini) | Open | **11.44%** | 7.54% | 13.40% | 7.20% | – |
| 11 | [Surya OCR 2.5](https://huggingface.co/datalab-to/surya-ocr-2.5) | Open | **15.81%** | 11.93% | 19.30% | 8.29% | – |
| 12 | Gemini 4 Argon (low) | Commercial | **18.92%** | 0.89% | 22.20% | 11.84% | $46.54 |
| 13 | GPT-6.1 Sol (low) | Commercial | **21.03%** | 21.03% | 28.16% | 5.64% | $22.45 |
| 14 | Gemini 4 Carbon (low) | Commercial | **22.04%** | 2.50% | 29.43% | 6.08% | $46.90 |
| 15 | [Inkling 2 Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) (low) | Open | **32.90%** | 32.90% | 43.80% | 9.36% | $5.14 |
| 16 | [Chandra OCR 2](https://huggingface.co/datalab-to/chandra-ocr-2) | Open | **33.29%** | 9.90% | 43.03% | 12.26% | – |
| 17 | Gemini 3.8 Flash (low) | Commercial | **46.20%** | 39.60% | 64.09% | 7.58% | $7.00 |
| 18 | GPT-5.6 Terra (low) | Commercial | **51.89%** | 51.89% | 64.99% | 23.61% | $32.82 |
| 19 | [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B-it) (high) | Open | **53.08%** | 42.30% | 71.83% | 12.60% | $4.60 |
| 20 | Claude Sonnet 5.5 (low) | Commercial | **57.72%** | 57.72% | 73.19% | 24.31% | $18.79 |
| 21 | Claude Haiku 5.5 (low) | Commercial | **58.31%** | 58.31% | 75.79% | 20.57% | $1.14 |
| 22 | GPT-6 Luna (low) | Commercial | **68.82%** | 68.82% | 91.34% | 20.21% | $1.71 |
| 23 | [Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it) (high) | Open | **71.86%** | 69.84% | 90.02% | 32.65% | $12.73 |
| 24 | [dots.mocr](https://huggingface.co/dots-studio/dots.mocr) | Open | **93.83%** | 84.34% | 63.21% | 159.95% | – |
| 25 | Gemini 3.1 Flash-Lite (low) | Commercial | **115.91%** | 113.74% | 167.81% | 3.86% | $6.49 |
| 26 | [Ministral 3 3B](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512) | Open | **122.64%** | 122.09% | 108.50% | 153.17% | $0.66 |
| 27 | [Ministral 3 14B](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512) | Open | **136.99%** | 136.46% | 106.31% | 203.23% | $1.11 |
| 28 | [Ministral 3 8B](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512) | Open | **161.21%** | 160.42% | 201.49% | 74.22% | $1.14 |
| 29 | [Qwen3-VL 8B Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | Open | **452.14%** | 450.38% | 488.21% | 374.26% | $14.65 |

- **CER**: character error rate on Hebrew letters, micro-averaged over all pages. Whitespace, punctuation, digits and diacritics are ignored. Values above 100% indicate insertions, typically repetition loops.
- **CER, column-aligned**: CER after correcting swapped column order on two-column pages. The correction uses the reference, so this is a diagnostic of recognition quality, not an end-to-end result.
- **CER, Rashi script** and **CER, square script**: CER on the 16 Rashi-script pages and on the 15 square-script pages.
- **Cost**: USD per 1,000 pages, from measured token usage at standard list prices (2026-12-22). A dash marks self-hosted models.
- Reasoning effort is given in parentheses.

† Likely train-test overlap. Dicta trained it on 118 manually corrected rabbinic books and has not published the list. The ground truth of 20 of the 31 pages, including all 16 Rashi-script pages, is based on Dicta's own library of corrected books, so some of these books were very likely in its training data and its CER may be optimistic.

## Setup

```
pip install -r requirements.txt
hf download moshe-kraft/historical-hebrew-print-ocr --repo-type dataset --local-dir data
```

## Score

```
python score.py data/runs/claude-opus-5.6      # one run, by script and columns
python leaderboard.py                          # all runs -> data/results.json and data/results.csv
python -m pytest tests
```

## Run a model

1. Add an entry to `models.json`. Copy an existing one of the same provider.
2. Set the key in the environment, for example `OPENAI_API_KEY`. `run_model.py` lists the variable for each provider.
3. Look at the request without sending it, try one page, then run the rest:

```
python run_model.py my-model --dry-run --ids 01
python run_model.py my-model --ids 01
python run_model.py my-model
python score.py data/runs/my-model
```

Providers charge for these requests. Any OpenAI-compatible server works with `"provider": "openai-compatible"` and a `base_url`, including a local vLLM server.

A Tesseract model runs locally:

```
python run_tesseract.py dictarashi --lang DictaRashi --tessdata models
```

Output from any other tool can be scored too: put one UTF-8 text file per page in `data/runs/my-model/<id>.txt`.

## Add a model to the leaderboard

Open a pull request with the entry in `models.json` and a link to the 31 output files, exactly as the model returned them. Runs with missing pages are not listed.

## Files

| File | Purpose |
|---|---|
| `prompt.txt` | The shared zero-shot prompt |
| `models.json` | Settings of every published run |
| `run_model.py` | Runs a model through its API |
| `score.py` | Normalization and metrics |
| `run_tesseract.py` | Runs a Tesseract model locally |
| `column_order.py` | The column-aligned CER |
| `leaderboard.py` | Scores all runs |
| `kaggle/` | Notebooks for Surya, Chandra and dots.mocr on Kaggle GPUs |

`run_model.py` is a single, cleaned-up version of the scripts behind the published runs and sends the same requests. The Claude and most Gemini runs went through the providers' batch APIs, and GPT-6.3 Astra, Gemini 4 Argon, Gemini 3.8 Flash and Gemini 3.1 Flash-Lite through Kaggle Benchmarks.

## Terms

The code is under the MIT licence. The data has its own terms: the scans are for non-commercial use, and the text is CC BY-SA 4.0. See the [dataset](https://huggingface.co/datasets/moshe-kraft/historical-hebrew-print-ocr).
