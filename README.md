# Tarjama AI

**English → Arabic neural machine translation — from model experiments to a containerized web application.**

[![Tarjama AI CI](https://github.com/janaehab/tarjama-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/janaehab/tarjama-ai/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/ML-PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Docker](https://img.shields.io/badge/Container-Docker-2496ED?logo=docker&logoColor=white)

Tarjama AI is an end-to-end machine translation project for **English-to-Arabic** text. It began with training and evaluating neural encoder–decoder architectures and evolved into a working application built with **FastAPI, MarianMT, a responsive web interface, Docker, and GitHub Actions**.

Rather than deploying the most recently trained model, the application serves the **original pretrained `Helsinki-NLP/opus-mt-en-ar` checkpoint**, which performed best in the project's validation comparison.

> **Status:** Working locally and in Docker; CI passing. Public hosting is not yet configured.

## Highlights

- **Research:** Custom attention-based GRU and encoder–decoder Transformer experiments, plus pretrained and fine-tuned MarianMT comparisons.
- **Evaluation:** SacreBLEU BLEU and chrF, held-out validation, a separately reserved project test split, and error analysis.
- **Application:** English input, right-to-left Arabic output, copy/clear controls, and request latency feedback.
- **API:** Input validation, explicit limits, lazy model initialization, and structured JSON responses.
- **Engineering:** CPU-only Docker image, persistent Hugging Face model cache, offline automated tests, and GitHub Actions CI.

## Results

### Validation-set comparison

All figures below are **corpus-level BLEU and chrF** measured on the same **1,932 eligible OPUS-100 validation sentence pairs** under the project's evaluation setup.

| Model / experiment | Approx. parameters | Validation BLEU ↑ | Validation chrF ↑ |
|---|---:|---:|---:|
| Custom bidirectional GRU + additive attention | 6.63M | 3.72 | 21.52 |
| Custom Transformer — basic matched training set | 8.05M | 6.62 | 28.62 |
| Custom Transformer — curated matched training set | 8.05M | 6.39 | 28.52 |
| **Pretrained MarianMT (selected)** | **76.82M** | **23.70** | **50.78** |
| Fine-tuned MarianMT | 76.82M | 23.13 | 50.16 |

**What the experiments showed:**

1. The custom Transformer outperformed the custom GRU in this setup. This is **not** a strictly controlled architecture-only comparison: model capacities, optimizers, and training budgets differed.
2. Filtering training pairs by an extreme character-length-ratio heuristic did **not** improve the matched Transformer baseline in the observed run (6.39 vs. 6.62 BLEU).
3. Fine-tuning MarianMT on the available project data did **not** improve its pretrained validation baseline (23.13 vs. 23.70 BLEU). The original pretrained checkpoint was therefore retained for deployment.

The fine-tuned minus pretrained validation BLEU difference had a paired bootstrap interval of approximately **[−1.09, −0.05]** across 500 resamples. This describes this experiment, not all possible fine-tuning approaches or datasets.

### Final project test result

The selected **original pretrained MarianMT** model was evaluated on the **2,000-pair OPUS-100 test split**, which was not used for training or model selection **within this project**.

| Test metric | Score |
|---|---:|
| **BLEU** | **26.55** |
| **chrF** | **53.12** |

**Important qualification:** MarianMT was pretrained externally, and overlap between its original pretraining corpus and these OPUS-100 examples **has not been ruled out**. Therefore, these scores should not be presented as evidence of contamination-free, out-of-domain generalization.

## How it works

```mermaid
flowchart LR
    A[English text] --> B[Web UI or REST API]
    B --> C[FastAPI validation]
    C --> D[MarianMT tokenizer]
    D --> E[Pretrained MarianMT]
    E --> F[Arabic translation]
    F --> G[RTL web output / JSON]
```

The inference backend uses `Helsinki-NLP/opus-mt-en-ar` with a `>>ara<< ` target-language prefix, greedy decoding (`num_beams=1`, no sampling), and `max_new_tokens=96`. The model and tokenizer are loaded **on the first translation request** and reused by the running process.

The deployed model is distinct from the custom GRU, custom Transformer, and fine-tuned MarianMT research checkpoints.

## Run with Docker (recommended)

**Requirements:** Docker Desktop / Docker Engine with Linux containers, sufficient memory and disk space, and internet access for the first build and model download.

From the project root:

```powershell
docker compose up --build -d
```

Open the app at **http://127.0.0.1:8000/app** and API documentation at **http://127.0.0.1:8000/docs**.

Check container status:

```powershell
docker compose ps
```

Run a **real translation** smoke test:

```powershell
python docker_smoke_test.py
```

Inspect logs:

```powershell
docker compose logs -f web
```

Stop the app:

```powershell
docker compose down
```

The Compose configuration binds to `127.0.0.1:8000` (localhost only). A named `hf_cache` volume preserves downloaded Hugging Face files across container restarts. Avoid `docker compose down -v` unless you intentionally want to delete the cached model files.

### Start without Docker

Requires **Python 3.12**. On Windows PowerShell, from the project root:

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

```powershell
python -m pip install -r requirements-api-dev.txt
```

```powershell
python -m uvicorn app.ui:app --reload
```

Then visit **http://127.0.0.1:8000/app**. For the API-only entry point, use `app.main:app` instead of `app.ui:app`.

> **Cold start:** The first translation may take substantially longer while model files download and weights load into memory. Further requests in the same process reuse the initialized model. Single-request timings are not a rigorous latency benchmark.

## REST API

| Endpoint | Purpose |
|---|---|
| `GET /health` | Lightweight liveness response with `status` and `model_loaded` |
| `POST /translate` | Translate English text into Arabic |
| `GET /docs` | Interactive OpenAPI / Swagger documentation |
| `GET /app` | Browser-based translation interface |

**Example request** (PowerShell):

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/translate -Method Post -ContentType 'application/json' -Body '{"text":"We have rules."}'
```

The request body is `{"text":"..."}`. The JSON response provides `source_text`, `translated_text`, `source_tokens`, `model`, `device`, and `latency_ms`.

Inputs must contain **1–2,000 characters** and at most **256 source model tokens**. Overlong inputs return HTTP **422** rather than being silently truncated.

## Data and experimental approach

- **Dataset:** [`Helsinki-NLP/opus-100`](https://huggingface.co/datasets/Helsinki-NLP/opus-100), Arabic–English configuration (`ar-en`).
- **Training preparation:** A sampled training snapshot was cleaned, then paired basic/curated cohorts of **46,259 sentence pairs** were used for matched Transformer experiments and MarianMT fine-tuning.
- **Tokenization for custom models:** Shared **8,000-token SentencePiece Unigram** tokenizer trained on training text only; custom-model sequences were capped at 64 tokens for the experiment's compute budget.
- **Validation:** 1,932 eligible examples from the official 2,000-example validation split were used for model comparisons.
- **Test:** The 2,000-example official test split was reserved for evaluation after selecting the deployment model.
- **Compute:** Training experiments ran on a Google Colab Tesla T4; the deployed application runs on CPU by default (or CUDA if available outside the CPU-only Docker image).

The dataset includes subtitle-like or noisy pairs, and some observed English–Arabic references are poorly aligned. These are limitations of the evaluation data, not just the models.

**Reproducibility note:** The repository contains the serving application, CI, tests, and selected research scripts/notebook. Prepared corpora, tokenizers, trained research checkpoints, and some Colab-stage experiment artifacts are intentionally **not included**. Full model retraining requires reconstructing those assets and settings; the repository alone is not a one-command reproduction of every experiment.

## Project structure

```text
tarjama-ai/
├── app/
│   ├── main.py              # FastAPI routes
│   ├── service.py           # MarianMT inference and model caching
│   ├── schemas.py           # Request/response validation
│   ├── ui.py                # Serves the browser interface
│   └── web/                 # HTML, CSS, and JavaScript
├── tests/                   # API, service, and frontend tests
├── .github/workflows/ci.yml
├── Dockerfile
├── compose.yaml
├── docker_smoke_test.py
├── requirements-api.txt
├── requirements-api-dev.txt
├── Tarjama_GPU_Stage1.ipynb  # Colab experiment notebook
├── gru_model.py             # Custom GRU research model
└── README_*.md              # Stage-specific setup and technical notes
```

## Tests and CI

Run the existing **11 offline tests**:

```powershell
python -m pytest -q tests/test_api.py tests/test_service.py tests/test_frontend.py
```

[**Tarjama AI CI**](https://github.com/janaehab/tarjama-ai/actions/workflows/ci.yml) runs on GitHub pushes and pull requests. It checks Python syntax, executes the offline tests using a mocked translation service, builds the Docker image, and verifies the container's health endpoint and frontend assets **without downloading model weights**.

Real MarianMT inference was tested separately using `docker_smoke_test.py` on a local Docker container. A green CI build confirms the test/build checks passed; it does **not** directly benchmark translation quality or certify a public deployment.

## Limitations and next steps

- **Language quality:** Short inputs, ambiguous gender, idioms, and phrasal verbs can produce incorrect or unnatural translations. Output should be reviewed for consequential uses.
- **Data provenance:** External pretraining data overlap with OPUS-100 has not been excluded; stronger generalization claims would require an independent, provenance-checked evaluation set.
- **Runtime:** Cold starts are expensive, particularly when model files must be downloaded. CPU latency varies by hardware, input length, and load.
- **Production readiness:** The current Compose setup is for **localhost use**. A public service needs deployment-specific memory sizing, rate limiting, resource controls, monitoring, appropriate privacy/security review, and readiness handling.
- **Future work:** Independent-domain evaluation, more detailed error analysis, systematic warm-latency benchmarking, and deployment to suitable hosting.

---

**Research model:** [Helsinki-NLP/opus-mt-en-ar](https://huggingface.co/Helsinki-NLP/opus-mt-en-ar) · **Dataset:** [OPUS-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100)

Project source and documentation are provided for educational and portfolio purposes. A separate repository-wide open-source license has not yet been specified.
