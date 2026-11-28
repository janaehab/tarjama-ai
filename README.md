# Tarjama AI

**English → Arabic neural machine translation — from model experiments to a deployed web application.**

[![Tarjama AI CI](https://github.com/janaehab/tarjama-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/janaehab/tarjama-ai/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/ML-PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Docker](https://img.shields.io/badge/Container-Docker-2496ED?logo=docker&logoColor=white)
![Google Cloud Run](https://img.shields.io/badge/Deployment-Google_Cloud_Run-4285F4?logo=googlecloud&logoColor=white)

### [Try the live translator](https://tarjama-ai-825995053883.europe-west1.run.app/app) · [API documentation](https://tarjama-ai-825995053883.europe-west1.run.app/docs) · [CI checks](https://github.com/janaehab/tarjama-ai/actions/workflows/ci.yml)

Tarjama AI is an end-to-end machine translation project for **English-to-Arabic** text. It began with training and evaluating neural encoder–decoder architectures and evolved into a working application built with **FastAPI, MarianMT, a responsive web interface, Docker, GitHub Actions, and Google Cloud Run**.

Rather than deploying the most recently trained model, the application serves the **original pretrained `Helsinki-NLP/opus-mt-en-ar` checkpoint**, which performed best in the project's validation comparison.

> **Status:** Public demo deployed to **Google Cloud Run** and verified with a successful English-to-Arabic translation. Docker integration tests and GitHub Actions CI have passed. Hosting availability can change with cloud-service configuration and billing.

## Highlights

- **Research:** Custom attention-based GRU and encoder–decoder Transformer experiments, plus pretrained and fine-tuned MarianMT comparisons.
- **Evaluation:** SacreBLEU BLEU and chrF, held-out validation, a separately reserved project test split, and error analysis.
- **Application:** English input, right-to-left Arabic output, copy/clear controls, and request latency feedback.
- **API:** Input validation, explicit limits, lazy model initialization, and structured JSON responses.
- **Engineering:** CPU-only Docker image, local persistent Hugging Face model cache, 11 offline automated tests, GitHub Actions CI, and a public Google Cloud Run deployment.

## Live demo

**Try Tarjama AI online:** **[Open the English-to-Arabic translator](https://tarjama-ai-825995053883.europe-west1.run.app/app)**

| Public endpoint | Link |
|---|---|
| Web translation interface | [Launch Tarjama AI](https://tarjama-ai-825995053883.europe-west1.run.app/app) |
| Interactive API documentation | [Swagger UI](https://tarjama-ai-825995053883.europe-west1.run.app/docs) |
| Health endpoint | [`GET /health`](https://tarjama-ai-825995053883.europe-west1.run.app/health) |

The browser interface accepts English text and displays right-to-left Arabic output, with copy/clear controls and request-latency feedback. The same model is accessible through the FastAPI `/translate` endpoint.

**Demo considerations:** Cloud Run can scale to zero, so the first translation after inactivity may take substantially longer while a new instance starts and MarianMT initializes or downloads. The application is a public, unauthenticated demonstration; **do not submit confidential or sensitive text**. Availability depends on the Google Cloud service and its billing configuration.

### Interface preview

![Tarjama AI English-to-Arabic translation website, showing the empty input and output panels](docs/images/tarjama-ai-demo.png)

*Tarjama AI's web interface before a translation is submitted. [Try the live demo](https://tarjama-ai-825995053883.europe-west1.run.app/app) to see Arabic output.*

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

## Start without Docker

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

## Cloud deployment (Google Cloud Run)

The public demo runs the same FastAPI/MarianMT application from the repository's Dockerfile, deployed to **Google Cloud Run** in `europe-west1`.

| Cloud Run setting | Deployed configuration |
|---|---|
| Runtime | CPU-only Docker container |
| Memory / CPU | 2 GiB / 1 vCPU |
| Container port | 8000 |
| Concurrency | 1 request per instance |
| Scaling | Minimum 0, maximum 1 instance |
| Request timeout | 300 seconds |
| Access | Public (unauthenticated) |

The service was deployed from source with `gcloud run deploy`, using a restricted `.gcloudignore` upload list that includes only `Dockerfile`, `requirements-api.txt`, and production files in `app/`. See [`README_CLOUD_RUN.md`](README_CLOUD_RUN.md) for the deployment procedure and resource/cost cautions.

**Cloud vs. local cache:** Docker Compose has a persistent model-cache volume; the current Cloud Run setup does **not** guarantee model caching across new instances. New instances may need to download the pretrained model again. The cloud app has been functionally tested, but no systematic cloud latency, availability, or load benchmark is claimed.

> **Billing and security:** The service is publicly callable. A one-instance limit is **not** a hard spending cap or a rate limiter. Monitor usage, set billing alerts, and add abuse protections before broad promotion.

## REST API

| Endpoint | Purpose |
|---|---|
| `GET /health` | Lightweight liveness response with `status` and `model_loaded` |
| `POST /translate` | Translate English text into Arabic |
| `GET /docs` | Interactive OpenAPI / Swagger documentation |
| `GET /app` | Browser-based translation interface |

**Example request** (PowerShell, against the public demo):

```powershell
Invoke-RestMethod -Uri https://tarjama-ai-825995053883.europe-west1.run.app/translate -Method Post -ContentType 'application/json' -Body '{"text":"We have rules."}'
```

**Example request** (PowerShell, local Docker instance):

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
├── .gcloudignore             # Cloud Run source-upload allowlist
├── cloud_smoke_test.py       # Live deployment smoke test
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

Real MarianMT inference was tested separately using `docker_smoke_test.py` on a local Docker container, and the public Cloud Run website was also verified with a successful translation. A green CI build confirms the test/build checks passed; it does **not** directly benchmark translation quality or guarantee the ongoing health of the cloud service.

## Limitations and next steps

- **Language quality:** Short inputs, ambiguous gender, idioms, and phrasal verbs can produce incorrect or unnatural translations. Output should be reviewed for consequential uses.
- **Data provenance:** External pretraining data overlap with OPUS-100 has not been excluded; stronger generalization claims would require an independent, provenance-checked evaluation set.
- **Runtime:** Cold starts are expensive, particularly when model files must be downloaded. CPU latency varies by hardware, input length, and load.
- **Public-demo readiness:** The Cloud Run service is available online but is **not** a production-grade, abuse-resistant translation service. It needs rate limiting or authentication, monitoring, appropriate privacy/security review, and robust readiness handling before wider use.
- **Cloud costs and availability:** Scale-to-zero and fresh-instance model downloads cause cold-start delays; usage of Cloud Run, Cloud Build, Artifact Registry, and network resources may incur charges, even when the service has a one-instance limit. Availability depends on billing and service configuration.
- **Future work:** Independent-domain evaluation, more detailed error analysis, systematic cloud-latency benchmarking, cold-start optimizations, and request-abuse protection.

---

**Research model:** [Helsinki-NLP/opus-mt-en-ar](https://huggingface.co/Helsinki-NLP/opus-mt-en-ar) · **Dataset:** [OPUS-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100)

Project source and documentation are provided for educational and portfolio purposes. A separate repository-wide open-source license has not yet been specified.
