# Tarjama AI — FastAPI backend (Stage 4)

An English → Modern Standard Arabic translation API using the **original**
pretrained `Helsinki-NLP/opus-mt-en-ar` model, selected after the Tarjama AI
validation experiments. This is the serving backend, not the training code.

## Setup (Windows PowerShell)

Extract `tarjama-api-starter.zip` **into the root of your existing `tarjama-ai`
folder**. You should see `app/main.py` alongside your existing model scripts.
Do not replace your Colab training assets.

Activate your existing virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the API and offline test dependencies:

```powershell
python -m pip install -r requirements-api-dev.txt
```

Run the tests, which use a fake translator (no model download):

```powershell
python -m pytest tests/test_api.py -q
```

Start the API:

```powershell
python -m uvicorn app.main:app --reload
```

In a browser:
- http://127.0.0.1:8000/health (cheap health check)
- http://127.0.0.1:8000/docs (interactive Swagger API docs)

To translate, use **POST /translate** in `/docs`, click **Try it out** and enter:

```json
{"text": "We have rules."}
```

The **first translation** downloads approximately 300 MB of weights from Hugging
Face (unless already cached), which can take time. Requests after that reuse
the loaded model. CPU inference can be noticeably slower than Colab's T4 GPU.

### HTTP API

- `GET /health`: reports `status` and whether the model is loaded.
- `POST /translate`: requires JSON `{"text":"English input"}`.
- Returns the Arabic text, model identifier, CPU/CUDA device, token count and
  approximate request latency.
- Empty inputs and requests over 2,000 characters are rejected (HTTP 422).
  Inputs over 256 **model** tokens are also rejected instead of truncated.
- Generation uses `>>ara<<` and **greedy decoding** (`num_beams=1`, `max_new_tokens=96`)
  to match the selected pretrained-model benchmark configuration.

### Scope and safety

This is a local development API, **not yet a public production service**. Before
publishing, add abuse/rate limiting, deployment configuration, model warm-up,
monitoring, concurrency controls, security review, and appropriate health/readiness
checks. Avoid submitting sensitive user texts to third-party services without
consent. Do not publish raw OPUS data or large experiment checkpoints by default.

### Benchmark provenance

Original pretrained MarianMT, selected after a 1,932-example validation
comparison: **23.70 BLEU**, **50.78 chrF**. Official project test split:
**2,000 sentence pairs**, **26.55 BLEU**, **53.12 chrF** under project decoding
and SacreBLEU setup. These are recorded experimental results, not guaranteed
API performance on arbitrary inputs. Test split was unused for this project's
selection, but pretraining-corpus overlap has not been ruled out.

The package includes `.gitignore.api.example`, **not** a `.gitignore` file,
so extracting it does not overwrite your repository's existing ignore rules.
Merge the relevant entries manually when you set up Git.
