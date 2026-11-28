"""FastAPI entry point. Start with: python -m uvicorn app.main:app --reload"""

import logging
from time import perf_counter

from fastapi import FastAPI, HTTPException

from .schemas import TranslationRequest, TranslationResponse
from .service import InputTooLongError, MODEL_ID, get_translator

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Tarjama AI",
    version="0.1.0",
    description="English-to-Arabic neural machine translation powered by MarianMT.",
)


@app.get("/")
def home():
    return {"name": "Tarjama AI", "docs": "/docs", "translate": "POST /translate"}


@app.get("/health")
def health():
    # Health checks do not trigger a potentially expensive model download.
    return {"status": "ok", "model_loaded": get_translator.cache_info().currsize > 0}


@app.post("/translate", response_model=TranslationResponse)
def translate(payload: TranslationRequest):
    started = perf_counter()
    try:
        translator = get_translator()
        result = translator.translate(payload.text)
    except InputTooLongError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (OSError, RuntimeError) as exc:
        logger.exception("Translation model unavailable")
        raise HTTPException(
            status_code=503, detail="Translation service is temporarily unavailable."
        ) from exc

    return TranslationResponse(
        source_text=payload.text,
        translated_text=result.translated_text,
        source_tokens=result.source_tokens,
        model=MODEL_ID,
        device=result.device,
        latency_ms=round((perf_counter() - started) * 1000, 2),
    )
