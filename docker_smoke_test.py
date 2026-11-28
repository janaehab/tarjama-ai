"""Tarjama AI Docker smoke test (Python standard library; no pip installs).

Run after `docker compose up -d`: python docker_smoke_test.py
First POST can load/download model. Later requests should be faster.
"""
import json
import time
from urllib.request import Request, urlopen

BASE_URL = "http://127.0.0.1:8000"


def get(path: str, timeout: int = 10):
    with urlopen(BASE_URL + path, timeout=timeout) as response:
        assert response.status == 200, (path, response.status)
        return response.read().decode("utf-8")


def main():
    health = json.loads(get("/health"))
    assert health["status"] == "ok", health
    print("Health check:", health)

    page = get("/app")
    assert "Words travel." in page, "Frontend HTML was not served"
    assert get("/app/assets/app.js"), "Frontend JS was not served"
    print("Frontend: OK")

    payload = json.dumps({"text": "We have rules."}).encode("utf-8")
    request = Request(
        BASE_URL + "/translate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urlopen(request, timeout=300) as response:
        assert response.status == 200, response.status
        result = json.loads(response.read().decode("utf-8"))

    assert result["source_text"] == "We have rules."
    assert result["model"] == "Helsinki-NLP/opus-mt-en-ar"
    assert result["translated_text"].strip(), "Empty translation"
    assert any("\u0600" <= c <= "\u06ff" for c in result["translated_text"]), result

    print("Arabic translation:", result["translated_text"])
    print("API reported inference + load latency (ms):", result["latency_ms"])
    print("End-to-end request seconds:", round(time.perf_counter() - started, 2))
    print("PASS: web, health, and real model translation")


if __name__ == "__main__":
    main()
