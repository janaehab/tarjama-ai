"""Smoke-test a public Tarjama AI deployment (standard library only).

Usage: python cloud_smoke_test.py https://your-service-url.run.app
Does not print tokens/secrets or store submitted text.
"""

import json
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def fetch(url, data=None, timeout=30):
    headers = {"User-Agent": "TarjamaAI-deployment-smoke-test/1.0"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = Request(url, data=data, headers=headers)
    with urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read()


def main():
    if len(sys.argv) != 2 or not sys.argv[1].startswith("https://"):
        sys.exit("Usage: python cloud_smoke_test.py https://your-service-url.run.app")
    base = sys.argv[1].rstrip("/")
    try:
        status, body = fetch(base + "/health")
        health = json.loads(body)
        assert status == 200 and health.get("status") == "ok", health
        print("Health check:", health)

        for path in ("/app", "/app/assets/app.js", "/app/assets/styles.css"):
            status, body = fetch(base + path)
            assert status == 200 and body, (path, status)
            print(path + ": OK")

        request = json.dumps({"text": "We have rules."}).encode("utf-8")
        t0 = time.perf_counter()
        status, body = fetch(base + "/translate", data=request, timeout=300)
        elapsed = time.perf_counter() - t0
        result = json.loads(body)
        translated = result.get("translated_text", "")
        assert status == 200 and translated, result
        assert any("\u0600" <= ch <= "\u06ff" for ch in translated), translated
        assert result.get("model") == "Helsinki-NLP/opus-mt-en-ar", result
        print("Arabic translation:", translated)
        print("API reported inference + load latency (ms):", result.get("latency_ms"))
        print("End-to-end request seconds:", round(elapsed, 2))
        print("PASS: health, frontend, assets, and real MarianMT inference")
    except (HTTPError, URLError, AssertionError, ValueError, TimeoutError) as exc:
        sys.exit(f"FAIL: {exc}\nInspect your Cloud Run service logs and its URL.")


if __name__ == "__main__":
    main()
