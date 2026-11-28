"""Fast offline tests; never download the model during unit testing."""

import pytest
from fastapi.testclient import TestClient

from app import main
from app.service import InputTooLongError, TranslationResult


class FakeTranslator:
    def translate(self, text):
        if text == "too many model tokens":
            raise InputTooLongError("Input exceeds 256 model tokens")
        return TranslationResult("لدينا قواعد.", 6, "cpu")


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    monkeypatch.setattr(main, "get_translator", lambda: FakeTranslator())


@pytest.fixture
def client():
    return TestClient(main.app)


def test_home(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["docs"] == "/docs"


def test_translation_success(client):
    response = client.post("/translate", json={"text": "  We have rules.  "})
    assert response.status_code == 200
    data = response.json()
    assert data["source_text"] == "We have rules."
    assert data["translated_text"] == "لدينا قواعد."
    assert data["source_tokens"] == 6
    assert data["device"] == "cpu"
    assert data["latency_ms"] >= 0
    assert data["model"] == "Helsinki-NLP/opus-mt-en-ar"


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_request_rejected(client, text):
    assert client.post("/translate", json={"text": text}).status_code == 422


def test_input_character_limit(client):
    response = client.post("/translate", json={"text": "a" * 2001})
    assert response.status_code == 422


def test_model_token_limit(client):
    response = client.post("/translate", json={"text": "too many model tokens"})
    assert response.status_code == 422
    assert "256" in response.json()["detail"]


def test_bad_payload(client):
    response = client.post("/translate", json={"wrong": "hello"})
    assert response.status_code == 422
