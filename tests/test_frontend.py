"""Offline frontend checks; test imports never download MarianMT weights."""
from fastapi.testclient import TestClient
from app import main, ui
from app.service import TranslationResult


def test_frontend_page_and_assets():
    client = TestClient(ui.app)
    response = client.get("/app")
    assert response.status_code == 200
    assert "Words travel." in response.text
    assert 'dir="rtl"' in response.text
    assert client.get("/app/assets/app.js").status_code == 200
    assert client.get("/app/assets/styles.css").status_code == 200


def test_original_api_still_works(monkeypatch):
    class FakeTranslator:
        def translate(self, text):
            return TranslationResult("لدينا قواعد.", 7, "cpu")

    monkeypatch.setattr(main, "get_translator", lambda: FakeTranslator())
    client = TestClient(ui.app)
    assert client.get("/").json()["name"] == "Tarjama AI"
    assert client.get("/docs").status_code == 200
    response = client.post("/translate", json={"text": "We have rules."})
    assert response.status_code == 200
    assert response.json()["translated_text"] == "لدينا قواعد."
