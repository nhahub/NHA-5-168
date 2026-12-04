"""
Tests for src/api.py (FR-15, FR-17, NFR-6; AT-1, AT-2, AT-3, AT-4, AT-6).
The rule tests use a fake predictor; the AT tests use the real baseline and are skipped if it is missing.
Needs httpx (FastAPI's TestClient). Run from the project root:  pytest tests/test_api.py
"""

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import api  # noqa: E402
import preprocess  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG = preprocess.load_config(PROJECT_ROOT / "config.yaml")
SECRET_WORDS = "zebra-invoice-4417"           # a marker that must never reach the log


class FakePredictor:
    version = "fake-v1"
    fingerprint = "000000000000"

    def probabilities(self, text):
        return {
            "type": {"Incident": 0.2, "Request": 0.8},
            "department": {"Billing and Payments": 0.7, "Customer Service": 0.2, "IT Support": 0.1},
        }


def make_client(tmp_path, predictor=None):
    log_path = tmp_path / "requests.log"
    app = api.create_app(predictor=predictor or FakePredictor(), config=CONFIG, log_path=log_path)
    return TestClient(app), log_path


def read_log(log_path):
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    records = []
    for line in lines:
        records.append(json.loads(line))
    return records


# ------------------------------------------------------------------ 1. endpoints
def test_health(tmp_path):
    client, _ = make_client(tmp_path)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_version": "fake-v1"}


def test_predict_returns_the_srs_response(tmp_path):
    client, _ = make_client(tmp_path)
    response = client.post("/predict", json={"subject": "Charged twice", "body": "Two payments."})
    assert response.status_code == 200
    result = response.json()
    assert result["type"] == {"label": "Request", "confidence": 0.8}
    assert [department["name"] for department in result["departments"]] == [
        "Billing and Payments", "Customer Service", "IT Support"]
    assert result["needs_review"] is False
    assert result["model_version"] == "fake-v1"


# ------------------------------------------------------------------ 2. invalid input -> 400 (FR-14, AT-3)
@pytest.mark.parametrize("payload", [
    {"subject": "x", "body": ""},
    {"subject": "x", "body": "   "},
    {"subject": "x"},
    {"subject": "x", "body": 123},
])
def test_invalid_body_gives_400_with_a_message(tmp_path, payload):
    client, _ = make_client(tmp_path)
    response = client.post("/predict", json=payload)
    assert response.status_code == 400
    assert "error" in response.json()


def test_not_json_gives_400(tmp_path):
    client, _ = make_client(tmp_path)
    response = client.post("/predict", content="hello", headers={"Content-Type": "application/json"})
    assert response.status_code == 400


def test_model_failure_gives_500_without_details(tmp_path):
    class BrokenPredictor(FakePredictor):
        def probabilities(self, text):
            raise RuntimeError("secret internal detail")

    client, _ = make_client(tmp_path, BrokenPredictor())
    response = client.post("/predict", json={"body": "some text"})
    assert response.status_code == 500
    assert "secret internal detail" not in response.text


# ------------------------------------------------------------------ 3. log (FR-17, NFR-6, AT-6)
def test_log_has_the_fields_and_never_the_ticket_text(tmp_path):
    client, log_path = make_client(tmp_path)
    client.post("/predict", json={"subject": SECRET_WORDS, "body": "My card " + SECRET_WORDS})
    client.post("/predict", json={"subject": SECRET_WORDS, "body": "   "})

    assert SECRET_WORDS not in log_path.read_text(encoding="utf-8")
    first, second = read_log(log_path)
    assert first["status"] == 200
    assert first["department"] == "Billing and Payments"
    assert first["confidence"] == 0.7
    assert first["needs_review"] is False
    assert "latency_ms" in first and "time" in first
    assert second["status"] == 400 and second["error"] == "invalid_input"


# ------------------------------------------------------------------ 4. real baseline (AT-1, AT-2, AT-4)
MODELS_DIR = PROJECT_ROOT / CONFIG["baseline"]["models_dir"]
needs_models = pytest.mark.skipif(not (MODELS_DIR / "department" / "pipeline.joblib").exists(),
                                  reason="baseline models not trained on this machine")


@pytest.fixture(scope="module")
def real_client(tmp_path_factory):
    log_path = tmp_path_factory.mktemp("logs") / "requests.log"
    return TestClient(api.create_app(config=CONFIG, log_path=log_path))


@needs_models
def test_at1_billing_email(real_client):
    response = real_client.post("/predict", json={
        "subject": "Invoice charged twice",
        "body": "My credit card was charged twice for the same invoice. Please refund the duplicate payment."})
    names = [department["name"] for department in response.json()["departments"]]
    assert "Billing and Payments" in names


@needs_models
def test_at2_vague_text_needs_review(real_client):
    response = real_client.post("/predict", json={"subject": "", "body": "hello, I need help"})
    assert response.json()["needs_review"] is True


@needs_models
def test_at4_very_long_body_is_answered(real_client):
    response = real_client.post("/predict", json={"subject": "Long", "body": "printer error again " * 2000})
    assert response.status_code == 200
