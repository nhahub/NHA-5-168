"""
Tests for aws/lambda_handler.py with a fake SageMaker runtime (no AWS account used).
Run from the project root:  pytest tests/test_lambda.py
"""

import base64
import io
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "aws"))
import lambda_handler  # noqa: E402

SECRET_WORDS = "zebra-invoice-4417"           # must never reach the logs

GOOD_RESULT = {
    "type": {"label": "Problem", "confidence": 0.84},
    "departments": [
        {"name": "Billing and Payments", "confidence": 0.58},
        {"name": "Technical Support", "confidence": 0.08},
        {"name": "Customer Service", "confidence": 0.07},
    ],
    "needs_review": False,
    "model_version": "baseline-v1",
}


class FakeRuntime:
    """Answers like invoke_endpoint, and remembers what it was sent."""

    def __init__(self, answer=None, fail=False):
        self.answer = answer if answer is not None else GOOD_RESULT
        self.fail = fail
        self.calls = []

    def invoke_endpoint(self, **arguments):
        self.calls.append(arguments)
        if self.fail:
            raise RuntimeError("ModelError: secret internal detail")
        return {"Body": io.BytesIO(json.dumps(self.answer).encode("utf-8"))}


def call(body_text, runtime=None, base64_encoded=False):
    runtime = runtime or FakeRuntime()
    if base64_encoded:
        body_text = base64.b64encode(body_text.encode("utf-8")).decode("ascii")
    event = {"body": body_text, "isBase64Encoded": base64_encoded}
    response = lambda_handler.lambda_handler(event, None, runtime=runtime, endpoint_name="nha-5-168-endpoint")
    return response, runtime


# ------------------------------------------------------------------ 1. success
def test_valid_request_is_forwarded_and_answered_200():
    response, runtime = call(json.dumps({"subject": "Charged twice", "body": "Two payments."}))
    assert response["statusCode"] == 200
    assert json.loads(response["body"]) == GOOD_RESULT
    sent = runtime.calls[0]
    assert sent["EndpointName"] == "nha-5-168-endpoint"
    assert json.loads(sent["Body"]) == {"subject": "Charged twice", "body": "Two payments."}


def test_missing_subject_is_sent_as_empty_and_base64_body_is_read():
    response, runtime = call(json.dumps({"body": "Two payments."}), base64_encoded=True)
    assert response["statusCode"] == 200
    assert json.loads(runtime.calls[0]["Body"])["subject"] == ""


# ------------------------------------------------------------------ 2. invalid input -> 400, endpoint not called
@pytest.mark.parametrize("body_text", [
    "not json",
    json.dumps(["a", "list"]),
    json.dumps({"subject": "x"}),
    json.dumps({"subject": "x", "body": "   "}),
    json.dumps({"subject": 5, "body": "text"}),
])
def test_invalid_request_gives_400_without_calling_the_endpoint(body_text):
    response, runtime = call(body_text)
    assert response["statusCode"] == 400
    assert "error" in json.loads(response["body"])
    assert runtime.calls == []


def test_endpoint_error_field_gives_400():
    response, _ = call(json.dumps({"body": "text"}), FakeRuntime(answer={"error": "body is empty"}))
    assert response["statusCode"] == 400


# ------------------------------------------------------------------ 3. endpoint failure -> 500
def test_endpoint_failure_gives_500_without_details():
    response, _ = call(json.dumps({"body": "text"}), FakeRuntime(fail=True))
    assert response["statusCode"] == 500
    assert "secret internal detail" not in response["body"]


# ------------------------------------------------------------------ 4. logs (FR-17, NFR-6)
def test_log_has_the_fields_and_never_the_ticket_text(capsys):
    call(json.dumps({"subject": SECRET_WORDS, "body": "My card " + SECRET_WORDS}))
    call(json.dumps({"subject": SECRET_WORDS, "body": " "}))
    call(json.dumps({"subject": SECRET_WORDS, "body": "text " + SECRET_WORDS}), FakeRuntime(fail=True))

    printed = capsys.readouterr().out
    assert SECRET_WORDS not in printed
    records = []
    for line in printed.strip().splitlines():
        records.append(json.loads(line))
    success = records[0]
    assert success["status"] == 200
    assert success["department"] == "Billing and Payments"
    assert success["confidence"] == 0.58
    assert success["needs_review"] is False
    assert "latency_ms" in success and "time" in success
    statuses = []
    for record in records:
        if "status" in record:
            statuses.append(record["status"])
    assert statuses == [200, 400, 500]
