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


# ------------------------------------------------------------------ 3b. cold start -> 503 + Retry-After
class SlowRuntime:
    """Raises the same error type botocore raises when the read timeout expires."""

    def invoke_endpoint(self, **arguments):
        from botocore.exceptions import ReadTimeoutError
        raise ReadTimeoutError(endpoint_url="https://runtime.sagemaker.eu-north-1.amazonaws.com")


def test_cold_start_timeout_gives_503_with_retry_after(capsys, monkeypatch):
    pytest.importorskip("botocore")
    monkeypatch.setenv("RETRY_AFTER_SECONDS", "10")
    response, _ = call(json.dumps({"body": "text " + SECRET_WORDS}), SlowRuntime())
    assert response["statusCode"] == 503
    assert response["headers"]["Retry-After"] == "10"
    assert response["headers"]["Content-Type"] == "application/json"
    assert "Retry in about 10 seconds" in json.loads(response["body"])["error"]
    log_lines = capsys.readouterr().out
    assert '"cold_start_timeout"' in log_lines
    assert SECRET_WORDS not in log_lines


def test_runtime_client_has_a_short_read_timeout_and_no_retries(monkeypatch):
    pytest.importorskip("boto3")
    monkeypatch.setenv("READ_TIMEOUT_SECONDS", "24")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-north-1")
    # fake keys: boto3 stops at the environment and never reads this machine's ~/.aws profiles
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setitem(lambda_handler._runtime_client, "client", None)
    client = lambda_handler.get_runtime_client()
    assert client.meta.config.read_timeout == 24
    assert client.meta.config.retries["total_max_attempts"] == 1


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
