"""
AWS Lambda behind API Gateway (FR-16): check the request, call the SageMaker endpoint, return
the same response format as the local service. Lambda does not run the model.

API Gateway checks the API key before this code runs (FR-18: 403 without a valid key).

Package: this file + src/validation.py (plain Python). boto3 is already in the Lambda runtime.
Environment variable: ENDPOINT_NAME (e.g. nha-5-168-endpoint).

Status codes (SRS 4.3): 200 prediction, 400 invalid input, 500 endpoint error.
Every request prints one JSON line to CloudWatch Logs with time, latency, status, department,
confidence, review flag and model version, never the ticket text (FR-17, NFR-6).
"""

import json
import os
import time
from datetime import datetime, timezone

import validation

JSON_HEADERS = {"Content-Type": "application/json"}

_runtime_client = {"client": None}


def get_runtime_client():
    """Create the SageMaker runtime client once per Lambda container (reused while warm)."""
    if _runtime_client["client"] is None:
        import boto3
        _runtime_client["client"] = boto3.client("sagemaker-runtime")
    return _runtime_client["client"]


# ====================================================================== helpers
def respond(status, payload):
    """The response shape API Gateway (proxy integration) expects."""
    return {"statusCode": status, "headers": JSON_HEADERS, "body": json.dumps(payload)}


def log_request(status, latency_ms, result=None, error_kind=None):
    """FR-17: these fields only. NEVER the subject or the body (NFR-6)."""
    record = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": status,
        "latency_ms": round(latency_ms, 1),
    }
    if result is not None:
        record["model_version"] = result["model_version"]
        record["type"] = result["type"]["label"]
        record["department"] = result["departments"][0]["name"]
        record["confidence"] = result["departments"][0]["confidence"]
        record["needs_review"] = result["needs_review"]
    if error_kind is not None:
        record["error"] = error_kind
    print(json.dumps(record))


def read_request(event):
    """
    API Gateway gives the request body as a string (base64 if isBase64Encoded).
    Returns the parsed JSON object, or raises ValueError.
    """
    raw_body = event.get("body")
    if raw_body is None:
        raise ValueError("send a JSON object with a text field body (and optional subject).")
    if event.get("isBase64Encoded"):
        import base64
        raw_body = base64.b64decode(raw_body).decode("utf-8")
    try:
        data = json.loads(raw_body)
    except json.JSONDecodeError:
        raise ValueError("the request is not valid JSON.")
    if not isinstance(data, dict):
        raise ValueError("send a JSON object with a text field body (and optional subject).")
    return data


# ====================================================================== handler
def lambda_handler(event, context, runtime=None, endpoint_name=None):
    """
    runtime and endpoint_name are for tests; in AWS they come from boto3 and ENDPOINT_NAME.
    """
    started = time.perf_counter()

    def elapsed_ms():
        return (time.perf_counter() - started) * 1000

    # 1-2. read and check the request (same rules as predict(), from validation.py)
    try:
        data = read_request(event)
        subject, body = validation.validate_input(data.get("subject"), data.get("body"))
    except ValueError as error:
        log_request(400, elapsed_ms(), error_kind="invalid_input")
        return respond(400, {"error": str(error)})

    # 3. call the endpoint
    if runtime is None:
        runtime = get_runtime_client()
    if endpoint_name is None:
        endpoint_name = os.environ["ENDPOINT_NAME"]
    try:
        response = runtime.invoke_endpoint(
            EndpointName=endpoint_name,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps({"subject": subject, "body": body}),
        )
        result = json.loads(response["Body"].read())
    except Exception as error:
        # details stay in the logs (no ticket text in them), never in the response
        print(json.dumps({"endpoint_error": type(error).__name__}))
        log_request(500, elapsed_ms(), error_kind="endpoint")
        return respond(500, {"error": "internal error while running the model."})

    # 4. the endpoint refused the input (inference.py returns {"error": ...})
    if "error" in result:
        log_request(400, elapsed_ms(), error_kind="invalid_input")
        return respond(400, {"error": result["error"]})

    # 5-6. success
    log_request(200, elapsed_ms(), result=result)
    return respond(200, result)
