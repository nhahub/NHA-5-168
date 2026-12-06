"""
Tests for aws/deploy_api.py (no AWS account used).
Run from the project root:  pytest tests/test_deploy_api.py
"""

import io
import sys
import zipfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "aws"))
import deploy_api  # noqa: E402
import preprocess  # noqa: E402

CONFIG = preprocess.load_config(PROJECT_ROOT / "config.yaml")


# ------------------------------------------------------------------ 1. names and settings
def test_names_follow_the_iam_prefix_and_the_lambda_role():
    names = deploy_api.api_names(CONFIG, "123456789012")
    assert names["function_name"].startswith("nha-5-168-")       # IAM allows function:nha-5-168-* only
    assert names["role_arn"] == "arn:aws:iam::123456789012:role/nha-5-168-lambda-exec"   # PassRole allows it
    assert names["endpoint_name"] == CONFIG["aws"]["endpoint"]["name"]


def test_lambda_stops_before_api_gateway_and_reads_before_the_lambda_stops():
    api = CONFIG["aws"]["api"]
    read_timeout = CONFIG["aws"]["lambda"]["endpoint_read_timeout_seconds"]
    assert api["lambda_timeout_seconds"] < 29                      # API Gateway stops at 29 s
    assert read_timeout + 3 < api["lambda_timeout_seconds"]        # read + connect timeouts fit inside


def test_lambda_environment_is_strings_and_names_the_endpoint():
    environment = deploy_api.lambda_environment(CONFIG)
    assert environment["ENDPOINT_NAME"] == CONFIG["aws"]["endpoint"]["name"]
    for value in environment.values():
        assert isinstance(value, str)


# ------------------------------------------------------------------ 2. zip
def test_zip_has_the_two_files_and_is_the_same_every_time():
    first = deploy_api.lambda_zip_bytes()
    assert first == deploy_api.lambda_zip_bytes()
    with zipfile.ZipFile(io.BytesIO(first)) as archive:
        assert archive.namelist() == ["lambda_handler.py", "validation.py"]
        assert archive.read("validation.py") == (PROJECT_ROOT / "src" / "validation.py").read_bytes()


# ------------------------------------------------------------------ 3. ARNs and URL
def test_arns_and_url():
    function_arn = "arn:aws:lambda:eu-north-1:123456789012:function:nha-5-168-predict"
    assert deploy_api.integration_uri("eu-north-1", function_arn) == (
        "arn:aws:apigateway:eu-north-1:lambda:path/2015-03-31/functions/" + function_arn + "/invocations")
    assert deploy_api.invoke_source_arn("eu-north-1", "123456789012", "abc123") == (
        "arn:aws:execute-api:eu-north-1:123456789012:abc123/*/POST/predict")
    assert deploy_api.invoke_url("eu-north-1", "abc123", "prod") == (
        "https://abc123.execute-api.eu-north-1.amazonaws.com/prod/predict")


# ------------------------------------------------------------------ 4. secrets
def test_masked_shows_only_the_last_four_characters():
    assert deploy_api.masked("abcdefgh1234") == "********1234"
    assert deploy_api.masked("abc") == "****"


def test_env_values_replace_their_line_and_keep_the_other_lines(tmp_path):
    env_path = tmp_path / ".env"
    env_path.write_text("AWS_ACCESS_KEY_ID=keep-me\nAPI_KEY=old\n", encoding="utf-8")
    deploy_api.set_env_values(env_path, {"API_KEY": "new", "API_URL": "https://x/prod/predict"})
    assert env_path.read_text(encoding="utf-8").splitlines() == [
        "AWS_ACCESS_KEY_ID=keep-me", "API_KEY=new", "API_URL=https://x/prod/predict"]


# ------------------------------------------------------------------ 5. usage plan with a fake API Gateway
class FakeApiGateway:
    def __init__(self, plans):
        self.plans = plans
        self.calls = []

    def get_usage_plans(self, limit):
        return {"items": self.plans}

    def create_usage_plan(self, **arguments):
        self.calls.append(("create_usage_plan", arguments))
        return {"id": "new-plan"}

    def update_usage_plan(self, usagePlanId, patchOperations):
        self.calls.append(("update_usage_plan", patchOperations))

    def create_usage_plan_key(self, usagePlanId, keyId, keyType):
        self.calls.append(("create_usage_plan_key", usagePlanId, keyId))


def test_new_usage_plan_has_throttle_quota_stage_and_key():
    fake = FakeApiGateway(plans=[])
    names = deploy_api.api_names(CONFIG, "123456789012")
    plan_id = deploy_api.create_or_update_usage_plan(fake, names, "api1", "key1", CONFIG["aws"]["api"])
    assert plan_id == "new-plan"
    created = fake.calls[0][1]
    assert created["throttle"] == {"rateLimit": 5.0, "burstLimit": 10}
    assert created["quota"] == {"limit": 1000, "period": "DAY"}
    assert created["apiStages"] == [{"apiId": "api1", "stage": "prod"}]
    assert fake.calls[-1] == ("create_usage_plan_key", "new-plan", "key1")


def test_existing_plan_gets_the_new_api_stage_added():
    names = deploy_api.api_names(CONFIG, "123456789012")
    fake = FakeApiGateway(plans=[{"name": names["usage_plan_name"], "id": "plan9",
                                  "apiStages": [{"apiId": "old-api", "stage": "prod"}]}])
    deploy_api.create_or_update_usage_plan(fake, names, "api1", "key1", CONFIG["aws"]["api"])
    operations = fake.calls[0][1]
    assert {"op": "add", "path": "/apiStages", "value": "api1:prod"} in operations
