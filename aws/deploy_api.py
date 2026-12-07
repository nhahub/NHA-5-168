"""
A4: the public entry point (FR-16, FR-18): AWS Lambda behind API Gateway, in front of the endpoint.

    client --POST /predict + x-api-key--> API Gateway (REST, Regional)
                                           |  403 without a valid key, 429 above the usage plan
                                           v
                                         Lambda nha-5-168-predict (aws/lambda_handler.py)
                                           |  400 invalid input, 503 cold start, 500 endpoint error
                                           v
                                         SageMaker endpoint nha-5-168-endpoint (deploy_endpoint.py)

Steps (each one is skipped or updated when it already exists, so the script can run again):
    1. Lambda zip: lambda_handler.py + validation.py, built the same way every time
    2. Lambda function: create, or update its code and settings
    3. REST API + resource /predict + method POST (API key required) + Lambda proxy integration
    4. permission: only this API's POST /predict may invoke the function
    5. deployment to the stage, API key, usage plan (throttle + daily quota) linked to the key
    6. API_URL and API_KEY written to .env (the key is never printed in full)
    7. smoke test over HTTPS: no key -> 403, bad input -> 400, good ticket -> 200 = predict() here

Run from the project root:
    python aws/deploy_api.py            deploy + smoke test
    python aws/deploy_api.py --smoke    smoke test only
    python aws/deploy_api.py --delete   delete the API, usage plan, key and function (after the course)
"""

import argparse
import io
import json
import logging
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
import predict as predict_module           # noqa: E402
import preprocess                          # noqa: E402
import s3_data                             # noqa: E402

logger = logging.getLogger("deploy_api")

SMOKE_TICKET = {
    "subject": "Charged twice for my subscription",
    "body": "Hello, I noticed two payments on my card this month for the same invoice.",
}
PERMISSION_ID = "apigateway-invoke-post-predict"


# ====================================================================== 1. names and pure helpers
def api_names(config, account_id):
    """Every name and ARN of this step, from config.yaml."""
    aws_config = config["aws"]
    api = aws_config["api"]
    region = aws_config["region"]
    return {
        "region": region,
        "account_id": account_id,
        "function_name": api["function_name"],
        "role_arn": f"arn:aws:iam::{account_id}:role/{api['lambda_role']}",
        "api_name": api["api_name"],
        "stage": api["stage"],
        "key_name": api["key_name"],
        "usage_plan_name": api["usage_plan_name"],
        "endpoint_name": aws_config["endpoint"]["name"],
    }


def lambda_environment(config):
    """The Lambda's environment variables (all strings)."""
    lambda_settings = config["aws"]["lambda"]
    return {
        "ENDPOINT_NAME": config["aws"]["endpoint"]["name"],
        "READ_TIMEOUT_SECONDS": str(lambda_settings["endpoint_read_timeout_seconds"]),
        "RETRY_AFTER_SECONDS": str(lambda_settings["retry_after_seconds"]),
    }


def lambda_zip_bytes():
    """
    The function code as a zip: aws/lambda_handler.py + src/validation.py at the top level.
    Fixed order, fixed date and fixed permissions: the same files always give the same bytes.
    """
    members = [
        ("lambda_handler.py", (PROJECT_ROOT / "aws" / "lambda_handler.py").read_bytes()),
        ("validation.py", (PROJECT_ROOT / "src" / "validation.py").read_bytes()),
    ]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in sorted(members):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content)
    return buffer.getvalue()


def integration_uri(region, function_arn):
    """The URI API Gateway uses to call a Lambda function (proxy integration)."""
    return f"arn:aws:apigateway:{region}:lambda:path/2015-03-31/functions/{function_arn}/invocations"


def invoke_source_arn(region, account_id, api_id):
    """Only POST /predict of this API, on any stage, may invoke the function."""
    return f"arn:aws:execute-api:{region}:{account_id}:{api_id}/*/POST/predict"


def invoke_url(region, api_id, stage):
    return f"https://{api_id}.execute-api.{region}.amazonaws.com/{stage}/predict"


def masked(secret):
    """Show only the last 4 characters of a secret."""
    if len(secret) <= 4:
        return "****"
    return "*" * (len(secret) - 4) + secret[-4:]


def set_env_values(env_path, values):
    """
    Write KEY=value lines into .env: replace a line that sets the same KEY, append the others.
    Every other line (the AWS keys) stays exactly as it was.
    """
    lines = []
    if env_path.exists():
        lines = env_path.read_text(encoding="utf-8").splitlines()
    written = set()
    for position in range(len(lines)):
        line = lines[position]
        for key in values:
            if line.startswith(key + "="):
                lines[position] = f"{key}={values[key]}"
                written.add(key)
    for key in values:
        if key not in written:
            lines.append(f"{key}={values[key]}")
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def error_code(error):
    """The AWS error code of a botocore ClientError ("" for anything else)."""
    response = getattr(error, "response", None) or {}
    return response.get("Error", {}).get("Code", "")


# ====================================================================== 2. Lambda function
def create_or_update_function(lambda_client, names, zip_bytes, environment, api_settings):
    """Create the function, or update its code and settings. Returns its ARN."""
    from botocore.exceptions import ClientError

    settings = {
        "Role": names["role_arn"],
        "Handler": "lambda_handler.lambda_handler",
        "Runtime": api_settings["lambda_runtime"],
        "Timeout": int(api_settings["lambda_timeout_seconds"]),
        "MemorySize": int(api_settings["lambda_memory_mb"]),
        "Environment": {"Variables": environment},
    }
    try:
        lambda_client.get_function(FunctionName=names["function_name"])
        exists = True
    except ClientError as error:
        if error_code(error) != "ResourceNotFoundException":
            raise
        exists = False

    if not exists:
        response = lambda_client.create_function(FunctionName=names["function_name"],
                                                 Code={"ZipFile": zip_bytes}, **settings)
        lambda_client.get_waiter("function_active_v2").wait(FunctionName=names["function_name"])
        logger.info("function created: %s", names["function_name"])
        return response["FunctionArn"]

    lambda_client.update_function_code(FunctionName=names["function_name"], ZipFile=zip_bytes)
    lambda_client.get_waiter("function_updated_v2").wait(FunctionName=names["function_name"])
    response = lambda_client.update_function_configuration(FunctionName=names["function_name"], **settings)
    lambda_client.get_waiter("function_updated_v2").wait(FunctionName=names["function_name"])
    logger.info("function updated: %s", names["function_name"])
    return response["FunctionArn"]


# ====================================================================== 3-4. REST API
def find_rest_api(apigateway, api_name):
    """The id of the REST API with this name, or None."""
    position = None
    while True:
        request = {"limit": 500}
        if position is not None:
            request["position"] = position
        response = apigateway.get_rest_apis(**request)
        for item in response.get("items", []):
            if item["name"] == api_name:
                return item["id"]
        position = response.get("position")
        if position is None:
            return None


def create_or_find_api(apigateway, names):
    api_id = find_rest_api(apigateway, names["api_name"])
    if api_id is not None:
        logger.info("REST API exists: %s (%s)", names["api_name"], api_id)
        return api_id
    response = apigateway.create_rest_api(name=names["api_name"],
                                          description="AI Document Classification & Routing: POST /predict",
                                          endpointConfiguration={"types": ["REGIONAL"]})
    logger.info("REST API created: %s (%s)", names["api_name"], response["id"])
    return response["id"]


def predict_resource_id(apigateway, api_id):
    """The id of /predict, created under / if missing."""
    response = apigateway.get_resources(restApiId=api_id, limit=500)
    root_id = None
    for item in response["items"]:
        if item["path"] == "/predict":
            return item["id"]
        if item["path"] == "/":
            root_id = item["id"]
    created = apigateway.create_resource(restApiId=api_id, parentId=root_id, pathPart="predict")
    logger.info("resource created: /predict")
    return created["id"]


def setup_post_predict(apigateway, lambda_client, names, api_id, function_arn):
    """POST /predict: API key required, Lambda proxy integration, and the invoke permission."""
    from botocore.exceptions import ClientError

    resource_id = predict_resource_id(apigateway, api_id)
    try:
        apigateway.put_method(restApiId=api_id, resourceId=resource_id, httpMethod="POST",
                              authorizationType="NONE", apiKeyRequired=True)
    except ClientError as error:
        if error_code(error) != "ConflictException":
            raise
        # the method exists: make sure the key is still required
        apigateway.update_method(restApiId=api_id, resourceId=resource_id, httpMethod="POST",
                                 patchOperations=[{"op": "replace", "path": "/apiKeyRequired", "value": "true"}])
    apigateway.put_integration(restApiId=api_id, resourceId=resource_id, httpMethod="POST",
                               type="AWS_PROXY", integrationHttpMethod="POST",
                               uri=integration_uri(names["region"], function_arn), timeoutInMillis=29000)
    try:
        lambda_client.add_permission(FunctionName=names["function_name"], StatementId=PERMISSION_ID,
                                     Action="lambda:InvokeFunction", Principal="apigateway.amazonaws.com",
                                     SourceArn=invoke_source_arn(names["region"], names["account_id"], api_id))
    except ClientError as error:
        if error_code(error) != "ResourceConflictException":
            raise
    logger.info("POST /predict -> %s (API key required)", names["function_name"])


# ====================================================================== 5. stage, key, usage plan
def deploy_stage(apigateway, api_id, stage):
    apigateway.create_deployment(restApiId=api_id, stageName=stage,
                                 description="deploy_api.py " + time.strftime("%Y-%m-%d %H:%M"))
    logger.info("deployed to stage: %s", stage)


def create_or_find_key(apigateway, key_name):
    """(key id, key value) of the API key with this name; created if missing."""
    response = apigateway.get_api_keys(nameQuery=key_name, includeValues=True, limit=500)
    for item in response.get("items", []):
        if item["name"] == key_name:
            return item["id"], item["value"]
    created = apigateway.create_api_key(name=key_name, enabled=True,
                                        description="demo key for the document routing API")
    logger.info("API key created: %s", key_name)
    return created["id"], created["value"]


def create_or_update_usage_plan(apigateway, names, api_id, key_id, api_settings):
    """Usage plan with throttle + daily quota, attached to this API stage and to the key."""
    from botocore.exceptions import ClientError

    plan_id = None
    attached = False
    response = apigateway.get_usage_plans(limit=500)
    for item in response.get("items", []):
        if item["name"] == names["usage_plan_name"]:
            plan_id = item["id"]
            for api_stage in item.get("apiStages", []):
                if api_stage["apiId"] == api_id and api_stage["stage"] == names["stage"]:
                    attached = True

    throttle = {"rateLimit": float(api_settings["throttle_rate_per_second"]),
                "burstLimit": int(api_settings["throttle_burst"])}
    quota = {"limit": int(api_settings["quota_per_day"]), "period": "DAY"}
    if plan_id is None:
        created = apigateway.create_usage_plan(name=names["usage_plan_name"], throttle=throttle, quota=quota,
                                               apiStages=[{"apiId": api_id, "stage": names["stage"]}])
        plan_id = created["id"]
        logger.info("usage plan created: %s", names["usage_plan_name"])
    else:
        operations = [
            {"op": "replace", "path": "/throttle/rateLimit", "value": str(throttle["rateLimit"])},
            {"op": "replace", "path": "/throttle/burstLimit", "value": str(throttle["burstLimit"])},
            {"op": "replace", "path": "/quota/limit", "value": str(quota["limit"])},
        ]
        if not attached:
            operations.append({"op": "add", "path": "/apiStages", "value": f"{api_id}:{names['stage']}"})
        apigateway.update_usage_plan(usagePlanId=plan_id, patchOperations=operations)
        logger.info("usage plan updated: %s", names["usage_plan_name"])

    try:
        apigateway.create_usage_plan_key(usagePlanId=plan_id, keyId=key_id, keyType="API_KEY")
    except ClientError as error:
        if error_code(error) != "ConflictException":
            raise
    logger.info("throttle %s req/s (burst %s), quota %s req/day", throttle["rateLimit"],
                throttle["burstLimit"], quota["limit"])
    return plan_id


# ====================================================================== 7. smoke test over HTTPS
def http_post(url, payload, api_key=None, timeout=35):
    """POST JSON. Returns (status, headers dict, body text); HTTP errors are returned, not raised."""
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key is not None:
        headers["x-api-key"] = api_key
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, dict(response.headers), response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers), error.read().decode("utf-8")


def post_with_patience(url, payload, api_key, attempts=8):
    """
    A new key needs a short time to work (403 at first), and a sleeping endpoint answers 503 with
    Retry-After: wait and try again, as a real client should.
    """
    status, headers, body = None, {}, ""
    for attempt in range(1, attempts + 1):
        started = time.time()
        status, headers, body = http_post(url, payload, api_key)
        logger.info("try %d: HTTP %s in %.1f s", attempt, status, time.time() - started)
        if status == 503:
            time.sleep(int(headers.get("Retry-After", "10")))
        elif status == 403:
            time.sleep(10)
        else:
            return status, headers, body
    return status, headers, body


def smoke_test(url, api_key):
    failures = []

    status, _, _ = http_post(url, SMOKE_TICKET, api_key=None)
    logger.info("no API key        -> HTTP %s (expected 403)", status)
    if status != 403:
        failures.append(f"no key gave {status}, expected 403")

    status, _, body = post_with_patience(url, {"subject": "hello", "body": ""}, api_key)
    logger.info("empty body        -> HTTP %s (expected 400) %s", status, body)
    if status != 400:
        failures.append(f"empty body gave {status}, expected 400")

    status, _, body = post_with_patience(url, SMOKE_TICKET, api_key)
    logger.info("valid ticket      -> HTTP %s (expected 200)", status)
    if status != 200:
        failures.append(f"valid ticket gave {status}, expected 200: {body}")
    else:
        cloud_answer = json.loads(body)
        local_answer = predict_module.predict(SMOKE_TICKET["subject"], SMOKE_TICKET["body"])
        print(json.dumps(cloud_answer, indent=2))
        if cloud_answer != local_answer:
            failures.append("the API answer differs from predict() on this machine")

    if failures:
        for failure in failures:
            logger.error("SMOKE TEST FAILED: %s", failure)
        raise SystemExit(1)
    logger.info("SMOKE TEST PASSED: 403 without key, 400 for bad input, 200 identical to predict()")


# ====================================================================== delete (after the course)
def delete_everything(apigateway, lambda_client, names):
    from botocore.exceptions import ClientError

    api_id = find_rest_api(apigateway, names["api_name"])
    plans = apigateway.get_usage_plans(limit=500).get("items", [])
    for plan in plans:
        if plan["name"] == names["usage_plan_name"]:
            operations = []
            for api_stage in plan.get("apiStages", []):
                operations.append({"op": "remove", "path": "/apiStages",
                                   "value": f"{api_stage['apiId']}:{api_stage['stage']}"})
            if operations:
                apigateway.update_usage_plan(usagePlanId=plan["id"], patchOperations=operations)
            apigateway.delete_usage_plan(usagePlanId=plan["id"])
            logger.info("usage plan deleted: %s", names["usage_plan_name"])
    keys = apigateway.get_api_keys(nameQuery=names["key_name"], limit=500).get("items", [])
    for key in keys:
        if key["name"] == names["key_name"]:
            apigateway.delete_api_key(apiKey=key["id"])
            logger.info("API key deleted: %s", names["key_name"])
    if api_id is not None:
        apigateway.delete_rest_api(restApiId=api_id)
        logger.info("REST API deleted: %s", names["api_name"])
    try:
        lambda_client.delete_function(FunctionName=names["function_name"])
        logger.info("function deleted: %s", names["function_name"])
    except ClientError as error:
        if error_code(error) != "ResourceNotFoundException":
            raise


# ====================================================================== main
def main():
    parser = argparse.ArgumentParser(description="Deploy Lambda + API Gateway in front of the endpoint.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="smoke test only")
    mode.add_argument("--delete", action="store_true", help="delete the API, usage plan, key and function")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    import boto3

    config = preprocess.load_config(PROJECT_ROOT / "config.yaml")
    s3_data.make_s3_client(config, PROJECT_ROOT)            # loads .env (and checks it exists)
    region = config["aws"]["region"]
    account_id = boto3.client("sts", region_name=region).get_caller_identity()["Account"]
    names = api_names(config, account_id)
    apigateway = boto3.client("apigateway", region_name=region)
    lambda_client = boto3.client("lambda", region_name=region)
    env_path = PROJECT_ROOT / ".env"

    if arguments.delete:
        delete_everything(apigateway, lambda_client, names)
        return

    if not arguments.smoke:
        api_settings = config["aws"]["api"]
        function_arn = create_or_update_function(lambda_client, names, lambda_zip_bytes(),
                                                 lambda_environment(config), api_settings)
        api_id = create_or_find_api(apigateway, names)
        setup_post_predict(apigateway, lambda_client, names, api_id, function_arn)
        deploy_stage(apigateway, api_id, names["stage"])
        key_id, key_value = create_or_find_key(apigateway, names["key_name"])
        create_or_update_usage_plan(apigateway, names, api_id, key_id, api_settings)
        url = invoke_url(region, api_id, names["stage"])
        set_env_values(env_path, {"API_URL": url, "API_KEY": key_value})
        logger.info("API URL: %s", url)
        logger.info("API key: %s (full value saved in .env as API_KEY)", masked(key_value))

    from dotenv import dotenv_values
    stored = dotenv_values(env_path)
    if not stored.get("API_URL") or not stored.get("API_KEY"):
        raise SystemExit("API_URL / API_KEY not in .env: run python aws/deploy_api.py first.")
    smoke_test(stored["API_URL"], stored["API_KEY"])


if __name__ == "__main__":
    main()
