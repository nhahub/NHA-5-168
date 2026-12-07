"""
A3: deploy the packaged model to a SageMaker Serverless endpoint (FR-16), then smoke-test it.

Uses boto3 only (the SageMaker Python SDK does not support Windows).
Every name starts with "nha-5-168-": the IAM policy allows only those (aws/iam/).

Steps:
    1. account ID (sts:GetCallerIdentity needs no permission) -> role ARN and image URI
    2. CreateModel           nha-5-168-<version>          (skipped if it exists)
    3. CreateEndpointConfig  nha-5-168-<version>-serverless  (skipped if it exists)
    4. CreateEndpoint or UpdateEndpoint, then wait until InService (a few minutes)
    5. smoke test: the same ticket through the endpoint and through predict() on this machine;
       the two answers must be identical

Run from the project root:
    python aws/deploy_endpoint.py             deploy + smoke test
    python aws/deploy_endpoint.py --smoke     smoke test only
    python aws/deploy_endpoint.py --delete    delete the endpoint (the model and config stay)
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
import predict as predict_module           # noqa: E402
import preprocess                          # noqa: E402
import s3_data                             # noqa: E402

logger = logging.getLogger("deploy_endpoint")

SMOKE_TICKET = {
    "subject": "Charged twice for my subscription",
    "body": "Hello, I noticed two payments on my card this month for the same invoice.",
}


# ====================================================================== 1. names
def deployment_names(config, account_id):
    """Every name and ARN the deployment uses, built from config.yaml."""
    aws_config = config["aws"]
    serving = aws_config["serving"]
    region = aws_config["region"]
    version = config["inference"]["model"]["version"]
    # The model files are named by version; the SageMaker model also carries a revision,
    # because changing its settings (e.g. Environment) needs a new SageMaker model name.
    model_name = "nha-5-168-" + version + "-r" + str(serving["revision"])
    return {
        "region": region,
        "model_name": model_name,
        "endpoint_config_name": model_name + "-serverless",
        "endpoint_name": aws_config["endpoint"]["name"],
        "role_arn": f"arn:aws:iam::{account_id}:role/{serving['sagemaker_role']}",
        "image_uri": (f"{serving['image_registry_account']}.dkr.ecr.{region}.amazonaws.com/"
                      f"{serving['image_repository']}:{serving['image_tag']}"),
        "model_data_url": f"s3://{aws_config['s3_bucket']}/{serving['model_prefix']}/{version}/model.tar.gz",
    }


def make_clients(config):
    """Load the keys from .env, then open the AWS clients for the configured region."""
    import boto3

    s3_data.make_s3_client(config, PROJECT_ROOT)       # loads .env (and checks it exists)
    region = config["aws"]["region"]
    return {
        "sts": boto3.client("sts", region_name=region),
        "sagemaker": boto3.client("sagemaker", region_name=region),
        "runtime": boto3.client("sagemaker-runtime", region_name=region),
    }


def already_exists(error):
    """SageMaker says 'Cannot create already existing ...' with a ValidationException."""
    message = str(error)
    return "already existing" in message or "already exists" in message


# ====================================================================== 2-4. deploy
# Where the container installs our code at startup.
# The container runs "pip install . -r requirements.txt" in code/ before it serves (sagemaker-containers,
# no way to skip it). A serverless endpoint runs as a non-root user that cannot write to /opt/venv,
# so that install failed with "Permission denied" (CloudWatch, 2026-12-05). /tmp is writable, so:
#   PIP_TARGET=/tmp   pip installs our modules (and scikit-learn 1.9.1) into /tmp
#   PIP_NO_DEPS=1     only those two: numpy, scipy, joblib ... are already in the container
#   PYTHONPATH=/tmp   Python finds them there, before the container's own scikit-learn 1.9.0
# Cold start (r3, from the CloudWatch timeline of 2026-12-06: 35 s in total):
#   SAGEMAKER_MODEL_SERVER_WORKERS=1  one worker: two workers loaded sklearn + the models at the same
#                                     time on the small serverless CPU (~12 s); one is enough here
#   PIP_NO_BUILD_ISOLATION=0          use the setuptools already in the container instead of downloading
#                                     it (~3 s). pip reads this variable upside down: "0" turns isolation OFF
INSTALL_DIRECTORY = "/tmp"


def container_environment(region):
    """Environment variables of the SageMaker model."""
    return {
        "SAGEMAKER_PROGRAM": "inference.py",
        "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
        "SAGEMAKER_CONTAINER_LOG_LEVEL": "20",
        "SAGEMAKER_REGION": region,
        "PIP_TARGET": INSTALL_DIRECTORY,
        "PIP_NO_DEPS": "1",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "PIP_NO_BUILD_ISOLATION": "0",
        "PYTHONPATH": INSTALL_DIRECTORY,
        "SAGEMAKER_MODEL_SERVER_WORKERS": "1",
    }


def create_model(sagemaker, names):
    from botocore.exceptions import ClientError

    try:
        sagemaker.create_model(
            ModelName=names["model_name"],
            ExecutionRoleArn=names["role_arn"],
            PrimaryContainer={
                "Image": names["image_uri"],
                "ModelDataUrl": names["model_data_url"],
                "Environment": container_environment(names["region"]),
            },
        )
        logger.info("model created: %s", names["model_name"])
    except ClientError as error:
        if not already_exists(error):
            raise
        logger.info("model exists: %s (kept)", names["model_name"])


def create_endpoint_config(sagemaker, names, endpoint_settings):
    from botocore.exceptions import ClientError

    try:
        sagemaker.create_endpoint_config(
            EndpointConfigName=names["endpoint_config_name"],
            ProductionVariants=[{
                "VariantName": "AllTraffic",
                "ModelName": names["model_name"],
                "ServerlessConfig": {
                    "MemorySizeInMB": int(endpoint_settings["memory_size_mb"]),
                    "MaxConcurrency": int(endpoint_settings["max_concurrency"]),
                },
            }],
        )
        logger.info("endpoint config created: %s", names["endpoint_config_name"])
    except ClientError as error:
        if not already_exists(error):
            raise
        logger.info("endpoint config exists: %s (kept)", names["endpoint_config_name"])


def endpoint_status(sagemaker, endpoint_name):
    """The endpoint's status and config name, or (None, None) if it does not exist."""
    from botocore.exceptions import ClientError

    try:
        description = sagemaker.describe_endpoint(EndpointName=endpoint_name)
    except ClientError as error:
        if "Could not find endpoint" in str(error):
            return None, None
        raise
    return description["EndpointStatus"], description["EndpointConfigName"]


def wait_deleted(sagemaker, endpoint_name, timeout_seconds=600):
    """Poll every 15 s until the endpoint no longer exists."""
    started = time.time()
    while True:
        status, _ = endpoint_status(sagemaker, endpoint_name)
        if status is None:
            logger.info("endpoint deleted: %s (%d s)", endpoint_name, time.time() - started)
            return
        if time.time() - started > timeout_seconds:
            raise TimeoutError(f"endpoint still exists after {timeout_seconds} s (status {status})")
        logger.info("endpoint status: %s, waiting for the delete (%d s)", status, time.time() - started)
        time.sleep(15)


def create_or_update_endpoint(sagemaker, names):
    status, current_config = endpoint_status(sagemaker, names["endpoint_name"])
    if status == "Failed":
        # A failed endpoint cannot be updated: delete it, then create it again below.
        logger.info("endpoint is Failed (config %s): deleting it first", current_config)
        sagemaker.delete_endpoint(EndpointName=names["endpoint_name"])
        wait_deleted(sagemaker, names["endpoint_name"])
        status, current_config = None, None
    if status is None:
        sagemaker.create_endpoint(EndpointName=names["endpoint_name"],
                                  EndpointConfigName=names["endpoint_config_name"])
        logger.info("endpoint creating: %s", names["endpoint_name"])
    elif current_config == names["endpoint_config_name"]:
        logger.info("endpoint already uses %s (status %s)", current_config, status)
    else:
        sagemaker.update_endpoint(EndpointName=names["endpoint_name"],
                                  EndpointConfigName=names["endpoint_config_name"])
        logger.info("endpoint updating: %s -> %s", current_config, names["endpoint_config_name"])


def wait_in_service(sagemaker, endpoint_name, timeout_seconds=1200):
    """Poll every 30 s; stop with the failure reason if it fails."""
    started = time.time()
    while True:
        description = sagemaker.describe_endpoint(EndpointName=endpoint_name)
        status = description["EndpointStatus"]
        logger.info("endpoint status: %s (%d s)", status, time.time() - started)
        if status == "InService":
            return
        if status == "Failed":
            raise RuntimeError("endpoint failed: " + description.get("FailureReason", "no reason given")
                               + " (see CloudWatch log group /aws/sagemaker/Endpoints/" + endpoint_name + ")")
        if time.time() - started > timeout_seconds:
            raise TimeoutError(f"endpoint not InService after {timeout_seconds} s")
        time.sleep(30)


# ====================================================================== 5. smoke test
def smoke_test(runtime, endpoint_name):
    """Same ticket on the endpoint and locally: the answers must be identical (same model, NFR-7)."""
    started = time.time()
    response = runtime.invoke_endpoint(EndpointName=endpoint_name, ContentType="application/json",
                                       Accept="application/json", Body=json.dumps(SMOKE_TICKET))
    seconds = time.time() - started
    cloud_answer = json.loads(response["Body"].read())
    local_answer = predict_module.predict(SMOKE_TICKET["subject"], SMOKE_TICKET["body"])

    print(json.dumps(cloud_answer, indent=2))
    logger.info("endpoint answered in %.1f s (the first call after idle includes the cold start)", seconds)
    if cloud_answer == local_answer:
        logger.info("SMOKE TEST PASSED: the endpoint answer is identical to predict() on this machine")
    else:
        logger.error("SMOKE TEST FAILED: endpoint and local answers differ")
        print(json.dumps(local_answer, indent=2))
        raise SystemExit(1)


# ====================================================================== main
def main():
    parser = argparse.ArgumentParser(description="Deploy the model to a SageMaker Serverless endpoint.")
    parser.add_argument("--smoke", action="store_true", help="smoke test only")
    parser.add_argument("--delete", action="store_true", help="delete the endpoint")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = preprocess.load_config(PROJECT_ROOT / "config.yaml")
    clients = make_clients(config)
    account_id = clients["sts"].get_caller_identity()["Account"]
    names = deployment_names(config, account_id)

    if arguments.delete:
        clients["sagemaker"].delete_endpoint(EndpointName=names["endpoint_name"])
        logger.info("endpoint deleted: %s", names["endpoint_name"])
        return
    if not arguments.smoke:
        logger.info("image: %s", names["image_uri"])
        logger.info("model data: %s", names["model_data_url"])
        create_model(clients["sagemaker"], names)
        create_endpoint_config(clients["sagemaker"], names, config["aws"]["endpoint"])
        create_or_update_endpoint(clients["sagemaker"], names)
        wait_in_service(clients["sagemaker"], names["endpoint_name"])
    smoke_test(clients["runtime"], names["endpoint_name"])


if __name__ == "__main__":
    main()
