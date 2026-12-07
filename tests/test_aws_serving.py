"""
Tests for aws/package_model.py and aws/inference.py (no AWS account used).
Tests that need the trained baseline are skipped when it is missing.
Run from the project root:  pytest tests/test_aws_serving.py
"""

import hashlib
import json
import sys
import tarfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "aws"))
import deploy_endpoint  # noqa: E402
import inference  # noqa: E402
import package_model  # noqa: E402
import predict as predict_module  # noqa: E402
import preprocess  # noqa: E402

CONFIG = preprocess.load_config(PROJECT_ROOT / "config.yaml")
MODELS_DIR = PROJECT_ROOT / CONFIG["baseline"]["models_dir"]
needs_models = pytest.mark.skipif(not (MODELS_DIR / "department" / "pipeline.joblib").exists(),
                                  reason="baseline models not trained on this machine")


# ------------------------------------------------------------------ 1. archive
@needs_models
def test_archive_is_reproducible_and_holds_the_expected_files(tmp_path):
    members = package_model.archive_members(CONFIG)
    first = package_model.build_archive(members, tmp_path / "a" / "model.tar.gz")
    second = package_model.build_archive(members, tmp_path / "b" / "model.tar.gz")
    assert first.read_bytes() == second.read_bytes()

    with tarfile.open(first) as archive:
        names = sorted(archive.getnames())
    assert names == sorted([
        "code/inference.py", "code/predict.py", "code/preprocess.py", "code/requirements.txt", "code/validation.py",
        "config.yaml", "department/best_config.json", "department/pipeline.joblib",
        "type/best_config.json", "type/pipeline.joblib",
    ])


def test_requirements_pin_the_installed_scikit_learn():
    import sklearn
    assert f"scikit-learn=={sklearn.__version__}" in package_model.requirements_text()


def test_manifest_lists_the_hash_of_every_file():
    members = [("b.txt", b"two"), ("a.txt", b"one")]
    manifest = package_model.build_manifest(members, "test-v1", "abc")
    assert list(manifest["files"]) == ["a.txt", "b.txt"]
    assert manifest["files"]["a.txt"] == hashlib.sha256(b"one").hexdigest()


# ------------------------------------------------------------------ 2. endpoint names
def test_every_name_starts_with_the_project_prefix_allowed_by_iam():
    names = deploy_endpoint.deployment_names(CONFIG, "123456789012")
    assert names["model_name"].startswith("nha-5-168-")
    assert names["endpoint_config_name"].startswith("nha-5-168-")
    assert names["endpoint_name"].startswith("nha-5-168-")
    assert names["role_arn"] == "arn:aws:iam::123456789012:role/nha-5-168-sagemaker-exec"
    assert names["model_data_url"].endswith("/model.tar.gz")


def test_model_name_carries_version_and_revision():
    names = deploy_endpoint.deployment_names(CONFIG, "123456789012")
    version = CONFIG["inference"]["model"]["version"]
    revision = CONFIG["aws"]["serving"]["revision"]
    assert names["model_name"] == f"nha-5-168-{version}-r{revision}"
    assert names["endpoint_config_name"] == names["model_name"] + "-serverless"


def test_container_installs_the_code_into_a_writable_folder_on_the_python_path():
    # the serverless container cannot write to /opt/venv (CloudWatch, 2026-12-05)
    environment = deploy_endpoint.container_environment("eu-north-1")
    assert environment["PIP_TARGET"] == "/tmp"
    assert environment["PYTHONPATH"] == environment["PIP_TARGET"]
    assert environment["PIP_NO_DEPS"] == "1"
    assert environment["PIP_NO_BUILD_ISOLATION"] == "0"        # "0" = isolation OFF (pip reads it upside down)
    assert environment["SAGEMAKER_MODEL_SERVER_WORKERS"] == "1"
    assert environment["SAGEMAKER_PROGRAM"] == "inference.py"
    for value in environment.values():
        assert isinstance(value, str)          # SageMaker accepts string values only


class FakeSageMaker:
    """Records the calls; describe_endpoint follows a list of statuses (None = not found)."""

    def __init__(self, statuses):
        self.statuses = list(statuses)
        self.calls = []

    def describe_endpoint(self, EndpointName):
        status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        if status is None:
            from botocore.exceptions import ClientError
            raise ClientError({"Error": {"Code": "ValidationException",
                                         "Message": "Could not find endpoint " + EndpointName}},
                              "DescribeEndpoint")
        return {"EndpointStatus": status, "EndpointConfigName": "old-config"}

    def delete_endpoint(self, EndpointName):
        self.calls.append("delete")

    def create_endpoint(self, EndpointName, EndpointConfigName):
        self.calls.append("create")

    def update_endpoint(self, EndpointName, EndpointConfigName):
        self.calls.append("update")


def test_a_failed_endpoint_is_deleted_then_created(monkeypatch):
    pytest.importorskip("botocore")
    monkeypatch.setattr(deploy_endpoint.time, "sleep", lambda seconds: None)
    names = deploy_endpoint.deployment_names(CONFIG, "123456789012")
    # Failed -> (delete) Deleting -> gone
    fake = FakeSageMaker(["Failed", "Deleting", None])
    deploy_endpoint.create_or_update_endpoint(fake, names)
    assert fake.calls == ["delete", "create"]


def test_a_working_endpoint_with_an_old_config_is_updated():
    pytest.importorskip("botocore")
    names = deploy_endpoint.deployment_names(CONFIG, "123456789012")
    fake = FakeSageMaker(["InService"])
    deploy_endpoint.create_or_update_endpoint(fake, names)
    assert fake.calls == ["update"]


# ------------------------------------------------------------------ 3. inference.py = predict()
@needs_models
def test_inference_gives_the_same_answer_as_predict(tmp_path):
    members = package_model.archive_members(CONFIG)
    archive_path = package_model.build_archive(members, tmp_path / "model.tar.gz")
    model_dir = tmp_path / "model"
    with tarfile.open(archive_path) as archive:
        archive.extractall(model_dir, filter="data")

    model = inference.model_fn(str(model_dir))
    request = json.dumps({"subject": "Invoice charged twice", "body": "My card was charged twice this month."})
    data = inference.input_fn(request.encode("utf-8"), "application/json")
    body, content_type = inference.output_fn(inference.predict_fn(data, model), "application/json")

    local = predict_module.predict("Invoice charged twice", "My card was charged twice this month.")
    assert json.loads(body) == local
    assert content_type == "application/json"


def test_inference_turns_invalid_input_into_an_error_field():
    class FakePredictor:
        version = "fake-v1"

        def probabilities(self, text):
            return {"type": {"Request": 1.0}, "department": {"A": 1.0}}

    model = {"config": CONFIG, "predictor": FakePredictor()}
    assert "error" in inference.predict_fn({"subject": "x", "body": "   "}, model)
    assert "error" in inference.predict_fn(["not", "an", "object"], model)
    with pytest.raises(ValueError):
        inference.input_fn("{}", "text/plain")
