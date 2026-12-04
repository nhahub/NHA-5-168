"""
SageMaker entry point (scikit-learn container). It only connects SageMaker to predict():
no prediction logic lives here, so the cloud answers exactly like the laptop (NFR-7).

Inside model.tar.gz:
    type/pipeline.joblib, department/pipeline.joblib, config.yaml
    code/inference.py (this file), code/predict.py, code/preprocess.py, code/validation.py,
    code/requirements.txt

SageMaker calls, in order: model_fn once at cold start, then input_fn -> predict_fn -> output_fn
for every request.
"""

import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
import predict as predict_module          # noqa: E402
import preprocess                          # noqa: E402

JSON = "application/json"


def model_fn(model_dir):
    """Load config.yaml and the two pipelines once. Returns what predict_fn receives as `model`."""
    model_dir = Path(model_dir)
    config = preprocess.load_config(model_dir / "config.yaml")
    version = config["inference"]["model"]["version"]
    predictor = predict_module.BaselinePredictor(model_dir, version)
    print(f"model loaded: {version} (sha256 {predictor.fingerprint})", flush=True)
    return {"config": config, "predictor": predictor}


def input_fn(request_body, content_type):
    """The request of SRS section 4.1: {"subject": "...", "body": "..."}."""
    if content_type != JSON:
        raise ValueError(f"content type must be {JSON}, got {content_type}")
    if isinstance(request_body, bytes):
        request_body = request_body.decode("utf-8")
    return json.loads(request_body)


def predict_fn(data, model):
    """
    Calls predict(). Invalid input does not crash the endpoint: it returns {"error": ...},
    and the Lambda function turns that into status 400 (FR-14).
    """
    if not isinstance(data, dict):
        return {"error": "the request must be a JSON object with subject and body."}
    try:
        return predict_module.predict(data.get("subject"), data.get("body"),
                                      model["predictor"], model["config"])
    except ValueError as error:
        return {"error": str(error)}


def output_fn(prediction, accept):
    """The response of SRS section 4.2, as JSON."""
    return json.dumps(prediction), JSON
