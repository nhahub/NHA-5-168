"""
Inference: predict(subject, body) -> document type, top departments, review flag, model version.
FR-12 (output), FR-13 (review flag), FR-14 (input checks), NFR-7 (same function locally, in FastAPI
and inside the SageMaker endpoint).

Two parts:
    - a Predictor turns one text into probabilities. It is the only part that changes when the
      model changes (baseline now; the from-scratch Transformer and DistilBERT later).
    - predict() holds the rules of the SRS and never changes.

The text is cleaned with the SAME functions used for training (preprocess.clean_text and
preprocess.build_joined_text), so the model sees text in the form it was trained on.

Use:
    from predict import predict
    result = predict("Charged twice", "Hello, I see two payments on my card this month.")
"""

import hashlib
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocess                          # noqa: E402  (clean_text, build_joined_text, load_config)

logger = logging.getLogger("predict")

TARGET_TYPE = "type"
TARGET_DEPARTMENT = "department"


# ====================================================================== 1. predictors
class BaselinePredictor:
    """
    The TF-IDF + Logistic Regression baselines (one saved pipeline per target).
    Loaded once; probabilities() is called for every request.
    """

    def __init__(self, models_dir, version):
        import joblib

        self.version = version
        self.pipelines = {}
        self.classes = {}
        hasher = hashlib.sha256()
        for target_name in [TARGET_TYPE, TARGET_DEPARTMENT]:
            pipeline_path = Path(models_dir) / target_name / "pipeline.joblib"
            if not pipeline_path.exists():
                raise FileNotFoundError(f"{pipeline_path} not found: run python src/train_baseline.py first.")
            with open(pipeline_path, "rb") as model_file:
                hasher.update(model_file.read())
            pipeline = joblib.load(pipeline_path)
            self.pipelines[target_name] = pipeline
            # class order comes from the model itself, never from the config
            class_list = []
            for class_name in pipeline.classes_:
                class_list.append(str(class_name))
            self.classes[target_name] = class_list
        self.fingerprint = hasher.hexdigest()[:12]   # short SHA-256 of both model files, for the logs

    def probabilities(self, text):
        """One text -> {target: {class name: probability}}."""
        result = {}
        for target_name, pipeline in self.pipelines.items():
            row = pipeline.predict_proba([text])[0]
            class_probabilities = {}
            for position in range(len(self.classes[target_name])):
                class_probabilities[self.classes[target_name][position]] = float(row[position])
            result[target_name] = class_probabilities
        return result


def load_predictor(config, project_root):
    """Build the predictor named in config inference.model (only "baseline" exists for now)."""
    model_settings = config["inference"]["model"]
    kind = model_settings["kind"]
    if kind == "baseline":
        models_dir = project_root / config["baseline"]["models_dir"]
        return BaselinePredictor(models_dir, model_settings["version"])
    raise ValueError(f"unknown inference.model.kind: {kind}")


# ====================================================================== 2. input
def validate_input(subject, body):
    """
    FR-14: body must be text with at least one non-space character; subject may be empty or None.
    Returns (subject, body) as strings. Raises ValueError with a clear message otherwise.
    """
    if not isinstance(body, str):
        raise ValueError("body must be text.")
    if body.strip() == "":
        raise ValueError("body is empty: send the text of the ticket.")
    if subject is None:
        subject = ""
    if not isinstance(subject, str):
        raise ValueError("subject must be text (or empty).")
    return subject, body


def build_model_text(subject, body, config):
    """Clean subject and body exactly as in training, then join them (FR-2)."""
    data_config = config["data"]
    cleaning = data_config["cleaning"]
    replace_newlines = cleaning["literal_newlines"] == "replace"
    normalize_spaces = cleaning["normalize_whitespace"]
    replace_breaks = cleaning.get("html_line_breaks", "keep") == "replace"

    clean_subject = preprocess.clean_text(subject, replace_newlines, normalize_spaces, replace_breaks)
    clean_body = preprocess.clean_text(body, replace_newlines, normalize_spaces, replace_breaks)
    if clean_body == "":
        raise ValueError("body is empty after cleaning: send the text of the ticket.")
    return preprocess.build_joined_text(clean_subject, clean_body, data_config["text_separator"])


# ====================================================================== 3. output
def sort_by_probability(class_probabilities):
    """[(class, probability), ...] from the highest probability to the lowest (ties: class name)."""
    pairs = []
    for class_name, probability in class_probabilities.items():
        pairs.append((class_name, probability))
    pairs.sort(key=lambda pair: (-pair[1], pair[0]))
    return pairs


def build_response(probabilities, top_k, review_threshold, version):
    """FR-12 and FR-13: the response of section 4.2 of the SRS."""
    type_ranking = sort_by_probability(probabilities[TARGET_TYPE])
    department_ranking = sort_by_probability(probabilities[TARGET_DEPARTMENT])

    departments = []
    for position in range(min(top_k, len(department_ranking))):
        name, probability = department_ranking[position]
        departments.append({"name": name, "confidence": round(probability, 4)})

    first_department_confidence = department_ranking[0][1]
    needs_review = first_department_confidence < review_threshold      # "below" the threshold (FR-13)

    return {
        "type": {"label": type_ranking[0][0], "confidence": round(type_ranking[0][1], 4)},
        "departments": departments,
        "needs_review": bool(needs_review),
        "model_version": version,
    }


# ====================================================================== 4. predict
_loaded = {"config": None, "predictor": None}


def get_default_predictor():
    """Load config.yaml and the model once, then reuse them for every request."""
    if _loaded["predictor"] is None:
        project_root = preprocess.find_project_root()
        config = preprocess.load_config(project_root / "config.yaml")
        _loaded["config"] = config
        _loaded["predictor"] = load_predictor(config, project_root)
        logger.info("model loaded: %s (sha256 %s)", _loaded["predictor"].version, _loaded["predictor"].fingerprint)
    return _loaded["config"], _loaded["predictor"]


def predict(subject, body, predictor=None, config=None):
    """
    Input : subject (text or None), body (text).
            predictor and config are optional (tests pass their own); by default they are
            loaded once from config.yaml.
    Output: {"type": {...}, "departments": [...], "needs_review": bool, "model_version": str}
    Raises ValueError for invalid input (the API turns it into status 400).
    """
    if predictor is None or config is None:
        default_config, default_predictor = get_default_predictor()
        if predictor is None:
            predictor = default_predictor
        if config is None:
            config = default_config

    subject, body = validate_input(subject, body)
    text = build_model_text(subject, body, config)
    probabilities = predictor.probabilities(text)
    inference_config = config["inference"]
    return build_response(probabilities, inference_config["top_k"], inference_config["review_threshold"],
                          predictor.version)


if __name__ == "__main__":
    example = predict("Charged twice for my subscription",
                      "Hello, I noticed two payments on my card this month for the same invoice.")
    print(json.dumps(example, indent=2))
