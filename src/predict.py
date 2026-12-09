"""
Inference: predict(subject, body) -> document type, top departments, review flag, model version.
FR-12 (output), FR-13 (review flag), FR-14 (input checks), NFR-7 (same function locally, in FastAPI
and inside the SageMaker endpoint).

Two parts:
    - a Predictor turns one text into probabilities. It is the only part that changes when the
      model changes: BaselinePredictor (deployed), ScratchPredictor, DistilBertPredictor.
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
import validation                          # noqa: E402  (validate_input, FR-14)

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


def softmax_with_temperature(logits, temperature):
    """Probabilities from raw scores, divided by the calibration temperature T first."""
    import torch
    return torch.softmax(logits / temperature, dim=-1)


def file_fingerprint(paths):
    """Short SHA-256 of several files, for the logs."""
    hasher = hashlib.sha256()
    for path in paths:
        with open(path, "rb") as model_file:
            for block in iter(lambda: model_file.read(1 << 20), b""):
                hasher.update(block)
    return hasher.hexdigest()[:12]


class ScratchPredictor:
    """
    The Transformer built from scratch: own BPE tokenizer + one checkpoint per target, with the
    calibration temperature saved in the checkpoint (src/train_scratch.py --calibrate).
    """

    def __init__(self, models_dir, version):
        import torch
        import scratch_transformer
        from bpe_tokenizer import BPETokenizer

        models_dir = Path(models_dir)
        tokenizer_path = models_dir / "tokenizer.json"
        if not tokenizer_path.exists():
            raise FileNotFoundError(f"{tokenizer_path} not found: run python src/bpe_tokenizer.py first.")
        self.version = version
        self.tokenizer = BPETokenizer.load(tokenizer_path)
        self.models = {}
        self.classes = {}
        self.temperatures = {}
        paths = [tokenizer_path]
        for target_name in [TARGET_TYPE, TARGET_DEPARTMENT]:
            checkpoint_path = models_dir / target_name / "model.pt"
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"{checkpoint_path} not found: run python src/train_scratch.py first.")
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            settings = checkpoint["model_settings"]
            model = scratch_transformer.ScratchTransformerClassifier(
                vocab_size=checkpoint["vocab_size"], number_of_classes=len(checkpoint["classes"]),
                max_length=settings["max_length"], d_model=settings["d_model"], heads=settings["heads"],
                layers=settings["layers"], feed_forward=settings["feed_forward"], dropout=settings["dropout"])
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            self.models[target_name] = model
            self.classes[target_name] = list(checkpoint["classes"])
            self.temperatures[target_name] = float(checkpoint.get("temperature", 1.0))
            paths.append(checkpoint_path)
        self.fingerprint = file_fingerprint(paths)

    def probabilities(self, text):
        import torch
        import scratch_transformer

        ids = self.tokenizer.encode(text)
        result = {}
        with torch.no_grad():
            for target_name, model in self.models.items():
                batch = scratch_transformer.pad_batch([ids], model.max_length)   # cut at max_length (FR-14)
                row = softmax_with_temperature(model(batch), self.temperatures[target_name])[0]
                class_probabilities = {}
                for position in range(len(self.classes[target_name])):
                    class_probabilities[self.classes[target_name][position]] = float(row[position])
                result[target_name] = class_probabilities
        return result


class DistilBertPredictor:
    """Fine-tuned DistilBERT, one folder per target (Hugging Face files + meta.json with classes and T)."""

    def __init__(self, models_dir, version):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        models_dir = Path(models_dir)
        self.version = version
        self.models = {}
        self.tokenizers = {}
        self.meta = {}
        paths = []
        for target_name in [TARGET_TYPE, TARGET_DEPARTMENT]:
            folder = models_dir / target_name
            if not (folder / "meta.json").exists():
                raise FileNotFoundError(f"{folder / 'meta.json'} not found: copy the DistilBERT models from Drive.")
            with open(folder / "meta.json", encoding="utf-8") as meta_file:
                self.meta[target_name] = json.load(meta_file)
            model = AutoModelForSequenceClassification.from_pretrained(folder)
            model.eval()
            self.models[target_name] = model
            self.tokenizers[target_name] = AutoTokenizer.from_pretrained(folder)
            paths.append(folder / "meta.json")
        self.fingerprint = file_fingerprint(paths)

    def probabilities(self, text):
        import torch

        result = {}
        with torch.no_grad():
            for target_name, model in self.models.items():
                meta = self.meta[target_name]
                # truncation keeps [CLS] ... [SEP]: a long text is cut, not rejected (FR-14)
                encoded = self.tokenizers[target_name](text, truncation=True, max_length=meta["max_length"],
                                                       return_tensors="pt")
                logits = model(**encoded).logits
                row = softmax_with_temperature(logits, meta["temperature"])[0]
                class_probabilities = {}
                for position in range(len(meta["classes"])):
                    class_probabilities[meta["classes"][position]] = float(row[position])
                result[target_name] = class_probabilities
        return result


def build_predictor(config, project_root, kind, version):
    """A predictor of the given kind: baseline | scratch_transformer | distilbert."""
    if kind == "baseline":
        return BaselinePredictor(project_root / config["baseline"]["models_dir"], version)
    if kind == "scratch_transformer":
        return ScratchPredictor(project_root / config["scratch_transformer"]["models_dir"], version)
    if kind == "distilbert":
        return DistilBertPredictor(project_root / config["transformer"]["models_dir"], version)
    raise ValueError(f"unknown model kind: {kind}")


def load_predictor(config, project_root):
    """Build the predictor named in config inference.model (the deployed one)."""
    model_settings = config["inference"]["model"]
    return build_predictor(config, project_root, model_settings["kind"], model_settings["version"])


# ====================================================================== 2. input
validate_input = validation.validate_input     # FR-14 rules live in src/validation.py (shared with Lambda)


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
