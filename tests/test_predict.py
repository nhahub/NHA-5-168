"""
Tests for src/predict.py (NFR-10). The rule tests use a fake predictor and run in a second.
The last two tests (AT-1, AT-2) use the real saved baseline and are skipped if it is missing.
Run from the project root:  pytest tests/test_predict.py
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import predict as predict_module  # noqa: E402
import preprocess  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG = preprocess.load_config(PROJECT_ROOT / "config.yaml")


class FakePredictor:
    """Returns fixed probabilities and remembers the text it received."""

    def __init__(self, type_probabilities, department_probabilities):
        self.version = "fake-v1"
        self.fingerprint = "000000000000"
        self.type_probabilities = type_probabilities
        self.department_probabilities = department_probabilities
        self.received_texts = []

    def probabilities(self, text):
        self.received_texts.append(text)
        return {"type": dict(self.type_probabilities), "department": dict(self.department_probabilities)}


def confident_predictor():
    return FakePredictor(
        {"Incident": 0.1, "Request": 0.7, "Problem": 0.15, "Change": 0.05},
        {"Billing and Payments": 0.6, "Customer Service": 0.25, "General Inquiry": 0.1, "IT Support": 0.05},
    )


# ------------------------------------------------------------------ 1. response shape (FR-12)
def test_response_has_type_top3_flag_and_version():
    result = predict_module.predict("Charged twice", "Two payments this month.", confident_predictor(), CONFIG)
    assert result["type"] == {"label": "Request", "confidence": 0.7}
    names = [department["name"] for department in result["departments"]]
    assert names == ["Billing and Payments", "Customer Service", "General Inquiry"]
    confidences = [department["confidence"] for department in result["departments"]]
    assert confidences == sorted(confidences, reverse=True)
    assert result["model_version"] == "fake-v1"


# ------------------------------------------------------------------ 2. review flag (FR-13)
def test_review_flag_false_when_first_department_reaches_threshold():
    result = predict_module.predict("", "Two payments this month.", confident_predictor(), CONFIG)
    assert result["needs_review"] is False


def test_review_flag_true_below_threshold_and_false_exactly_at_it():
    threshold = CONFIG["inference"]["review_threshold"]
    below = FakePredictor({"Request": 1.0}, {"A": threshold - 0.01, "B": 0.3, "C": 0.2})
    exactly = FakePredictor({"Request": 1.0}, {"A": threshold, "B": 0.3, "C": 0.2})
    assert predict_module.predict("", "some text", below, CONFIG)["needs_review"] is True
    assert predict_module.predict("", "some text", exactly, CONFIG)["needs_review"] is False


# ------------------------------------------------------------------ 3. input checks (FR-14)
@pytest.mark.parametrize("body", ["", "   ", "\n\t"])
def test_empty_body_is_rejected(body):
    with pytest.raises(ValueError, match="empty"):
        predict_module.predict("subject", body, confident_predictor(), CONFIG)


@pytest.mark.parametrize("body", [None, 123, ["text"]])
def test_non_text_body_is_rejected(body):
    with pytest.raises(ValueError, match="text"):
        predict_module.predict("subject", body, confident_predictor(), CONFIG)


def test_body_that_is_only_html_breaks_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        predict_module.predict("subject", "<br><br/>", confident_predictor(), CONFIG)


def test_missing_subject_gives_the_body_alone():
    predictor = confident_predictor()
    predict_module.predict(None, "Two payments this month.", predictor, CONFIG)
    assert predictor.received_texts == ["Two payments this month."]


# ------------------------------------------------------------------ 4. same cleaning as training
def test_text_is_cleaned_and_joined_like_in_training():
    predictor = confident_predictor()
    predict_module.predict("Charged   twice", "Hello,\\n\\nI see<br>two payments.  Call <tel_num>.", predictor, CONFIG)
    assert predictor.received_texts == ["Charged twice. Hello, I see two payments. Call <tel_num>."]


# ------------------------------------------------------------------ 5. real baseline (AT-1, AT-2)
MODELS_DIR = PROJECT_ROOT / CONFIG["baseline"]["models_dir"]
needs_models = pytest.mark.skipif(not (MODELS_DIR / "department" / "pipeline.joblib").exists(),
                                  reason="baseline models not trained on this machine")


@needs_models
def test_at1_clear_billing_email_has_billing_in_top3():
    result = predict_module.predict(
        "Invoice charged twice",
        "Hello, my credit card was charged twice for the same invoice this month. "
        "Please refund the duplicate payment and send a corrected bill.",
    )
    names = [department["name"] for department in result["departments"]]
    assert "Billing and Payments" in names


@needs_models
def test_at2_vague_text_needs_review():
    result = predict_module.predict("", "hello, I need help")
    assert result["needs_review"] is True


# ------------------------------------------------------------------ the other predictors (tiny models, no files needed)
def test_unknown_model_kind_is_refused():
    with pytest.raises(ValueError):
        predict_module.build_predictor(CONFIG, PROJECT_ROOT, "lstm", "x")


def test_scratch_predictor_reads_classes_and_temperature_from_the_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    import scratch_transformer
    from bpe_tokenizer import BPETokenizer

    tokenizer = BPETokenizer.train(["the invoice was charged twice", "the server is down again"], 60,
                                   ["[PAD]", "[UNK]", "[CLS]", "[SEP]"], ["<name>"])
    tokenizer.save(tmp_path / "tokenizer.json")
    settings = {"max_length": 16, "d_model": 8, "heads": 2, "layers": 1, "feed_forward": 16, "dropout": 0.0}
    targets = {"type": ["Incident", "Request", "Problem", "Change"],
               "department": ["Billing and Payments", "Technical Support"]}
    for target_name, classes in targets.items():
        torch.manual_seed(0)
        model = scratch_transformer.ScratchTransformerClassifier(len(tokenizer.vocab), len(classes), **settings)
        (tmp_path / target_name).mkdir()
        torch.save({"model_settings": settings, "vocab_size": len(tokenizer.vocab), "classes": classes,
                    "temperature": 2.0, "state_dict": model.state_dict()}, tmp_path / target_name / "model.pt")

    predictor = predict_module.ScratchPredictor(tmp_path, "scratch-test")
    probabilities = predictor.probabilities("invoice charged twice " * 40)   # longer than max_length: cut, not refused
    assert list(probabilities["department"]) == targets["department"]
    assert sum(probabilities["type"].values()) == pytest.approx(1.0)
    assert predictor.temperatures["type"] == 2.0
    result = predict_module.predict("Invoice", "charged twice", predictor=predictor, config=CONFIG)
    assert result["model_version"] == "scratch-test"
    assert len(result["departments"]) == 2
