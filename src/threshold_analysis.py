"""
Threshold analysis for needs_review (SRS BR-7, DEC-5), on VALIDATION, for the three selected models.

needs_review = the confidence of the first department is below a threshold t. Then a person checks the
ticket; above t the ticket is routed automatically. For every t (config evaluation.threshold_analysis):

    review_share      share of tickets sent to a person            (the cost: people's time)
    auto_share        share routed automatically                    (1 - review_share)
    auto_accuracy     accuracy of the automatically routed tickets  (the quality of what is not checked)
    errors_passed     wrong AND routed automatically, as a share of ALL tickets (the risk)
    errors_caught     share of all the model's mistakes that go to a person

The decision (DEC-5, 2026-12-07): there is no real client to give a review capacity or an accuracy target,
so the report shows this trade-off and keeps t = 0.5 as the working value. The test set is NOT used: the
threshold must be chosen before the test, or the test result would be tuned on the test.

Every model uses its CALIBRATED probabilities (temperature for the two Transformers), the same as in
production. A model that is not on this machine is skipped with a warning.

Run from the project root:
    python src/threshold_analysis.py
Writes reports/threshold_analysis_<target>.csv and reports/figures/threshold_<target>.png
"""

import argparse
import logging
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocess                          # noqa: E402
import train_baseline as tb                # noqa: E402

logger = logging.getLogger("threshold_analysis")
MODEL_NAMES = ["baseline", "scratch_transformer", "distilbert"]
COLORS = {"baseline": "#4C72B0", "scratch_transformer": "#DD8452", "distilbert": "#55A868"}


# ====================================================================== 1. the numbers for one threshold
def thresholds_from_config(config):
    settings = config["evaluation"]["threshold_analysis"]
    values = []
    value = settings["start"]
    while value <= settings["stop"] + 1e-9:
        values.append(round(value, 4))
        value = value + settings["step"]
    return values


def threshold_row(confidences, correct, threshold):
    """
    confidences: the highest probability of each ticket; correct: True where the first class is right.
    Returns the trade-off numbers for one threshold.
    """
    total = len(confidences)
    reviewed = 0
    auto = 0
    auto_correct = 0
    errors = 0
    errors_passed = 0
    for position in range(total):
        if not correct[position]:
            errors = errors + 1
        if confidences[position] < threshold:
            reviewed = reviewed + 1
        else:
            auto = auto + 1
            if correct[position]:
                auto_correct = auto_correct + 1
            else:
                errors_passed = errors_passed + 1
    return {
        "threshold": threshold,
        "review_share": reviewed / total,
        "auto_share": auto / total,
        "auto_accuracy": auto_correct / auto if auto > 0 else float("nan"),
        "errors_passed": errors_passed / total,
        "errors_caught": (errors - errors_passed) / errors if errors > 0 else float("nan"),
    }


def tradeoff_table(probabilities, true_labels, classes, thresholds):
    confidences = []
    correct = []
    for position in range(len(true_labels)):
        best_column = int(np.argmax(probabilities[position]))
        confidences.append(float(probabilities[position][best_column]))
        correct.append(classes[best_column] == true_labels[position])
    rows = []
    for threshold in thresholds:
        rows.append(threshold_row(confidences, correct, threshold))
    return pd.DataFrame(rows)


# ====================================================================== 2. calibrated probabilities per model
def baseline_probabilities(config, project_root, target_name, texts):
    folder = project_root / config["baseline"]["models_dir"] / target_name
    pipeline = joblib.load(folder / "pipeline.joblib")
    _, classes = tb.target_setup(config, target_name)
    return tb.probabilities_in_class_order(pipeline, texts, classes), classes


def scratch_probabilities(config, project_root, target_name, texts):
    import train_scratch as ts
    from bpe_tokenizer import BPETokenizer

    scratch = config["scratch_transformer"]
    models_root = project_root / scratch["models_dir"]
    model, checkpoint = ts.load_checkpoint(models_root / target_name / "model.pt")
    tokenizer = BPETokenizer.load(models_root / scratch["tokenizer"]["file"])
    ids, _ = ts.encode_texts(tokenizer, texts, scratch["model"]["max_length"])
    probabilities = ts.predict_probabilities(model, ids, scratch["training"]["eval_batch_size"],
                                             checkpoint.get("temperature", 1.0))
    return probabilities, checkpoint["classes"]


def distilbert_probabilities(config, project_root, target_name, texts):
    import torch
    import train_scratch as ts
    import train_transformer as tt

    folder = project_root / config["transformer"]["models_dir"] / target_name
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, meta = tt.load_selected(folder, device)
    ids, _ = tt.encode_texts(tokenizer, texts, meta["max_length"])
    logits = tt.predict_logits(model, ids, config["transformer"]["eval_batch_size"], tokenizer.pad_token_id, device)
    return ts.softmax_with_temperature(logits, meta["temperature"]), meta["classes"]


LOADERS = {"baseline": baseline_probabilities, "scratch_transformer": scratch_probabilities,
           "distilbert": distilbert_probabilities}


# ====================================================================== 3. figure
def save_figure(tables, target_name, working_threshold, path):
    """Left: auto accuracy vs review share (the trade-off). Right: both against the threshold."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 5))
    for model_name, table in tables.items():
        color = COLORS[model_name]
        left.plot(table["review_share"] * 100, table["auto_accuracy"] * 100, marker="o", markersize=3,
                  color=color, label=model_name)
        at_working = table[np.isclose(table["threshold"], working_threshold)]
        if len(at_working) == 1:
            left.scatter(at_working["review_share"] * 100, at_working["auto_accuracy"] * 100, s=90,
                         color=color, edgecolor="black", zorder=5)
        right.plot(table["threshold"], table["review_share"] * 100, color=color, linestyle="--")
        right.plot(table["threshold"], table["auto_accuracy"] * 100, color=color, label=model_name)
    left.set_xlabel("tickets sent to a person (%)")
    left.set_ylabel("accuracy of the automatically routed tickets (%)")
    left.set_title(f"{target_name}: the trade-off (big dot = t {working_threshold})")
    left.legend()
    right.axvline(working_threshold, color="gray", linestyle=":")
    right.set_xlabel("threshold t")
    right.set_ylabel("%")
    right.set_title("solid = auto accuracy, dashed = review share")
    right.legend()
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=110)
    plt.close(figure)


# ====================================================================== main
def main():
    parser = argparse.ArgumentParser(description="needs_review threshold analysis on validation.")
    parser.add_argument("--config", default=str(preprocess.find_project_root() / "config.yaml"))
    parser.add_argument("--targets", nargs="+", default=["department", "type"])
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    plt.switch_backend("Agg")
    project_root = preprocess.find_project_root()
    config = preprocess.load_config(arguments.config)
    thresholds = thresholds_from_config(config)
    working = config["inference"]["review_threshold"]
    validation = tb.load_split(config, project_root, "validation")
    texts = list(validation["text"])
    reports = project_root / "reports"

    for target_name in arguments.targets:
        label_column, _ = tb.target_setup(config, target_name)
        true_labels = list(validation[label_column])
        tables = {}
        for model_name in MODEL_NAMES:
            try:
                probabilities, classes = LOADERS[model_name](config, project_root, target_name, texts)
            except (FileNotFoundError, ImportError, OSError) as error:
                logger.warning("skip %s / %s: %s", model_name, target_name, error)
                continue
            table = tradeoff_table(probabilities, true_labels, classes, thresholds)
            table.insert(0, "model", model_name)
            tables[model_name] = table
            row = table[np.isclose(table["threshold"], working)].iloc[0]
            logger.info("%-10s %-20s t=%.2f: review %.1f%% | auto accuracy %.1f%% | errors passed %.1f%% of all | "
                        "errors caught %.1f%%", target_name, model_name, working, row["review_share"] * 100,
                        row["auto_accuracy"] * 100, row["errors_passed"] * 100, row["errors_caught"] * 100)
        if not tables:
            continue
        combined = pd.concat(list(tables.values()), ignore_index=True)
        csv_path = reports / f"threshold_analysis_{target_name}.csv"
        combined.round(4).to_csv(csv_path, index=False)
        save_figure(tables, target_name, working, reports / "figures" / f"threshold_{target_name}.png")
        logger.info("written: %s and reports/figures/threshold_%s.png", csv_path, target_name)


if __name__ == "__main__":
    main()
