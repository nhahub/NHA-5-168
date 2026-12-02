"""
TF-IDF baselines for document type and department (SRS FR-5, FR-8, FR-9; DEC-1, DEC-8, DEC-9).

Grid (all settings from config.yaml):
    target       : type, department                      (DEC-1)
    model        : logistic_regression, linear_svm (+ calibration for probabilities)
    class_weight : None, "balanced"                       (DEC-8, DEC-9)
    C            : 0.1, 1, 10
Every run is fitted on TRAIN and scored on VALIDATION, and logged to MLflow with its
parameters, metrics, per-class table, confusion matrix, reliability diagram and data checksums.
Only the best run per target also logs the model (run "<target>_best_analysis"). The best run per target (highest validation macro F1, then lowest ECE) gets
slice analysis and a learning curve, and is saved to models/baseline/<target>/.

The TEST set is NOT used here. It is scored once, at the end, with:
    python src/train_baseline.py --evaluate-test

Run from the project root:
    python src/train_baseline.py
"""

import argparse
import json
import logging
import random
import sys
import tempfile
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate                            # noqa: E402
import preprocess                          # noqa: E402

logger = logging.getLogger("train_baseline")
TARGET_NAMES = ["type", "department"]


# ====================================================================== data
def load_split(config, project_root, split_name):
    """Read one split file written by preprocess.py."""
    output = config["data"]["output"]
    path = project_root / config["data"]["processed_dir"] / output["files"][split_name]
    return pd.read_parquet(path)


def load_checksums(config, project_root):
    """The SHA-256 of every split, so each MLflow run records the exact data it used (FR-9)."""
    path = project_root / config["data"]["processed_dir"] / config["data"]["output"]["summary_file"]
    with open(path, encoding="utf-8") as summary_file:
        summary = json.load(summary_file)
    checksums = {}
    for split_name in summary["files"]:
        checksums[f"data_sha256_{split_name}"] = summary["files"][split_name]["sha256"]
    return checksums


def target_setup(config, target_name):
    """(label column, list of classes) for a target name."""
    data_config = config["data"]
    if target_name == "type":
        return data_config["targets"]["type"], data_config["types"]
    return data_config["targets"]["department"], data_config["departments"]


# ====================================================================== models
def family_folds(family_ids, fold_count):
    """
    Folds for the SVM calibration built by paraphrase family (GroupKFold), so a ticket and its
    sister are never one in the fitting part and one in the calibration part (same idea as DEC-13).
    """
    dummy_features = np.zeros((len(family_ids), 1))
    return list(GroupKFold(n_splits=fold_count).split(dummy_features, groups=family_ids))


def build_pipeline(config, model_name, C, class_weight, family_ids):
    """TF-IDF (baseline settings) + the chosen classifier, as one sklearn Pipeline."""
    baseline_config = config["baseline"]
    seed = config["project"]["random_seed"]
    if model_name == "logistic_regression":
        classifier = LogisticRegression(C=C, class_weight=class_weight,
                                        max_iter=baseline_config["logistic_regression"]["max_iter"],
                                        random_state=seed)
    elif model_name == "linear_svm":
        calibration = baseline_config["linear_svm"]["calibration"]
        svm = LinearSVC(C=C, class_weight=class_weight, random_state=seed)
        classifier = CalibratedClassifierCV(svm, method=calibration["method"],
                                            cv=family_folds(family_ids, calibration["cv"]))
    else:
        raise ValueError(f"unknown model: {model_name}")
    return Pipeline([("tfidf", preprocess.make_vectorizer(baseline_config["tfidf"])),
                     ("classifier", classifier)])


def probabilities_in_class_order(pipeline, texts, classes):
    """predict_proba with the columns re-ordered to follow `classes` (sklearn sorts them)."""
    raw_probabilities = pipeline.predict_proba(texts)
    model_classes = list(pipeline.classes_)
    ordered = np.zeros((len(texts), len(classes)))
    for column, class_name in enumerate(classes):
        ordered[:, column] = raw_probabilities[:, model_classes.index(class_name)]
    return ordered


# ====================================================================== plots
def save_confusion_plot(confusion, title, path):
    """Heatmap of the confusion matrix, each row shown as percent of the real class."""
    row_totals = confusion.sum(axis=1).replace(0, 1)
    percent = confusion.div(row_totals, axis=0) * 100
    size = len(confusion)
    figure, axis = plt.subplots(figsize=(1.0 * size + 3, 0.8 * size + 2))
    image = axis.imshow(percent.values, cmap="Blues", vmin=0, vmax=100)
    figure.colorbar(image, ax=axis, label="% of the real class")
    axis.set_xticks(range(size))
    axis.set_yticks(range(size))
    axis.set_xticklabels(confusion.columns, rotation=45, ha="right")
    axis.set_yticklabels(confusion.index)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Real")
    for row in range(size):
        for column in range(size):
            value = percent.values[row][column]
            axis.text(column, row, f"{value:.0f}", ha="center", va="center", fontsize=8,
                      color="white" if value > 50 else "black")
    axis.set_title(title)
    plt.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def save_reliability_plot(reliability, ece, title, path):
    """Reliability diagram: accuracy vs confidence per bin; the diagonal = honest confidence."""
    figure, axis = plt.subplots(figsize=(6, 5))
    used = reliability[reliability["tickets"] > 0]
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="perfect calibration")
    axis.plot(used["mean_confidence"], used["accuracy"], marker="o", color="#4C72B0", label="model")
    axis.set_xlabel("Confidence (highest probability)")
    axis.set_ylabel("Accuracy in the bin")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_title(f"{title}\nECE = {ece:.3f}")
    axis.legend()
    plt.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


# ====================================================================== one run
# sklearn's own calibration classes are not on the skops default safe list; they are safe to load.
SKOPS_TRUSTED_TYPES = ["sklearn.calibration._CalibratedClassifier", "sklearn.calibration._SigmoidCalibration"]


def log_model(pipeline):
    """Log the fitted pipeline to MLflow (skops format, with sklearn's calibration classes trusted)."""
    mlflow.sklearn.log_model(pipeline, name="model", skops_trusted_types=SKOPS_TRUSTED_TYPES)


def log_tables_and_plots(run_title, scores, confusion, reliability, ece):
    """Per-class table, confusion matrix and reliability diagram as MLflow artifacts."""
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        scores.to_csv(folder / "per_class_scores.csv", index=False)
        confusion.to_csv(folder / "confusion_matrix.csv")
        reliability.to_csv(folder / "reliability.csv", index=False)
        save_confusion_plot(confusion, run_title, folder / "confusion_matrix.png")
        save_reliability_plot(reliability, ece, run_title, folder / "reliability.png")
        mlflow.log_artifacts(str(folder))


def run_one(config, train, validation, target_name, model_name, C, class_weight, checksums):
    """Fit one configuration on train, score it on validation, log everything to MLflow."""
    label_column, classes = target_setup(config, target_name)
    k = config["evaluation"]["top_k"]
    bins = config["evaluation"]["calibration_bins"]
    weight_name = "balanced" if class_weight == "balanced" else "none"
    run_title = f"{target_name} | {model_name} | weights={weight_name} | C={C}"

    pipeline = build_pipeline(config, model_name, C, class_weight, list(train["family_id"]))
    pipeline.fit(list(train["text"]), list(train[label_column]))
    probabilities = probabilities_in_class_order(pipeline, list(validation["text"]), classes)
    metrics, scores, confusion, reliability, _ = evaluate.evaluate_predictions(
        list(validation[label_column]), probabilities, classes, k, bins)

    with mlflow.start_run(run_name=run_title.replace(" | ", "_").replace("=", "-")):
        mlflow.set_tags({"stage": "grid", "target": target_name, "model": model_name})
        mlflow.log_params({"target": target_name, "model": model_name, "C": C,
                           "class_weight": weight_name, **config["baseline"]["tfidf"], **checksums})
        mlflow.log_metrics({f"val_{name}": value for name, value in metrics.items()})
        log_tables_and_plots(run_title, scores, confusion, reliability, metrics["ece"])
        # The model itself is logged only for the best run of each target (see train_all):
        # saving all 24 models took ~50 s each and they are never used.
        run_id = mlflow.active_run().info.run_id

    logger.info("%-60s macro_f1 %.3f  acc %.3f  top%d %.3f  ece %.3f",
                run_title, metrics["macro_f1"], metrics["accuracy"], k, metrics[f"top{k}_accuracy"],
                metrics["ece"])
    return {"target": target_name, "model": model_name, "C": C, "class_weight": weight_name,
            "run_id": run_id, **metrics}, pipeline


# ====================================================================== after the grid
def validation_slices(config, validation, predictions, label_column, classes):
    """Macro F1 by subject present/missing, body short/long, and generator version (DEC-7)."""
    short_limit = config["evaluation"]["slices"]["body_short_words"]
    subject_missing = []
    body_short = []
    for position in range(len(validation)):
        subject_missing.append(validation.at[position, "subject"] == "")
        body_short.append(len(validation.at[position, "body"].split()) < short_limit)
    masks = {
        "subject present": [not value for value in subject_missing],
        "subject missing": subject_missing,
        f"body < {short_limit} words": body_short,
        f"body >= {short_limit} words": [not value for value in body_short],
        f"subject missing AND body < {short_limit} words":
            [subject_missing[i] and body_short[i] for i in range(len(validation))],
    }
    for version in sorted(validation["version"].unique()):
        masks[f"version {version}"] = list(validation["version"] == version)
    return evaluate.slice_scores(list(validation[label_column]), predictions, classes, masks)


def learning_curve(config, train, validation, target_name, model_name, C, class_weight):
    """Validation macro F1 when training on 25/50/75/100% of the train FAMILIES (seeded)."""
    label_column, classes = target_setup(config, target_name)
    families = sorted(train["family_id"].unique())
    random.Random(config["project"]["random_seed"]).shuffle(families)
    rows = []
    for share in config["evaluation"]["learning_curve_shares"]:
        chosen = set()
        tickets = 0
        for family_id in families:
            if tickets >= share * len(train):
                break
            chosen.add(family_id)
            tickets = tickets + int((train["family_id"] == family_id).sum())
        subset = train[train["family_id"].isin(chosen)].reset_index(drop=True)
        pipeline = build_pipeline(config, model_name, C, class_weight, list(subset["family_id"]))
        pipeline.fit(list(subset["text"]), list(subset[label_column]))
        probabilities = probabilities_in_class_order(pipeline, list(validation["text"]), classes)
        metrics, _, _, _, _ = evaluate.evaluate_predictions(list(validation[label_column]), probabilities,
                                                            classes, config["evaluation"]["top_k"])
        rows.append({"train_share": share, "train_tickets": len(subset), "val_macro_f1": metrics["macro_f1"],
                     "val_accuracy": metrics["accuracy"]})
        logger.info("learning curve %-10s share %.2f (%5d tickets): macro_f1 %.3f",
                    target_name, share, len(subset), metrics["macro_f1"])
    return pd.DataFrame(rows)


# ====================================================================== selection and oversampling
def choose_model(config, results_table, target_name):
    """
    The model kept for a target: the one written in config baseline.selected (a team decision,
    e.g. better calibration), or, if the target is not there, the highest validation macro F1
    (ties: lowest ECE). Returns the grid row plus a "selection" note.
    """
    target_rows = results_table[results_table["target"] == target_name]
    selected = config["baseline"].get("selected", {}).get(target_name)
    if selected is None:
        best = target_rows.sort_values(["macro_f1", "ece"], ascending=[False, True]).iloc[0].copy()
        best["selection"] = "best validation macro F1"
        return best
    weight_name = "balanced" if selected["class_weight"] == "balanced" else "none"
    match = target_rows[(target_rows["model"] == selected["model"])
                        & (target_rows["class_weight"] == weight_name)
                        & (target_rows["C"] == float(selected["C"]))]
    if len(match) != 1:
        raise ValueError(f"config baseline.selected.{target_name} does not match one grid run: {selected}")
    best = match.iloc[0].copy()
    best["selection"] = "config baseline.selected"
    return best


def oversample_train(train, label_column, random_seed):
    """
    Random oversampling (DEC-9): repeat tickets of every class (drawn with the seed) until each
    class has as many tickets as the largest one. Train only; validation and test are untouched.
    Whole families are not needed here: copies stay inside train, so no leakage.
    """
    random_generator = random.Random(random_seed)
    counts = train[label_column].value_counts()
    largest = int(counts.max())
    pieces = [train]
    for class_name in counts.index:
        class_rows = list(train.index[train[label_column] == class_name])
        missing = largest - len(class_rows)
        extra_rows = []
        for _ in range(missing):
            extra_rows.append(random_generator.choice(class_rows))
        if len(extra_rows) > 0:
            pieces.append(train.loc[extra_rows])
    return pd.concat(pieces).reset_index(drop=True)


def oversampling_experiment(config, train, validation, checksums):
    """One run that closes DEC-9: oversampled train, no class weights, scored on validation."""
    settings = config["baseline"].get("oversampling_experiment")
    if settings is None:
        return None
    target_name = settings["target"]
    label_column, classes = target_setup(config, target_name)
    k = config["evaluation"]["top_k"]
    bins = config["evaluation"]["calibration_bins"]
    oversampled = oversample_train(train, label_column, config["project"]["random_seed"])
    pipeline = build_pipeline(config, settings["model"], float(settings["C"]), settings["class_weight"],
                              list(oversampled["family_id"]))
    pipeline.fit(list(oversampled["text"]), list(oversampled[label_column]))
    probabilities = probabilities_in_class_order(pipeline, list(validation["text"]), classes)
    metrics, scores, confusion, reliability, _ = evaluate.evaluate_predictions(
        list(validation[label_column]), probabilities, classes, k, bins)
    run_title = f"{target_name} | {settings['model']} | oversampled | C={settings['C']}"
    with mlflow.start_run(run_name=f"{target_name}_oversampling"):
        mlflow.set_tags({"stage": "oversampling", "target": target_name})
        mlflow.log_params({"target": target_name, "model": settings["model"], "C": float(settings["C"]),
                           "class_weight": "none", "oversampling": "random to largest class",
                           "train_rows_after": len(oversampled), **checksums})
        mlflow.log_metrics({f"val_{name}": value for name, value in metrics.items()})
        log_tables_and_plots(run_title, scores, confusion, reliability, metrics["ece"])
    logger.info("OVERSAMPLING %s: train %d -> %d rows | macro_f1 %.3f acc %.3f ece %.3f",
                target_name, len(train), len(oversampled), metrics["macro_f1"], metrics["accuracy"], metrics["ece"])
    return metrics


# ====================================================================== main flows
def setup_mlflow(config, project_root):
    """Local MLflow (DEC-6): sqlite file + artifact folder in the project root."""
    mlflow_config = config["mlflow"]
    tracking_uri = mlflow_config["tracking_uri"]
    if tracking_uri.startswith("sqlite:///") and not tracking_uri.startswith("sqlite:////"):
        tracking_uri = "sqlite:///" + str(project_root / tracking_uri[len("sqlite:///"):])
    mlflow.set_tracking_uri(tracking_uri)
    name = mlflow_config["experiment_name"]
    if mlflow.get_experiment_by_name(name) is None:
        artifact_folder = (project_root / mlflow_config["artifact_location"]).resolve()
        mlflow.create_experiment(name, artifact_location=artifact_folder.as_uri())
    mlflow.set_experiment(name)


def train_all(config, project_root):
    train = load_split(config, project_root, "train")
    validation = load_split(config, project_root, "validation")
    checksums = load_checksums(config, project_root)
    k = config["evaluation"]["top_k"]
    logger.info("train %d tickets, validation %d tickets", len(train), len(validation))

    # Reference baselines on validation (EDA section 10, built from the train shares)
    for target_name in TARGET_NAMES:
        label_column, classes = target_setup(config, target_name)
        references = evaluate.reference_baselines(list(train[label_column]), list(validation[label_column]),
                                                  classes, k)
        logger.info("reference baselines %-10s %s", target_name,
                    {name: round(value, 3) for name, value in references.items()})
        with mlflow.start_run(run_name=f"{target_name}_reference_baselines"):
            mlflow.set_tags({"stage": "reference", "target": target_name})
            mlflow.log_params(checksums)
            mlflow.log_metrics({f"val_{name}": value for name, value in references.items()})

    # The grid
    results = []
    for target_name in TARGET_NAMES:
        for model_name in ["logistic_regression", "linear_svm"]:
            for class_weight in config["baseline"][model_name]["class_weight_options"]:
                for C in config["baseline"]["C_values"]:
                    row, _ = run_one(config, train, validation, target_name, model_name, C,
                                     class_weight, checksums)
                    results.append(row)
    results_table = pd.DataFrame(results)

    # DEC-9: one oversampling run
    oversampling_experiment(config, train, validation, checksums)

    # Selected model per target, then slices, learning curve and saved model
    models_root = project_root / config["baseline"]["models_dir"]
    for target_name in TARGET_NAMES:
        label_column, classes = target_setup(config, target_name)
        best = choose_model(config, results_table, target_name)
        class_weight = "balanced" if best["class_weight"] == "balanced" else None
        logger.info("SELECTED %-10s %s weights=%s C=%s macro_f1 %.3f ece %.3f (%s)", target_name, best["model"],
                    best["class_weight"], best["C"], best["macro_f1"], best["ece"], best["selection"])

        pipeline = build_pipeline(config, best["model"], float(best["C"]), class_weight,
                                  list(train["family_id"]))
        pipeline.fit(list(train["text"]), list(train[label_column]))
        probabilities = probabilities_in_class_order(pipeline, list(validation["text"]), classes)
        _, _, _, _, predictions = evaluate.evaluate_predictions(list(validation[label_column]), probabilities,
                                                                classes, k)
        slices = validation_slices(config, validation, predictions, label_column, classes)
        curve = learning_curve(config, train, validation, target_name, best["model"], float(best["C"]),
                               class_weight)

        target_folder = models_root / target_name
        target_folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, target_folder / "pipeline.joblib")
        with open(target_folder / "best_config.json", "w", encoding="utf-8") as config_file:
            json.dump({"model": best["model"], "C": float(best["C"]), "class_weight": best["class_weight"],
                       "selection": best["selection"],
                       "classes": classes, "label_column": label_column, "grid_run_id": best["run_id"],
                       **checksums}, config_file, indent=2)
        slices.to_csv(target_folder / "validation_slices.csv", index=False)
        curve.to_csv(target_folder / "learning_curve.csv", index=False)

        with mlflow.start_run(run_name=f"{target_name}_best_analysis"):
            mlflow.set_tags({"stage": "best", "target": target_name, "grid_run_id": best["run_id"],
                             "selection": best["selection"]})
            mlflow.log_params({"target": target_name, "model": best["model"], "C": float(best["C"]),
                               "class_weight": best["class_weight"], **checksums})
            mlflow.log_metrics({f"val_{name}": float(best[name])
                                for name in ["macro_f1", "accuracy", f"top{k}_accuracy", "ece"]})
            mlflow.log_artifact(str(target_folder / "validation_slices.csv"))
            mlflow.log_artifact(str(target_folder / "learning_curve.csv"))
            log_model(pipeline)                      # the only model logged (decision 2026-11-29)

    results_path = models_root / "grid_results.csv"
    results_table.to_csv(results_path, index=False)
    logger.info("grid results written: %s", results_path)
    return results_table


def evaluate_test(config, project_root):
    """Score the saved best model of each target ONCE on the test set."""
    train = load_split(config, project_root, "train")
    test = load_split(config, project_root, "test")
    checksums = load_checksums(config, project_root)
    k = config["evaluation"]["top_k"]
    models_root = project_root / config["baseline"]["models_dir"]
    for target_name in TARGET_NAMES:
        label_column, classes = target_setup(config, target_name)
        pipeline = joblib.load(models_root / target_name / "pipeline.joblib")
        probabilities = probabilities_in_class_order(pipeline, list(test["text"]), classes)
        metrics, scores, confusion, reliability, _ = evaluate.evaluate_predictions(
            list(test[label_column]), probabilities, classes, k, config["evaluation"]["calibration_bins"])
        references = evaluate.reference_baselines(list(train[label_column]), list(test[label_column]),
                                                  classes, k)
        with mlflow.start_run(run_name=f"{target_name}_TEST"):
            mlflow.set_tags({"stage": "test", "target": target_name})
            mlflow.log_params(checksums)
            mlflow.log_metrics({f"test_{name}": value for name, value in metrics.items()})
            mlflow.log_metrics({f"test_{name}": value for name, value in references.items()})
            log_tables_and_plots(f"{target_name} | TEST", scores, confusion, reliability, metrics["ece"])
        logger.info("TEST %-10s %s | references %s", target_name,
                    {name: round(value, 3) for name, value in metrics.items()},
                    {name: round(value, 3) for name, value in references.items()})


def main():
    parser = argparse.ArgumentParser(description="TF-IDF baselines (grid on validation, test once).")
    parser.add_argument("--config", default=str(preprocess.find_project_root() / "config.yaml"))
    parser.add_argument("--evaluate-test", action="store_true",
                        help="score the saved best models on the TEST set (run once, at the end)")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    plt.switch_backend("Agg")              # script: draw charts to files, no window
    project_root = preprocess.find_project_root()
    config = preprocess.load_config(arguments.config)
    setup_mlflow(config, project_root)
    if arguments.evaluate_test:
        evaluate_test(config, project_root)
    else:
        train_all(config, project_root)


if __name__ == "__main__":
    main()
