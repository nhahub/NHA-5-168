"""
Training for the Transformer built from scratch (SRS FR-6A, FR-8, FR-9; DEC-1, DEC-15).

Grid (settings in config.yaml scratch_transformer.training):
    target       : type, department            (DEC-1: one model per target)
    class_weight : none, balanced              (DEC-8, DEC-9: the same options as the baseline)
    seed         : training.seeds               (one seed: 42)
=> 4 runs. Each run: AdamW, linear warmup then linear decay, gradient clipping, and early stopping
on validation macro F1. Every epoch is logged to MLflow; the best epoch is the run's checkpoint.

After the grid (the same rules as the baseline):
    selection per target : config scratch_transformer.selected, else the highest val macro F1
                           (ties: lowest ECE)
    selected model       : validation slices, then saved to models/scratch_transformer/<target>/model.pt

The data, the text column, the metrics (evaluate.py), the slices and MLflow are the baseline's,
so the comparison (BR-5) is fair. The TEST set is NOT used here.

Run from the project root:
    python src/train_scratch.py                  the 4 runs + selection
    python src/train_scratch.py --seed-check     the selected setting again with other seeds (gap or noise?)
    python src/train_scratch.py --data-curve     the selected setting on 25/50/75% of the train families
    python src/train_scratch.py --calibrate      temperature scaling of the selected models (no retraining)
    python src/train_scratch.py --evaluate-test  the selected models ONCE on the test set (refuses a 2nd time)
    python src/train_scratch.py --max-epochs 1   quick smoke run (any mode)
"""

import argparse
import copy
import hashlib
import json
import logging
import math
import random
import sys
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate                            # noqa: E402
import preprocess                          # noqa: E402
import scratch_transformer as st           # noqa: E402
import train_baseline as tb                # noqa: E402  (data loading, slices, plots, MLflow setup)
from bpe_tokenizer import BPETokenizer     # noqa: E402

logger = logging.getLogger("train_scratch")
TARGET_NAMES = tb.TARGET_NAMES


# ====================================================================== 1. small helpers
def set_seed(seed):
    """Same seed -> same initial weights, same dropout masks, same batch order."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sha256_of_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def weight_name_of(class_weight):
    """None -> "none", "balanced" -> "balanced" (the names used in MLflow and the tables)."""
    if class_weight == "balanced":
        return "balanced"
    return "none"


def encode_texts(tokenizer, texts, max_length):
    """Texts -> lists of ids, each cut to max_length (FR-14: long text is truncated, not rejected)."""
    id_lists = []
    truncated = 0
    for text in texts:
        ids = tokenizer.encode(text)
        if len(ids) > max_length:
            truncated = truncated + 1
            ids = ids[:max_length]
        id_lists.append(ids)
    return id_lists, truncated


def labels_to_indices(labels, classes):
    """Class names -> column numbers in the order of `classes`."""
    position_of = {}
    for index in range(len(classes)):
        position_of[classes[index]] = index
    indices = []
    for label in labels:
        indices.append(position_of[label])
    return indices


def balanced_class_weights(label_indices, number_of_classes):
    """
    weight of class c = n / (K * count_c): the same formula as sklearn class_weight="balanced".
    A rare class gets a big weight, so its mistakes cost more in the loss.
    """
    counts = [0] * number_of_classes
    for index in label_indices:
        counts[index] = counts[index] + 1
    weights = []
    for count in counts:
        if count == 0:
            weights.append(0.0)                 # a class missing from train cannot be learned anyway
        else:
            weights.append(len(label_indices) / (number_of_classes * count))
    return torch.tensor(weights, dtype=torch.float32)


def batch_order(count, batch_size, seed, epoch):
    """Shuffled positions cut into batches. A new order every epoch, the same order for the same seed."""
    positions = list(range(count))
    random.Random(seed * 1000 + epoch).shuffle(positions)
    batches = []
    for start in range(0, count, batch_size):
        batches.append(positions[start:start + batch_size])
    return batches


def parameter_groups(model, weight_decay):
    """
    Weight decay on the weight matrices only. Biases and LayerNorm scales (1-D tensors) get none:
    pulling them toward 0 does not fight overfitting, it only shifts the activations.
    """
    decay = []
    no_decay = []
    for _, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim < 2:
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


def warmup_then_linear_decay(warmup_steps, total_steps):
    """
    Learning-rate factor per optimizer step:
        warmup : 1/warmup ... 1   (start small: the attention is random at the start)
        decay  : 1 ... 0 at total_steps
    """
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        remaining = total_steps - step
        return max(0.0, remaining / max(1, total_steps - warmup_steps))
    return factor


def review_share(probabilities, threshold):
    """Share of tickets whose highest probability is below the review threshold (needs_review, BR-7)."""
    below = 0
    for row in probabilities:
        if float(np.max(row)) < threshold:
            below = below + 1
    return below / len(probabilities)


def mean_cross_entropy(probabilities, label_indices):
    """Unweighted validation loss: mean of -log(probability of the real class)."""
    total = 0.0
    for position in range(len(label_indices)):
        probability = float(probabilities[position][label_indices[position]])
        total = total + -math.log(max(probability, 1e-12))
    return total / len(label_indices)


# ====================================================================== 2. model in, probabilities out
def build_model(model_settings, vocab_size, number_of_classes):
    return st.ScratchTransformerClassifier(
        vocab_size=vocab_size,
        number_of_classes=number_of_classes,
        max_length=model_settings["max_length"],
        d_model=model_settings["d_model"],
        heads=model_settings["heads"],
        layers=model_settings["layers"],
        feed_forward=model_settings["feed_forward"],
        dropout=model_settings["dropout"],
    )


def predict_logits(model, id_lists, batch_size):
    """Raw scores before the softmax (tickets x classes). No dropout, no gradients."""
    model.eval()
    parts = []
    with torch.no_grad():
        for start in range(0, len(id_lists), batch_size):
            batch = st.pad_batch(id_lists[start:start + batch_size], model.max_length)
            parts.append(model(batch))
    return torch.cat(parts).numpy().astype(np.float64)


def softmax_with_temperature(logits, temperature=1.0):
    """softmax(logits / T). T > 1 lowers the confidence, T < 1 raises it; the top class never changes."""
    scaled = logits / temperature
    scaled = scaled - scaled.max(axis=1, keepdims=True)          # numerical safety: exp never overflows
    exponent = np.exp(scaled)
    return exponent / exponent.sum(axis=1, keepdims=True)


def predict_probabilities(model, id_lists, batch_size, temperature=1.0):
    """Probabilities (tickets x classes), columns in the order of the classes."""
    return softmax_with_temperature(predict_logits(model, id_lists, batch_size), temperature)


# ====================================================================== 2b. temperature scaling (calibration)
def fit_temperature(logits, label_indices, low=0.5, high=5.0, step=0.01):
    """
    The T that gives the lowest validation loss (mean -log p(real class)), tried on a grid.
    One number, fitted AFTER training: the predicted class stays the same, so F1 and accuracy do not
    change; only the confidence moves closer to the real accuracy (lower ECE).
    """
    best_temperature = 1.0
    best_loss = mean_cross_entropy(softmax_with_temperature(logits, 1.0), label_indices)
    steps = int(round((high - low) / step))
    for index in range(steps + 1):
        temperature = round(low + index * step, 4)
        loss = mean_cross_entropy(softmax_with_temperature(logits, temperature), label_indices)
        if loss < best_loss:
            best_loss = loss
            best_temperature = temperature
    return best_temperature, best_loss


# ====================================================================== 3. the training loop
def train_model(model, train_ids, train_labels, val_ids, val_label_names, classes, settings, seed,
                class_weights=None, review_threshold=0.5, k=3, bins=10, epoch_callback=None):
    """
    Train with early stopping on validation macro F1.
    train_labels: column numbers; val_label_names: class names (what evaluate.py expects).
    Returns (best state_dict, history: one dict per epoch, best epoch).
    """
    batch_size = settings["batch_size"]
    steps_per_epoch = math.ceil(len(train_ids) / batch_size)
    total_steps = settings["max_epochs"] * steps_per_epoch
    warmup_steps = max(1, settings["warmup_epochs"] * steps_per_epoch)

    optimizer = torch.optim.AdamW(parameter_groups(model, settings["weight_decay"]),
                                  lr=settings["learning_rate"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_then_linear_decay(warmup_steps, total_steps))
    loss_function = nn.CrossEntropyLoss(weight=class_weights)       # gets LOGITS, not probabilities
    label_tensor = torch.tensor(train_labels, dtype=torch.long)
    val_label_indices = labels_to_indices(val_label_names, classes)

    best_f1 = -1.0
    best_state = None
    best_epoch = 0
    epochs_without_gain = 0
    history = []

    for epoch in range(1, settings["max_epochs"] + 1):
        started = time.time()

        # ---- train one epoch
        model.train()
        loss_sum = 0.0
        tickets_seen = 0
        for batch_positions in batch_order(len(train_ids), batch_size, seed, epoch):
            batch_id_lists = []
            for position in batch_positions:
                batch_id_lists.append(train_ids[position])
            inputs = st.pad_batch(batch_id_lists, model.max_length)
            targets = label_tensor[batch_positions]

            optimizer.zero_grad()
            logits = model(inputs)
            loss = loss_function(logits, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"])
            optimizer.step()
            scheduler.step()

            # logged train loss is UNWEIGHTED, so it is comparable with the validation loss
            plain_loss = nn.functional.cross_entropy(logits.detach(), targets)
            loss_sum = loss_sum + plain_loss.item() * len(batch_positions)
            tickets_seen = tickets_seen + len(batch_positions)

        # ---- score on validation
        probabilities = predict_probabilities(model, val_ids, settings["eval_batch_size"])
        metrics, _, _, _, _ = evaluate.evaluate_predictions(val_label_names, probabilities, classes, k, bins)
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / tickets_seen,
            "val_loss": mean_cross_entropy(probabilities, val_label_indices),
            "val_macro_f1": metrics["macro_f1"],
            "val_accuracy": metrics["accuracy"],
            "val_ece": metrics["ece"],
            "val_review_share": review_share(probabilities, review_threshold),
            "learning_rate": scheduler.get_last_lr()[0],
            "seconds": time.time() - started,
        }
        history.append(row)
        logger.info("epoch %2d  train_loss %.3f  val_loss %.3f  val_macro_f1 %.3f  val_ece %.3f  (%.0f s)",
                    epoch, row["train_loss"], row["val_loss"], row["val_macro_f1"], row["val_ece"],
                    row["seconds"])
        if epoch_callback is not None:
            epoch_callback(row)

        # ---- early stopping on validation macro F1
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_gain = 0
        else:
            epochs_without_gain = epochs_without_gain + 1
            if epochs_without_gain >= settings["patience"]:
                logger.info("early stop: no better val macro F1 for %d epochs (best epoch %d, F1 %.3f)",
                            settings["patience"], best_epoch, best_f1)
                break

    return best_state, history, best_epoch


# ====================================================================== 4. checkpoints
def make_checkpoint(model_settings, vocab_size, classes, target_name, label_column, class_weight_name,
                    seed, best_epoch, tokenizer_sha256, state_dict, val_metrics):
    """Everything predict() will need later to rebuild the model and check it uses the right tokenizer."""
    plain_metrics = {}
    for name in val_metrics:
        plain_metrics[name] = float(val_metrics[name])
    return {
        "model_settings": dict(model_settings),
        "vocab_size": int(vocab_size),
        "classes": list(classes),
        "target": target_name,
        "label_column": label_column,
        "class_weight": class_weight_name,
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "tokenizer_sha256": tokenizer_sha256,
        "val_metrics": plain_metrics,
        "temperature": 1.0,                    # set by --calibrate (temperature scaling)
        "state_dict": state_dict,
    }


def load_checkpoint(path):
    """Checkpoint file -> (model in eval mode, checkpoint dict). weights_only: no pickled code is run."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(checkpoint["model_settings"], checkpoint["vocab_size"], len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


# ====================================================================== 5. plots
def save_training_curve(history, title, path):
    """Left: train vs validation loss (the gap = overfitting). Right: validation macro F1 per epoch."""
    epochs = []
    train_loss = []
    val_loss = []
    val_f1 = []
    for row in history:
        epochs.append(row["epoch"])
        train_loss.append(row["train_loss"])
        val_loss.append(row["val_loss"])
        val_f1.append(row["val_macro_f1"])
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.plot(epochs, train_loss, marker="o", label="train loss")
    left.plot(epochs, val_loss, marker="o", label="validation loss")
    left.set_xlabel("epoch")
    left.set_ylabel("cross-entropy")
    left.legend()
    right.plot(epochs, val_f1, marker="o", color="#55A868")
    right.set_xlabel("epoch")
    right.set_ylabel("validation macro F1")
    figure.suptitle(title)
    plt.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


# ====================================================================== 6. one run
def prepare_data(config, project_root):
    """Splits, tokenizer and encoded ids, done once and shared by every run."""
    scratch = config["scratch_transformer"]
    max_length = scratch["model"]["max_length"]
    tokenizer_path = project_root / scratch["models_dir"] / scratch["tokenizer"]["file"]
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"{tokenizer_path} not found: run python src/bpe_tokenizer.py first.")
    tokenizer = BPETokenizer.load(tokenizer_path)

    train = tb.load_split(config, project_root, "train")
    validation = tb.load_split(config, project_root, "validation")
    started = time.time()
    train_ids, train_cut = encode_texts(tokenizer, list(train["text"]), max_length)
    val_ids, val_cut = encode_texts(tokenizer, list(validation["text"]), max_length)
    logger.info("encoded %d train + %d validation tickets in %.1f s (truncated: %d train, %d validation)",
                len(train_ids), len(val_ids), time.time() - started, train_cut, val_cut)
    return {
        "train": train,
        "validation": validation,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "vocab_size": len(tokenizer.vocab),
        "tokenizer_sha256": sha256_of_file(tokenizer_path),
        "checksums": tb.load_checksums(config, project_root),
    }


def run_one(config, prepared, target_name, class_weight_name, seed, settings, stage="grid", train_positions=None):
    """
    Train one setting, score it on validation, log everything to MLflow.
    train_positions: rows of train to use (data curve); None = all of train.
    Returns (results row, checkpoint dict, validation predictions).
    """
    scratch = config["scratch_transformer"]
    model_settings = scratch["model"]
    label_column, classes = tb.target_setup(config, target_name)
    k = config["evaluation"]["top_k"]
    bins = config["evaluation"]["calibration_bins"]
    threshold = config["inference"]["review_threshold"]

    train = prepared["train"]
    if train_positions is None:
        train_positions = list(range(len(train)))
    train_ids = []
    train_names = []
    for position in train_positions:
        train_ids.append(prepared["train_ids"][position])
        train_names.append(train.at[position, label_column])
    train_labels = labels_to_indices(train_names, classes)
    val_names = list(prepared["validation"][label_column])

    class_weights = None
    if class_weight_name == "balanced":
        class_weights = balanced_class_weights(train_labels, len(classes))

    set_seed(seed)
    model = build_model(model_settings, prepared["vocab_size"], len(classes))
    run_title = f"scratch | {target_name} | weights={class_weight_name} | seed={seed}"
    if stage != "grid":
        run_title = run_title + f" | {stage}"
    logger.info("=== %s  (%d train tickets, %d parameters)", run_title, len(train_ids), st.count_parameters(model))

    run_name = run_title.replace(" | ", "_").replace("=", "-")
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tags({"stage": stage, "target": target_name, "model": "scratch_transformer"})
        params = {"target": target_name, "class_weight": class_weight_name, "seed": seed,
                  "train_tickets": len(train_ids), "parameters": st.count_parameters(model),
                  "vocab_size": prepared["vocab_size"], "tokenizer_sha256": prepared["tokenizer_sha256"]}
        for name in model_settings:
            params["model_" + name] = model_settings[name]
        for name in ["batch_size", "learning_rate", "weight_decay", "warmup_epochs", "max_epochs",
                     "patience", "gradient_clip"]:
            params[name] = settings[name]
        mlflow.log_params({**params, **prepared["checksums"]})

        def log_epoch(row):
            values = {}
            for name in row:
                if name != "epoch":
                    values[name] = row[name]
            mlflow.log_metrics(values, step=row["epoch"])

        best_state, history, best_epoch = train_model(
            model, train_ids, train_labels, prepared["val_ids"], val_names, classes, settings, seed,
            class_weights, threshold, k, bins, epoch_callback=log_epoch)

        model.load_state_dict(best_state)
        probabilities = predict_probabilities(model, prepared["val_ids"], settings["eval_batch_size"])
        metrics, scores, confusion, reliability, predictions = evaluate.evaluate_predictions(
            val_names, probabilities, classes, k, bins)
        metrics["review_share"] = review_share(probabilities, threshold)
        mlflow.log_metrics({f"val_{name}": value for name, value in metrics.items()})
        mlflow.log_metrics({"best_epoch": best_epoch, "epochs_run": len(history)})
        tb.log_tables_and_plots(run_title, scores, confusion, reliability, metrics["ece"])
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
            save_training_curve(history, run_title, folder / "training_curve.png")
            mlflow.log_artifacts(str(folder))
        run_id = mlflow.active_run().info.run_id

    logger.info("%s -> best epoch %d of %d | macro_f1 %.3f  acc %.3f  top%d %.3f  ece %.3f  review %.2f",
                run_title, best_epoch, len(history), metrics["macro_f1"], metrics["accuracy"], k,
                metrics[f"top{k}_accuracy"], metrics["ece"], metrics["review_share"])

    checkpoint = make_checkpoint(model_settings, prepared["vocab_size"], classes, target_name, label_column,
                                 class_weight_name, seed, best_epoch, prepared["tokenizer_sha256"],
                                 best_state, metrics)
    row = {"target": target_name, "class_weight": class_weight_name, "seed": seed, "run_id": run_id,
           "best_epoch": best_epoch, "epochs_run": len(history), "train_tickets": len(train_ids), **metrics}
    return row, checkpoint, predictions


# ====================================================================== 7. selection
def choose_run(config, results_table, target_name):
    """The run kept for a target: config scratch_transformer.selected, else the best val macro F1 (ties: lowest ECE)."""
    target_rows = results_table[results_table["target"] == target_name]
    selected = (config["scratch_transformer"].get("selected") or {}).get(target_name)
    if selected is None:
        best = target_rows.sort_values(["macro_f1", "ece"], ascending=[False, True]).iloc[0].copy()
        best["selection"] = "best validation macro F1"
        return best
    weight_name = weight_name_of(selected["class_weight"])
    match = target_rows[(target_rows["class_weight"] == weight_name)
                        & (target_rows["seed"] == int(selected["seed"]))]
    if len(match) != 1:
        raise ValueError(f"config scratch_transformer.selected.{target_name} matches no single run: {selected}")
    best = match.iloc[0].copy()
    best["selection"] = "config scratch_transformer.selected"
    return best


def run_file_name(target_name, class_weight_name, seed):
    return f"{target_name}_weights-{class_weight_name}_seed-{seed}.pt"


def training_settings(config, max_epochs=None):
    settings = dict(config["scratch_transformer"]["training"])
    if max_epochs is not None:
        settings["max_epochs"] = max_epochs
    return settings


# ====================================================================== 8. main flows
def train_all(config, project_root, max_epochs=None, targets=None):
    settings = training_settings(config, max_epochs)
    prepared = prepare_data(config, project_root)
    models_root = project_root / config["scratch_transformer"]["models_dir"]
    runs_folder = models_root / "runs"
    runs_folder.mkdir(parents=True, exist_ok=True)
    targets = targets or TARGET_NAMES

    # ---- the grid
    results = []
    for target_name in targets:
        for class_weight in settings["class_weight_options"]:
            for seed in settings["seeds"]:
                class_weight_name = weight_name_of(class_weight)
                row, checkpoint, _ = run_one(config, prepared, target_name, class_weight_name, seed, settings)
                torch.save(checkpoint, runs_folder / run_file_name(target_name, class_weight_name, seed))
                results.append(row)
    results_table = pd.DataFrame(results)
    results_table.to_csv(models_root / "grid_results.csv", index=False)

    # ---- selected run per target: slices + saved as <target>/model.pt
    for target_name in targets:
        label_column, classes = tb.target_setup(config, target_name)
        best = choose_run(config, results_table, target_name)
        logger.info("SELECTED %-10s weights=%s seed=%s macro_f1 %.3f ece %.3f (%s)", target_name,
                    best["class_weight"], best["seed"], best["macro_f1"], best["ece"], best["selection"])

        source = runs_folder / run_file_name(target_name, best["class_weight"], int(best["seed"]))
        model, checkpoint = load_checkpoint(source)
        probabilities = predict_probabilities(model, prepared["val_ids"], settings["eval_batch_size"])
        predictions = []
        for row in probabilities:
            predictions.append(classes[int(np.argmax(row))])
        slices = tb.validation_slices(config, prepared["validation"], predictions, label_column, classes)

        target_folder = models_root / target_name
        target_folder.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, target_folder / "model.pt")
        slices.to_csv(target_folder / "validation_slices.csv", index=False)
        with open(target_folder / "best_config.json", "w", encoding="utf-8") as config_file:
            json.dump({"class_weight": best["class_weight"], "seed": int(best["seed"]),
                       "best_epoch": int(best["best_epoch"]), "selection": best["selection"],
                       "classes": classes, "label_column": label_column, "grid_run_id": best["run_id"],
                       "tokenizer_sha256": prepared["tokenizer_sha256"],
                       "val_macro_f1": float(best["macro_f1"]), "val_ece": float(best["ece"]),
                       **prepared["checksums"]}, config_file, indent=2)

        with mlflow.start_run(run_name=f"scratch_{target_name}_best_analysis"):
            mlflow.set_tags({"stage": "best", "target": target_name, "model": "scratch_transformer",
                             "grid_run_id": best["run_id"], "selection": best["selection"]})
            mlflow.log_params({"target": target_name, "class_weight": best["class_weight"],
                               "seed": int(best["seed"]), **prepared["checksums"]})
            mlflow.log_metrics({"val_macro_f1": float(best["macro_f1"]), "val_ece": float(best["ece"]),
                                "val_accuracy": float(best["accuracy"]),
                                "val_review_share": float(best["review_share"])})
            mlflow.log_artifact(str(target_folder / "validation_slices.csv"))
            mlflow.log_artifact(str(target_folder / "model.pt"))
    logger.info("grid results written: %s", models_root / "grid_results.csv")
    calibrate(config, project_root, targets)
    return results_table


def read_best_config(config, project_root, target_name):
    path = project_root / config["scratch_transformer"]["models_dir"] / target_name / "best_config.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run python src/train_scratch.py first.")
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def seed_check(config, project_root, max_epochs=None, targets=None):
    """
    The selected setting again with other seeds. If the spread across seeds is as big as the gap
    between none and balanced, that gap is noise, not a real difference.
    """
    settings = training_settings(config, max_epochs)
    prepared = prepare_data(config, project_root)
    models_root = project_root / config["scratch_transformer"]["models_dir"]
    grid = pd.read_csv(models_root / "grid_results.csv")
    rows = []
    for target_name in targets or TARGET_NAMES:
        best = read_best_config(config, project_root, target_name)
        f1_values = [best["val_macro_f1"]]
        for seed in settings["seed_check"]:
            row, _, _ = run_one(config, prepared, target_name, best["class_weight"], seed, settings,
                                stage="seed_check")
            rows.append(row)
            f1_values.append(row["macro_f1"])
        target_grid = grid[grid["target"] == target_name]
        weight_gap = float(target_grid["macro_f1"].max() - target_grid["macro_f1"].min())
        seed_spread = max(f1_values) - min(f1_values)
        verdict = "the class-weight gap is bigger than the seed noise" if weight_gap > seed_spread \
            else "the class-weight gap is within the seed noise: do not read it as a real difference"
        logger.info("SEED CHECK %-10s macro F1 per seed %s | seed spread %.3f | none-vs-balanced gap %.3f -> %s",
                    target_name, [round(value, 3) for value in f1_values], seed_spread, weight_gap, verdict)
    pd.DataFrame(rows).to_csv(models_root / "seed_check.csv", index=False)


def family_subset_positions(train, share, seed):
    """Rows of train from whole paraphrase families (seeded) until share x train size is reached."""
    family_sizes = train["family_id"].value_counts().to_dict()
    families = sorted(family_sizes)
    random.Random(seed).shuffle(families)
    chosen = set()
    tickets = 0
    for family_id in families:
        if tickets >= share * len(train):
            break
        chosen.add(family_id)
        tickets = tickets + family_sizes[family_id]
    positions = []
    for position in range(len(train)):
        if train.at[position, "family_id"] in chosen:
            positions.append(position)
    return positions


def data_curve(config, project_root, max_epochs=None, targets=None):
    """Validation macro F1 when training on 25/50/75% of the train families: would more data help?"""
    settings = training_settings(config, max_epochs)
    prepared = prepare_data(config, project_root)
    models_root = project_root / config["scratch_transformer"]["models_dir"]
    seed = config["project"]["random_seed"]
    for target_name in targets or TARGET_NAMES:
        best = read_best_config(config, project_root, target_name)
        rows = []
        for share in config["evaluation"]["learning_curve_shares"]:
            if share >= 1.0:
                rows.append({"train_share": 1.0, "train_tickets": len(prepared["train"]),
                             "val_macro_f1": best["val_macro_f1"]})
                continue
            positions = family_subset_positions(prepared["train"], share, seed)
            row, _, _ = run_one(config, prepared, target_name, best["class_weight"], best["seed"], settings,
                                stage=f"data_curve_{share}", train_positions=positions)
            rows.append({"train_share": share, "train_tickets": len(positions), "val_macro_f1": row["macro_f1"]})
        curve = pd.DataFrame(rows)
        curve.to_csv(models_root / target_name / "learning_curve.csv", index=False)
        logger.info("DATA CURVE %-10s\n%s", target_name, curve.to_string(index=False))


def calibrate(config, project_root, targets=None):
    """
    Temperature scaling of each selected model (models/scratch_transformer/<target>/model.pt):
    fit T on validation, save it in the checkpoint, and report ECE and review share before/after.
    Note: T is fitted AND scored on validation here, so the "after" ECE is a little optimistic;
    the honest number is the test ECE (--evaluate-test, once).
    """
    scratch = config["scratch_transformer"]
    models_root = project_root / scratch["models_dir"]
    k = config["evaluation"]["top_k"]
    bins = config["evaluation"]["calibration_bins"]
    threshold = config["inference"]["review_threshold"]
    batch_size = scratch["training"]["eval_batch_size"]
    prepared = prepare_data(config, project_root)

    for target_name in targets or TARGET_NAMES:
        target_folder = models_root / target_name
        model, checkpoint = load_checkpoint(target_folder / "model.pt")
        if checkpoint["tokenizer_sha256"] != prepared["tokenizer_sha256"]:
            raise ValueError("the tokenizer file changed since this model was trained")
        classes = checkpoint["classes"]
        val_names = list(prepared["validation"][checkpoint["label_column"]])
        val_indices = labels_to_indices(val_names, classes)
        logits = predict_logits(model, prepared["val_ids"], batch_size)

        before = softmax_with_temperature(logits, 1.0)
        temperature, _ = fit_temperature(logits, val_indices)
        after = softmax_with_temperature(logits, temperature)
        rows = {}
        for name, probabilities in [("before", before), ("after", after)]:
            metrics, _, _, reliability, _ = evaluate.evaluate_predictions(val_names, probabilities, classes, k, bins)
            metrics["val_loss"] = mean_cross_entropy(probabilities, val_indices)
            metrics["review_share"] = review_share(probabilities, threshold)
            rows[name] = metrics
            reliability.to_csv(target_folder / f"reliability_{name}_calibration.csv", index=False)

        checkpoint["temperature"] = float(temperature)
        torch.save(checkpoint, target_folder / "model.pt")
        report = {"temperature": float(temperature), "fitted_on": "validation",
                  "before": {name: float(value) for name, value in rows["before"].items()},
                  "after": {name: float(value) for name, value in rows["after"].items()}}
        with open(target_folder / "calibration.json", "w", encoding="utf-8") as file:
            json.dump(report, file, indent=2)

        with mlflow.start_run(run_name=f"scratch_{target_name}_calibration"):
            mlflow.set_tags({"stage": "calibration", "target": target_name, "model": "scratch_transformer"})
            mlflow.log_params({"target": target_name, "temperature": temperature, "fitted_on": "validation"})
            for name in ["before", "after"]:
                mlflow.log_metrics({f"val_{metric}_{name}": value for metric, value in rows[name].items()})
            mlflow.log_artifact(str(target_folder / "calibration.json"))
        logger.info("CALIBRATION %-10s T=%.2f | ECE %.3f -> %.3f | val loss %.3f -> %.3f | macro F1 %.3f -> %.3f "
                    "(must not change) | review share %.3f -> %.3f", target_name, temperature,
                    rows["before"]["ece"], rows["after"]["ece"], rows["before"]["val_loss"], rows["after"]["val_loss"],
                    rows["before"]["macro_f1"], rows["after"]["macro_f1"],
                    rows["before"]["review_share"], rows["after"]["review_share"])


def evaluate_test(config, project_root, targets=None):
    """Score the selected model of each target ONCE on the test set. A second call is refused."""
    scratch = config["scratch_transformer"]
    models_root = project_root / scratch["models_dir"]
    k = config["evaluation"]["top_k"]
    bins = config["evaluation"]["calibration_bins"]
    threshold = config["inference"]["review_threshold"]
    eval_batch_size = scratch["training"]["eval_batch_size"]
    tokenizer_path = models_root / scratch["tokenizer"]["file"]
    tokenizer = BPETokenizer.load(tokenizer_path)
    tokenizer_sha256 = sha256_of_file(tokenizer_path)
    train = tb.load_split(config, project_root, "train")
    test = tb.load_split(config, project_root, "test")
    checksums = tb.load_checksums(config, project_root)
    test_ids, _ = encode_texts(tokenizer, list(test["text"]), scratch["model"]["max_length"])

    for target_name in targets or TARGET_NAMES:
        target_folder = models_root / target_name
        done_file = target_folder / "TEST_DONE.json"
        if done_file.exists():
            raise SystemExit(f"{done_file} exists: the test set was already used for {target_name}. "
                             "The test is scored once (no tuning on test).")
        model, checkpoint = load_checkpoint(target_folder / "model.pt")
        if checkpoint["tokenizer_sha256"] != tokenizer_sha256:
            raise ValueError("the tokenizer file changed since this model was trained")
        label_column, classes = checkpoint["label_column"], checkpoint["classes"]
        temperature = checkpoint.get("temperature", 1.0)
        probabilities = predict_probabilities(model, test_ids, eval_batch_size, temperature)
        metrics, scores, confusion, reliability, _ = evaluate.evaluate_predictions(
            list(test[label_column]), probabilities, classes, k, bins)
        metrics["review_share"] = review_share(probabilities, threshold)
        references = evaluate.reference_baselines(list(train[label_column]), list(test[label_column]), classes, k)
        with mlflow.start_run(run_name=f"scratch_{target_name}_TEST"):
            mlflow.set_tags({"stage": "test", "target": target_name, "model": "scratch_transformer"})
            mlflow.log_params({**checksums, "temperature": temperature})
            mlflow.log_metrics({f"test_{name}": value for name, value in metrics.items()})
            mlflow.log_metrics({f"test_{name}": value for name, value in references.items()})
            tb.log_tables_and_plots(f"scratch | {target_name} | TEST", scores, confusion, reliability, metrics["ece"])
        with open(done_file, "w", encoding="utf-8") as file:
            json.dump({"scored_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "metrics": {name: float(value) for name, value in metrics.items()}}, file, indent=2)
        logger.info("TEST %-10s %s | references %s", target_name,
                    {name: round(value, 3) for name, value in metrics.items()},
                    {name: round(value, 3) for name, value in references.items()})


def main():
    parser = argparse.ArgumentParser(description="Transformer from scratch: grid on validation, test once.")
    parser.add_argument("--config", default=str(preprocess.find_project_root() / "config.yaml"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--seed-check", action="store_true", help="the selected setting with other seeds")
    mode.add_argument("--data-curve", action="store_true", help="the selected setting on 25/50/75%% of train")
    mode.add_argument("--calibrate", action="store_true", help="temperature scaling of the selected models")
    mode.add_argument("--evaluate-test", action="store_true", help="score the selected models on TEST (once)")
    parser.add_argument("--max-epochs", type=int, default=None, help="override max_epochs (smoke runs)")
    parser.add_argument("--targets", nargs="+", choices=TARGET_NAMES, default=None)
    arguments = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    plt.switch_backend("Agg")
    project_root = preprocess.find_project_root()
    config = preprocess.load_config(arguments.config)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    tb.setup_mlflow(config, project_root)
    if arguments.evaluate_test:
        evaluate_test(config, project_root, arguments.targets)
    elif arguments.calibrate:
        calibrate(config, project_root, arguments.targets)
    elif arguments.seed_check:
        seed_check(config, project_root, arguments.max_epochs, arguments.targets)
    elif arguments.data_curve:
        data_curve(config, project_root, arguments.max_epochs, arguments.targets)
    else:
        train_all(config, project_root, arguments.max_epochs, arguments.targets)


if __name__ == "__main__":
    main()
