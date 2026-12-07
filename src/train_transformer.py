"""
Fine-tuning DistilBERT (SRS FR-6, FR-8, FR-9; DEC-1). Runs on Google Colab (GPU) or on a CPU.

Grid (config.yaml transformer):
    target       : type, department          (DEC-1: one model per target)
    class_weight : none, balanced            (the same options as the baseline and the scratch Transformer)
=> 4 runs. Each run: AdamW, linear warmup (warmup_ratio) then linear decay, mixed precision on a GPU,
and early stopping on validation macro F1 (patience from config). The best epoch is kept.

After the grid (the same rules as src/train_scratch.py, with its helper functions):
    selection per target : the best val macro F1 (ties: lowest ECE)
    selected model       : validation slices, temperature scaling (fitted on validation),
                           saved to <output>/<target>/ (Hugging Face format + meta.json)

The TEST set is NOT used here. Run --evaluate-test once, at the end (also works on a CPU).

On Colab (see notebooks/03_distilbert_colab.ipynb):
    python src/train_transformer.py --data-dir /content/data --output-dir /content/drive/MyDrive/NHA-5-168/distilbert
Locally, after copying the selected models back:
    python src/train_transformer.py --evaluate-test
"""

import argparse
import json
import logging
import math
import sys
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
import train_baseline as tb                # noqa: E402  (data loading, slices, plots, MLflow setup)
import train_scratch as ts                 # noqa: E402  (class weights, temperature, selection, loss)

logger = logging.getLogger("train_transformer")
TARGET_NAMES = tb.TARGET_NAMES


# ====================================================================== 1. tokens and batches
def encode_texts(tokenizer, texts, max_length):
    """Texts -> lists of token ids ([CLS] ... [SEP]), cut at max_length. Returns (ids, truncated count)."""
    id_lists = []
    truncated = 0
    for text in texts:
        ids = tokenizer(text, truncation=False, add_special_tokens=True)["input_ids"]
        if len(ids) > max_length:
            truncated = truncated + 1
            ids = ids[:max_length - 1] + [tokenizer.sep_token_id]     # keep [SEP] at the end
        id_lists.append(ids)
    return id_lists, truncated


def pad_batch(id_lists, pad_id):
    """Lists of ids -> (input_ids, attention_mask), padded to the longest list in the batch."""
    longest = 1
    for ids in id_lists:
        if len(ids) > longest:
            longest = len(ids)
    input_ids = torch.full((len(id_lists), longest), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(id_lists), longest), dtype=torch.long)
    for row in range(len(id_lists)):
        length = len(id_lists[row])
        input_ids[row, :length] = torch.tensor(id_lists[row], dtype=torch.long)
        attention_mask[row, :length] = 1
    return input_ids, attention_mask


def predict_logits(model, id_lists, batch_size, pad_id, device):
    """Raw scores (tickets x classes) on the CPU as float64. No dropout, no gradients."""
    model.eval()
    parts = []
    with torch.no_grad():
        for start in range(0, len(id_lists), batch_size):
            input_ids, attention_mask = pad_batch(id_lists[start:start + batch_size], pad_id)
            output = model(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device))
            parts.append(output.logits.float().cpu())
    return torch.cat(parts).numpy().astype(np.float64)


# ====================================================================== 2. the training loop
def train_model(model, train_ids, train_labels, val_ids, val_label_names, classes, settings, seed, pad_id,
                device, class_weights=None, review_threshold=0.5, k=3, bins=10, epoch_callback=None):
    """
    Fine-tune with early stopping on validation macro F1.
    Returns (best state_dict on the CPU, history: one dict per epoch, best epoch).
    """
    batch_size = settings["batch_size"]
    steps_per_epoch = math.ceil(len(train_ids) / batch_size)
    total_steps = settings["epochs"] * steps_per_epoch
    warmup_steps = max(1, int(round(settings["warmup_ratio"] * total_steps)))
    use_amp = bool(settings["fp16"]) and device.type == "cuda"      # mixed precision only on a GPU

    optimizer = torch.optim.AdamW(ts.parameter_groups(model, settings["weight_decay"]),
                                  lr=settings["learning_rate"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, ts.warmup_then_linear_decay(warmup_steps, total_steps))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    weights = None if class_weights is None else class_weights.to(device)
    loss_function = nn.CrossEntropyLoss(weight=weights)
    label_tensor = torch.tensor(train_labels, dtype=torch.long)
    val_label_indices = ts.labels_to_indices(val_label_names, classes)

    best_f1 = -1.0
    best_state = None
    best_epoch = 0
    epochs_without_gain = 0
    history = []
    for epoch in range(1, settings["epochs"] + 1):
        started = time.time()
        model.train()
        loss_sum = 0.0
        tickets_seen = 0
        for batch_positions in ts.batch_order(len(train_ids), batch_size, seed, epoch):
            batch_id_lists = []
            for position in batch_positions:
                batch_id_lists.append(train_ids[position])
            input_ids, attention_mask = pad_batch(batch_id_lists, pad_id)
            targets = label_tensor[batch_positions].to(device)

            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device)).logits
            loss = loss_function(logits.float(), targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            plain_loss = nn.functional.cross_entropy(logits.detach().float(), targets)   # unweighted, for the curve
            loss_sum = loss_sum + plain_loss.item() * len(batch_positions)
            tickets_seen = tickets_seen + len(batch_positions)

        logits_val = predict_logits(model, val_ids, settings["eval_batch_size"], pad_id, device)
        probabilities = ts.softmax_with_temperature(logits_val, 1.0)
        metrics, _, _, _, _ = evaluate.evaluate_predictions(val_label_names, probabilities, classes, k, bins)
        row = {"epoch": epoch, "train_loss": loss_sum / tickets_seen,
               "val_loss": ts.mean_cross_entropy(probabilities, val_label_indices),
               "val_macro_f1": metrics["macro_f1"], "val_accuracy": metrics["accuracy"], "val_ece": metrics["ece"],
               "val_review_share": ts.review_share(probabilities, review_threshold),
               "learning_rate": scheduler.get_last_lr()[0], "seconds": time.time() - started}
        history.append(row)
        logger.info("epoch %d  train_loss %.3f  val_loss %.3f  val_macro_f1 %.3f  val_ece %.3f  (%.0f s)",
                    epoch, row["train_loss"], row["val_loss"], row["val_macro_f1"], row["val_ece"], row["seconds"])
        if epoch_callback is not None:
            epoch_callback(row)

        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_epoch = epoch
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            epochs_without_gain = 0
        else:
            epochs_without_gain = epochs_without_gain + 1
            if epochs_without_gain >= settings["early_stopping_patience"]:
                logger.info("early stop: best epoch %d, F1 %.3f", best_epoch, best_f1)
                break
    return best_state, history, best_epoch


# ====================================================================== 3. one run
def load_pretrained(model_name, number_of_classes, seed):
    from transformers import AutoModelForSequenceClassification
    ts.set_seed(seed)                       # the new classification head is initialized with this seed
    return AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=number_of_classes)


def prepare_data(config, project_root, tokenizer):
    settings = config["transformer"]
    train = tb.load_split(config, project_root, "train")
    validation = tb.load_split(config, project_root, "validation")
    started = time.time()
    train_ids, train_cut = encode_texts(tokenizer, list(train["text"]), settings["max_length"])
    val_ids, val_cut = encode_texts(tokenizer, list(validation["text"]), settings["max_length"])
    logger.info("encoded %d train + %d validation tickets in %.1f s (truncated: %d train, %d validation)",
                len(train_ids), len(val_ids), time.time() - started, train_cut, val_cut)
    return {"train": train, "validation": validation, "train_ids": train_ids, "val_ids": val_ids,
            "checksums": tb.load_checksums(config, project_root)}


def run_one(config, prepared, target_name, class_weight_name, settings, pad_id, device):
    label_column, classes = tb.target_setup(config, target_name)
    k = config["evaluation"]["top_k"]
    bins = config["evaluation"]["calibration_bins"]
    threshold = config["inference"]["review_threshold"]
    seed = settings["seed"]
    train_names = list(prepared["train"][label_column])
    train_labels = ts.labels_to_indices(train_names, classes)
    val_names = list(prepared["validation"][label_column])
    class_weights = ts.balanced_class_weights(train_labels, len(classes)) if class_weight_name == "balanced" else None

    model = load_pretrained(settings["model_name"], len(classes), seed).to(device)
    run_title = f"distilbert | {target_name} | weights={class_weight_name} | seed={seed}"
    logger.info("=== %s", run_title)
    with mlflow.start_run(run_name=run_title.replace(" | ", "_").replace("=", "-")):
        mlflow.set_tags({"stage": "grid", "target": target_name, "model": "distilbert"})
        params = {"target": target_name, "class_weight": class_weight_name, "seed": seed, "device": device.type}
        for name in ["model_name", "max_length", "batch_size", "learning_rate", "epochs", "weight_decay",
                     "warmup_ratio", "fp16", "early_stopping_patience"]:
            params[name] = settings[name]
        mlflow.log_params({**params, **prepared["checksums"]})

        def log_epoch(row):
            mlflow.log_metrics({name: value for name, value in row.items() if name != "epoch"}, step=row["epoch"])

        best_state, history, best_epoch = train_model(
            model, prepared["train_ids"], train_labels, prepared["val_ids"], val_names, classes, settings, seed,
            pad_id, device, class_weights, threshold, k, bins, epoch_callback=log_epoch)
        model.load_state_dict(best_state)
        logits = predict_logits(model, prepared["val_ids"], settings["eval_batch_size"], pad_id, device)
        probabilities = ts.softmax_with_temperature(logits, 1.0)
        metrics, scores, confusion, reliability, _ = evaluate.evaluate_predictions(val_names, probabilities,
                                                                                   classes, k, bins)
        metrics["review_share"] = ts.review_share(probabilities, threshold)
        mlflow.log_metrics({f"val_{name}": value for name, value in metrics.items()})
        mlflow.log_metrics({"best_epoch": best_epoch, "epochs_run": len(history)})
        tb.log_tables_and_plots(run_title, scores, confusion, reliability, metrics["ece"])
        run_id = mlflow.active_run().info.run_id

    logger.info("%s -> best epoch %d of %d | macro_f1 %.3f  acc %.3f  ece %.3f", run_title, best_epoch,
                len(history), metrics["macro_f1"], metrics["accuracy"], metrics["ece"])
    row = {"target": target_name, "class_weight": class_weight_name, "seed": seed, "run_id": run_id,
           "best_epoch": best_epoch, "epochs_run": len(history), **metrics}
    return row, best_state, logits, pd.DataFrame(history)


# ====================================================================== 4. save / load the selected model
def save_selected(model, tokenizer, folder, meta):
    folder.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    with open(folder / "meta.json", "w", encoding="utf-8") as file:
        json.dump(meta, file, indent=2)


def load_selected(folder, device):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    with open(folder / "meta.json", encoding="utf-8") as file:
        meta = json.load(file)
    model = AutoModelForSequenceClassification.from_pretrained(folder).to(device)
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model.eval()
    return model, tokenizer, meta


# ====================================================================== 5. main flows
def train_all(config, project_root, output_dir, device, targets=None):
    from transformers import AutoTokenizer

    settings = config["transformer"]
    tokenizer = AutoTokenizer.from_pretrained(settings["model_name"])
    prepared = prepare_data(config, project_root, tokenizer)
    k = config["evaluation"]["top_k"]
    bins = config["evaluation"]["calibration_bins"]
    threshold = config["inference"]["review_threshold"]
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for target_name in targets or TARGET_NAMES:
        label_column, classes = tb.target_setup(config, target_name)
        val_names = list(prepared["validation"][label_column])
        val_indices = ts.labels_to_indices(val_names, classes)
        target_rows = []
        kept = {}
        for class_weight in settings["class_weight_options"]:
            class_weight_name = ts.weight_name_of(class_weight)
            row, best_state, logits, history = run_one(config, prepared, target_name, class_weight_name,
                                                       settings, tokenizer.pad_token_id, device)
            history.to_csv(output_dir / f"history_{target_name}_{class_weight_name}.csv", index=False)
            target_rows.append(row)
            kept[class_weight_name] = (best_state, logits)
            results.append(row)

        # selection: the same rule as the other models
        best = ts.choose_run({"scratch_transformer": {}}, pd.DataFrame(target_rows), target_name)
        best_state, logits = kept[best["class_weight"]]
        temperature, _ = ts.fit_temperature(logits, val_indices)
        before = ts.softmax_with_temperature(logits, 1.0)
        after = ts.softmax_with_temperature(logits, temperature)
        metrics_after, _, _, reliability_after, predictions = evaluate.evaluate_predictions(val_names, after,
                                                                                            classes, k, bins)
        slices = tb.validation_slices(config, prepared["validation"], predictions, label_column, classes)
        logger.info("SELECTED %-10s weights=%s macro_f1 %.3f | calibration T=%.2f: ECE %.3f -> %.3f | "
                    "review share %.3f -> %.3f", target_name, best["class_weight"], best["macro_f1"], temperature,
                    best["ece"], metrics_after["ece"], ts.review_share(before, threshold),
                    ts.review_share(after, threshold))

        model = load_pretrained(settings["model_name"], len(classes), settings["seed"])
        model.load_state_dict(best_state)
        target_folder = output_dir / target_name
        meta = {"target": target_name, "label_column": label_column, "classes": classes,
                "class_weight": best["class_weight"], "seed": int(best["seed"]), "best_epoch": int(best["best_epoch"]),
                "selection": best["selection"], "temperature": float(temperature), "max_length": settings["max_length"],
                "model_name": settings["model_name"], "grid_run_id": best["run_id"],
                "val_macro_f1": float(best["macro_f1"]), "val_ece_before": float(best["ece"]),
                "val_ece_after": float(metrics_after["ece"]), **prepared["checksums"]}
        save_selected(model, tokenizer, target_folder, meta)
        slices.to_csv(target_folder / "validation_slices.csv", index=False)
        reliability_after.to_csv(target_folder / "reliability_after_calibration.csv", index=False)

    table = pd.DataFrame(results)
    table.to_csv(output_dir / "grid_results.csv", index=False)
    logger.info("grid results written: %s", output_dir / "grid_results.csv")
    return table


def evaluate_test(config, project_root, models_dir, device, targets=None):
    """Score the selected model of each target ONCE on the test set. A second call is refused."""
    k = config["evaluation"]["top_k"]
    bins = config["evaluation"]["calibration_bins"]
    threshold = config["inference"]["review_threshold"]
    batch_size = config["transformer"]["eval_batch_size"]
    train = tb.load_split(config, project_root, "train")
    test = tb.load_split(config, project_root, "test")
    checksums = tb.load_checksums(config, project_root)
    for target_name in targets or TARGET_NAMES:
        target_folder = models_dir / target_name
        done_file = target_folder / "TEST_DONE.json"
        if done_file.exists():
            raise SystemExit(f"{done_file} exists: the test set was already used for {target_name}.")
        model, tokenizer, meta = load_selected(target_folder, device)
        test_ids, _ = encode_texts(tokenizer, list(test["text"]), meta["max_length"])
        logits = predict_logits(model, test_ids, batch_size, tokenizer.pad_token_id, device)
        probabilities = ts.softmax_with_temperature(logits, meta["temperature"])
        label_column, classes = meta["label_column"], meta["classes"]
        metrics, scores, confusion, reliability, _ = evaluate.evaluate_predictions(
            list(test[label_column]), probabilities, classes, k, bins)
        metrics["review_share"] = ts.review_share(probabilities, threshold)
        references = evaluate.reference_baselines(list(train[label_column]), list(test[label_column]), classes, k)
        with mlflow.start_run(run_name=f"distilbert_{target_name}_TEST"):
            mlflow.set_tags({"stage": "test", "target": target_name, "model": "distilbert"})
            mlflow.log_params({**checksums, "temperature": meta["temperature"]})
            mlflow.log_metrics({f"test_{name}": value for name, value in metrics.items()})
            mlflow.log_metrics({f"test_{name}": value for name, value in references.items()})
            tb.log_tables_and_plots(f"distilbert | {target_name} | TEST", scores, confusion, reliability,
                                    metrics["ece"])
        with open(done_file, "w", encoding="utf-8") as file:
            json.dump({"scored_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "metrics": {name: float(value) for name, value in metrics.items()}}, file, indent=2)
        logger.info("TEST %-10s %s", target_name, {name: round(value, 3) for name, value in metrics.items()})


def main():
    parser = argparse.ArgumentParser(description="DistilBERT fine-tuning: grid on validation, test once.")
    parser.add_argument("--config", default=str(preprocess.find_project_root() / "config.yaml"))
    parser.add_argument("--data-dir", default=None, help="folder with the split files (default: config)")
    parser.add_argument("--output-dir", default=None, help="where the selected models go (default: config)")
    parser.add_argument("--evaluate-test", action="store_true", help="score the selected models on TEST (once)")
    parser.add_argument("--epochs", type=int, default=None, help="override epochs (smoke runs)")
    parser.add_argument("--targets", nargs="+", choices=TARGET_NAMES, default=None)
    arguments = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    plt.switch_backend("Agg")
    project_root = preprocess.find_project_root()
    config = preprocess.load_config(arguments.config)
    if arguments.data_dir is not None:
        config["data"]["processed_dir"] = str(Path(arguments.data_dir).resolve())
    if arguments.epochs is not None:
        config["transformer"]["epochs"] = arguments.epochs
    output_dir = Path(arguments.output_dir) if arguments.output_dir else project_root / config["transformer"]["models_dir"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("device: %s", device)
    tb.setup_mlflow(config, project_root)
    if arguments.evaluate_test:
        evaluate_test(config, project_root, output_dir, device, arguments.targets)
    else:
        train_all(config, project_root, output_dir, device, arguments.targets)


if __name__ == "__main__":
    main()
