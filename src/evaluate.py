"""
Evaluation metrics shared by every model (SRS FR-8, FR-11).

The same functions score the TF-IDF baselines and DistilBERT, so the comparison (BR-5)
uses exactly the same code. accuracy / per_class_scores / macro_f1 were written by hand in
the EDA (section 10) and checked against sklearn (difference 0).
"""

import numpy as np
import pandas as pd


# ====================================================================== basic metrics
def safe_divide(numerator, denominator):
    """numerator / denominator, or 0 when the denominator is 0 (same as sklearn zero_division=0)."""
    if denominator == 0:
        return 0.0
    return numerator / denominator


def accuracy(true_labels, predicted_labels):
    """Share of tickets where the prediction equals the real label."""
    if len(true_labels) != len(predicted_labels) or len(true_labels) == 0:
        raise ValueError("true_labels and predicted_labels must be non-empty and the same length")
    correct = 0
    for position in range(len(true_labels)):
        if true_labels[position] == predicted_labels[position]:
            correct = correct + 1
    return correct / len(true_labels)


def per_class_scores(true_labels, predicted_labels, classes):
    """
    One row per class: class, tp, fp, fn, support, precision, recall, f1.
    One loop over the tickets with dicts: O(n).
    """
    true_positives = {}
    false_positives = {}
    false_negatives = {}
    for class_name in classes:
        true_positives[class_name] = 0
        false_positives[class_name] = 0
        false_negatives[class_name] = 0

    for position in range(len(true_labels)):
        real = true_labels[position]
        predicted = predicted_labels[position]
        if real == predicted:
            true_positives[real] = true_positives[real] + 1
        else:
            false_positives[predicted] = false_positives[predicted] + 1
            false_negatives[real] = false_negatives[real] + 1

    rows = []
    for class_name in classes:
        tp = true_positives[class_name]
        fp = false_positives[class_name]
        fn = false_negatives[class_name]
        precision = safe_divide(tp, tp + fp)
        recall = safe_divide(tp, tp + fn)
        f1 = safe_divide(2 * precision * recall, precision + recall)
        rows.append({"class": class_name, "tp": tp, "fp": fp, "fn": fn, "support": tp + fn,
                     "precision": precision, "recall": recall, "f1": f1})
    return pd.DataFrame(rows)


def macro_f1(scores_table):
    """Plain average of the f1 column: every class has the same weight."""
    total = 0.0
    for value in scores_table["f1"]:
        total = total + value
    return total / len(scores_table)


# ====================================================================== probability metrics
def top_k_accuracy(true_labels, probabilities, classes, k):
    """
    Share of tickets whose real label is among the k classes with the highest probability.
    probabilities: array (tickets x classes), columns in the order of classes.
    """
    hits = 0
    for position in range(len(true_labels)):
        # numpy sorts the probabilities of one ticket (10 numbers)
        best_columns = np.argsort(-probabilities[position])[:k]
        best_classes = []
        for column in best_columns:
            best_classes.append(classes[column])
        if true_labels[position] in best_classes:
            hits = hits + 1
    return hits / len(true_labels)


def reliability_table(true_labels, probabilities, classes, bins=10):
    """
    Calibration: split the tickets by confidence (the highest probability) into equal bins
    (0-0.1, 0.1-0.2, ...). In every bin compare the average confidence with the real accuracy.
    Returns a table: bin_low, bin_high, tickets, mean_confidence, accuracy.
    """
    bin_tickets = [0] * bins
    bin_confidence_sum = [0.0] * bins
    bin_correct = [0] * bins
    for position in range(len(true_labels)):
        best_column = int(np.argmax(probabilities[position]))
        confidence = float(probabilities[position][best_column])
        correct = classes[best_column] == true_labels[position]
        bin_index = min(int(confidence * bins), bins - 1)       # confidence 1.0 goes to the last bin
        bin_tickets[bin_index] = bin_tickets[bin_index] + 1
        bin_confidence_sum[bin_index] = bin_confidence_sum[bin_index] + confidence
        if correct:
            bin_correct[bin_index] = bin_correct[bin_index] + 1

    rows = []
    for bin_index in range(bins):
        rows.append({
            "bin_low": bin_index / bins,
            "bin_high": (bin_index + 1) / bins,
            "tickets": bin_tickets[bin_index],
            "mean_confidence": safe_divide(bin_confidence_sum[bin_index], bin_tickets[bin_index]),
            "accuracy": safe_divide(bin_correct[bin_index], bin_tickets[bin_index]),
        })
    return pd.DataFrame(rows)


def expected_calibration_error(reliability):
    """
    ECE = sum over bins of (bin share of tickets) x |mean confidence - accuracy|.
    0 = the confidence is honest; bigger = over- or under-confident.
    """
    total_tickets = reliability["tickets"].sum()
    ece = 0.0
    for _, row in reliability.iterrows():
        if row["tickets"] == 0:
            continue
        ece = ece + (row["tickets"] / total_tickets) * abs(row["mean_confidence"] - row["accuracy"])
    return ece


def confusion_matrix_table(true_labels, predicted_labels, classes):
    """Square table: rows = real label, columns = predicted label, cells = ticket counts."""
    counts = {}
    for real in classes:
        counts[real] = {}
        for predicted in classes:
            counts[real][predicted] = 0
    for position in range(len(true_labels)):
        counts[true_labels[position]][predicted_labels[position]] += 1
    rows = []
    for real in classes:
        row = []
        for predicted in classes:
            row.append(counts[real][predicted])
        rows.append(row)
    return pd.DataFrame(rows, index=classes, columns=classes)


# ====================================================================== reference baselines
def class_shares(labels, classes):
    """Share of every class (0 to 1), in the order of classes."""
    counts = {}
    for class_name in classes:
        counts[class_name] = 0
    for label in labels:
        counts[label] = counts[label] + 1
    shares = []
    for class_name in classes:
        shares.append(counts[class_name] / len(labels))
    return shares


def reference_baselines(train_labels, eval_labels, classes, k):
    """
    Models that do not read the text, built from the TRAIN shares and scored on the eval set
    (EDA section 10). Returns a dict of metrics.
      majority     : always the most frequent train class
      top-k        : always the k most frequent train classes
      random       : expected values of a stratified random guess with the train shares
                     (accuracy = sum p_train * p_eval;
                      per class F1 = 2 p_train p_eval / (p_train + p_eval), then the average)
    """
    train_shares = class_shares(train_labels, classes)
    eval_shares = class_shares(eval_labels, classes)

    order = sorted(range(len(classes)), key=lambda index: train_shares[index], reverse=True)
    majority_class = classes[order[0]]
    majority_predictions = [majority_class] * len(eval_labels)
    top_classes = []
    for index in order[:k]:
        top_classes.append(classes[index])
    top_hits = 0
    for label in eval_labels:
        if label in top_classes:
            top_hits = top_hits + 1

    expected_accuracy = 0.0
    f1_total = 0.0
    for index in range(len(classes)):
        expected_accuracy = expected_accuracy + train_shares[index] * eval_shares[index]
        f1_total = f1_total + safe_divide(2 * train_shares[index] * eval_shares[index],
                                          train_shares[index] + eval_shares[index])

    return {
        "majority_accuracy": accuracy(eval_labels, majority_predictions),
        "majority_macro_f1": macro_f1(per_class_scores(eval_labels, majority_predictions, classes)),
        f"most_frequent_top{k}_accuracy": top_hits / len(eval_labels),
        "random_expected_accuracy": expected_accuracy,
        "random_expected_macro_f1": f1_total / len(classes),
    }


# ====================================================================== all metrics at once
def evaluate_predictions(true_labels, probabilities, classes, k=3, bins=10):
    """
    Everything for one model on one dataset.
    Returns (metrics dict, per-class table, confusion matrix, reliability table, predictions).
    """
    predictions = []
    for position in range(len(true_labels)):
        predictions.append(classes[int(np.argmax(probabilities[position]))])
    scores = per_class_scores(true_labels, predictions, classes)
    reliability = reliability_table(true_labels, probabilities, classes, bins)
    metrics = {
        "macro_f1": macro_f1(scores),
        "accuracy": accuracy(true_labels, predictions),
        f"top{k}_accuracy": top_k_accuracy(true_labels, probabilities, classes, k),
        "ece": expected_calibration_error(reliability),
    }
    confusion = confusion_matrix_table(true_labels, predictions, classes)
    return metrics, scores, confusion, reliability, predictions


def slice_scores(true_labels, predicted_labels, classes, slice_masks):
    """
    Macro F1 and accuracy inside every slice.
    slice_masks: dict {slice name: list of True/False, one per ticket}.
    """
    rows = []
    for slice_name in slice_masks:
        mask = slice_masks[slice_name]
        slice_true = []
        slice_predicted = []
        for position in range(len(true_labels)):
            if mask[position]:
                slice_true.append(true_labels[position])
                slice_predicted.append(predicted_labels[position])
        if len(slice_true) == 0:
            continue
        rows.append({"slice": slice_name, "tickets": len(slice_true),
                     "macro_f1": macro_f1(per_class_scores(slice_true, slice_predicted, classes)),
                     "accuracy": accuracy(slice_true, slice_predicted)})
    return pd.DataFrame(rows)
