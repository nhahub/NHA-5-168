"""
Tests for src/train_scratch.py (CPU, a few seconds; no real data, no MLflow).
Run from the project root:  pytest tests/test_train_scratch.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import train_scratch as ts  # noqa: E402

SETTINGS = {"batch_size": 8, "learning_rate": 5e-3, "weight_decay": 0.01, "warmup_epochs": 1, "max_epochs": 15,
            "patience": 3, "gradient_clip": 1.0, "eval_batch_size": 16}
MODEL_SETTINGS = {"max_length": 16, "d_model": 16, "heads": 2, "layers": 1, "feed_forward": 32, "dropout": 0.0,
                  "layer_norm": "pre", "pooling": "mean"}


def toy_data(count=48, seed=0):
    """Two classes that are easy to tell apart: class 0 uses token ids 2-5, class 1 uses 6-9."""
    generator = np.random.default_rng(seed)
    id_lists = []
    labels = []
    for position in range(count):
        label = position % 2
        low = 2 if label == 0 else 6
        length = int(generator.integers(3, 10))
        id_lists.append([int(value) for value in generator.integers(low, low + 4, size=length)])
        labels.append(label)
    return id_lists, labels


# ------------------------------------------------------------------ 1. helpers
def test_balanced_weights_match_sklearn():
    from sklearn.utils.class_weight import compute_class_weight
    labels = [0, 0, 0, 0, 1, 1, 2]
    ours = ts.balanced_class_weights(labels, 3).numpy()
    reference = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=np.array(labels))
    assert np.allclose(ours, reference)


def test_batch_order_covers_every_ticket_once_and_repeats_with_the_seed():
    batches = ts.batch_order(23, 5, seed=42, epoch=1)
    flat = [position for batch in batches for position in batch]
    assert sorted(flat) == list(range(23))
    assert [len(batch) for batch in batches] == [5, 5, 5, 5, 3]
    assert batches == ts.batch_order(23, 5, seed=42, epoch=1)
    assert batches != ts.batch_order(23, 5, seed=42, epoch=2)          # new order every epoch


def test_learning_rate_warms_up_then_decays_to_zero():
    factor = ts.warmup_then_linear_decay(warmup_steps=4, total_steps=10)
    values = [factor(step) for step in range(11)]
    assert values[0] == pytest.approx(0.25)
    assert values[3] == pytest.approx(1.0)
    assert values[4] == pytest.approx(1.0)
    assert values[10] == pytest.approx(0.0)
    for step in range(4, 10):
        assert values[step + 1] < values[step]                           # strictly falling after warmup


def test_no_weight_decay_on_biases_and_layer_norm():
    model = ts.build_model(MODEL_SETTINGS, vocab_size=12, number_of_classes=2)
    decay_group, no_decay_group = ts.parameter_groups(model, 0.01)
    assert decay_group["weight_decay"] == 0.01 and no_decay_group["weight_decay"] == 0.0
    for parameter in no_decay_group["params"]:
        assert parameter.ndim == 1
    for parameter in decay_group["params"]:
        assert parameter.ndim >= 2
    total = len(decay_group["params"]) + len(no_decay_group["params"])
    assert total == len(list(model.parameters()))


def test_review_share_and_loss():
    probabilities = np.array([[0.9, 0.1], [0.4, 0.6], [0.45, 0.55]])
    assert ts.review_share(probabilities, 0.5) == 0.0
    assert ts.review_share(probabilities, 0.58) == pytest.approx(1 / 3)       # only 0.55 is below
    assert ts.mean_cross_entropy(np.array([[1.0, 0.0]]), [0]) == pytest.approx(0.0)


def test_family_subset_keeps_whole_families():
    train = pd.DataFrame({"family_id": [1, 1, 2, 3, 3, 3, 4, 5, 6, 6]})
    positions = ts.family_subset_positions(train, 0.5, seed=42)
    chosen = set(train.loc[positions, "family_id"])
    for family_id in chosen:                                              # every chosen family is complete
        assert set(train.index[train["family_id"] == family_id]) <= set(positions)
    assert len(positions) >= 5


# ------------------------------------------------------------------ 2. the training loop
def test_training_learns_an_easy_task_and_stops_early():
    train_ids, train_labels = toy_data(48, seed=0)
    val_ids, val_labels = toy_data(16, seed=1)
    classes = ["even", "odd"]
    val_names = [classes[label] for label in val_labels]
    ts.set_seed(0)
    model = ts.build_model(MODEL_SETTINGS, vocab_size=12, number_of_classes=2)
    best_state, history, best_epoch = ts.train_model(model, train_ids, train_labels, val_ids, val_names, classes,
                                                     SETTINGS, seed=0)
    assert max(row["val_macro_f1"] for row in history) == pytest.approx(1.0)
    assert len(history) < SETTINGS["max_epochs"]                          # early stopping kicked in
    assert len(history) - best_epoch == SETTINGS["patience"]
    # warmup is 1 epoch: at the end of epoch 1 the learning rate has just reached its peak, then falls
    assert history[0]["learning_rate"] == pytest.approx(SETTINGS["learning_rate"])
    assert history[1]["learning_rate"] < history[0]["learning_rate"]


def test_same_seed_gives_the_same_model():
    train_ids, train_labels = toy_data(32, seed=0)
    val_ids, val_labels = toy_data(8, seed=1)
    classes = ["even", "odd"]
    val_names = [classes[label] for label in val_labels]
    settings = dict(SETTINGS, max_epochs=2, patience=5)
    histories = []
    for _ in range(2):
        ts.set_seed(7)
        model = ts.build_model(dict(MODEL_SETTINGS, dropout=0.1), vocab_size=12, number_of_classes=2)
        _, history, _ = ts.train_model(model, train_ids, train_labels, val_ids, val_names, classes, settings, seed=7)
        histories.append([round(row["train_loss"], 6) for row in history])
    assert histories[0] == histories[1]


# ------------------------------------------------------------------ 3. checkpoint
def test_checkpoint_round_trip_gives_the_same_probabilities(tmp_path):
    ts.set_seed(0)
    model = ts.build_model(MODEL_SETTINGS, vocab_size=12, number_of_classes=3)
    ids, _ = toy_data(10)
    before = ts.predict_probabilities(model, ids, 4)
    checkpoint = ts.make_checkpoint(MODEL_SETTINGS, 12, ["a", "b", "c"], "type", "type", "none", 42, 3, "abc",
                                    model.state_dict(), {"macro_f1": np.float64(0.5)})
    torch.save(checkpoint, tmp_path / "model.pt")
    loaded, loaded_checkpoint = ts.load_checkpoint(tmp_path / "model.pt")
    after = ts.predict_probabilities(loaded, ids, 4)
    assert np.allclose(before, after, atol=1e-6)
    assert loaded_checkpoint["classes"] == ["a", "b", "c"]
    assert isinstance(loaded_checkpoint["val_metrics"]["macro_f1"], float)


def test_choose_run_takes_best_f1_then_lowest_ece():
    table = pd.DataFrame([
        {"target": "type", "class_weight": "none", "seed": 42, "macro_f1": 0.70, "ece": 0.05},
        {"target": "type", "class_weight": "balanced", "seed": 42, "macro_f1": 0.70, "ece": 0.02},
        {"target": "department", "class_weight": "none", "seed": 42, "macro_f1": 0.90, "ece": 0.01},
    ])
    best = ts.choose_run({"scratch_transformer": {}}, table, "type")
    assert best["class_weight"] == "balanced"
    selected = ts.choose_run({"scratch_transformer": {"selected": {"type": {"class_weight": None, "seed": 42}}}},
                             table, "type")
    assert selected["class_weight"] == "none"


# ------------------------------------------------------------------ 4. temperature scaling
def test_temperature_keeps_the_top_class_and_lowers_the_confidence():
    logits = np.array([[2.0, 0.5], [0.1, 1.2], [3.0, -1.0]])
    plain = ts.softmax_with_temperature(logits, 1.0)
    softer = ts.softmax_with_temperature(logits, 1.5)
    assert (plain.argmax(axis=1) == softer.argmax(axis=1)).all()       # same answers -> same F1
    assert (softer.max(axis=1) < plain.max(axis=1)).all()              # lower confidence
    assert plain[0][0] == pytest.approx(0.8176, abs=1e-4)               # the worked example: 0.82 -> 0.73
    assert softer[0][0] == pytest.approx(0.7311, abs=1e-4)


def test_fit_temperature_cools_an_overconfident_model():
    # overconfident: big logit gaps, but only 70% of the answers are right -> best T is above 1
    generator = np.random.default_rng(0)
    logits = []
    labels = []
    for position in range(400):
        predicted = position % 2
        row = [0.0, 0.0]
        row[predicted] = 4.0
        logits.append(row)
        labels.append(predicted if generator.random() < 0.7 else 1 - predicted)
    temperature, loss = ts.fit_temperature(np.array(logits), labels)
    assert temperature > 1.5
    assert loss < ts.mean_cross_entropy(ts.softmax_with_temperature(np.array(logits), 1.0), labels)
