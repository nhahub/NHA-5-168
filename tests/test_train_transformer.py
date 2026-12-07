"""
Tests for src/train_transformer.py with a TINY DistilBERT built from a config (no download, CPU, seconds).
Run from the project root:  pytest tests/test_train_transformer.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import train_transformer as tt  # noqa: E402

SETTINGS = {"batch_size": 8, "learning_rate": 3e-3, "weight_decay": 0.01, "warmup_ratio": 0.1, "epochs": 10,
            "fp16": True, "early_stopping_patience": 5, "eval_batch_size": 16}
PAD_ID = 0


def tiny_model(number_of_classes=2, seed=0):
    torch.manual_seed(seed)
    config = transformers.DistilBertConfig(vocab_size=20, dim=16, n_layers=1, n_heads=2, hidden_dim=32,
                                           max_position_embeddings=32, num_labels=number_of_classes,
                                           dropout=0.0, attention_dropout=0.0, seq_classif_dropout=0.0)
    return transformers.DistilBertForSequenceClassification(config)


def toy_data(count, seed):
    """[CLS]=1 ... [SEP]=2; class 0 uses token ids 3-7, class 1 uses 8-12."""
    generator = np.random.default_rng(seed)
    id_lists = []
    labels = []
    for position in range(count):
        label = position % 2
        low = 3 if label == 0 else 8
        body = [int(value) for value in generator.integers(low, low + 5, size=int(generator.integers(3, 9)))]
        id_lists.append([1] + body + [2])
        labels.append(label)
    return id_lists, labels


class FakeTokenizer:
    sep_token_id = 2

    def __call__(self, text, truncation=False, add_special_tokens=True):
        return {"input_ids": [1] + [3] * len(text.split()) + [2]}


def test_long_text_is_cut_and_keeps_sep_at_the_end():
    ids, truncated = tt.encode_texts(FakeTokenizer(), ["a b c", "w " * 20], max_length=8)
    assert ids[0] == [1, 3, 3, 3, 2]
    assert len(ids[1]) == 8 and ids[1][-1] == 2
    assert truncated == 1


def test_pad_batch_builds_the_attention_mask():
    input_ids, attention_mask = tt.pad_batch([[1, 5, 2], [1, 2]], PAD_ID)
    assert input_ids.tolist() == [[1, 5, 2], [1, 2, 0]]
    assert attention_mask.tolist() == [[1, 1, 1], [1, 1, 0]]


def test_padding_does_not_change_the_prediction():
    model = tiny_model()
    model.eval()
    alone = tt.predict_logits(model, [[1, 5, 6, 2]], 4, PAD_ID, torch.device("cpu"))
    with_longer = tt.predict_logits(model, [[1, 5, 6, 2], [1, 3, 3, 3, 3, 3, 3, 2]], 4, PAD_ID, torch.device("cpu"))
    assert np.allclose(alone[0], with_longer[0], atol=1e-5)


def test_fine_tuning_learns_an_easy_task_and_returns_the_best_epoch():
    train_ids, train_labels = toy_data(64, seed=0)
    val_ids, val_labels = toy_data(16, seed=1)
    classes = ["even", "odd"]
    model = tiny_model()
    best_state, history, best_epoch = tt.train_model(
        model, train_ids, train_labels, val_ids, [classes[label] for label in val_labels], classes, SETTINGS,
        seed=0, pad_id=PAD_ID, device=torch.device("cpu"))
    assert max(row["val_macro_f1"] for row in history) == pytest.approx(1.0)
    assert history[best_epoch - 1]["val_macro_f1"] == max(row["val_macro_f1"] for row in history)
    for tensor in best_state.values():
        assert tensor.device.type == "cpu"                    # kept on the CPU, safe to hold two of them
