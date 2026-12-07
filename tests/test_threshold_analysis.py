"""
Tests for src/threshold_analysis.py (pure numbers, no models).
Run from the project root:  pytest tests/test_threshold_analysis.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import threshold_analysis as ta  # noqa: E402


def test_one_threshold_by_hand():
    # 5 tickets: confidence and whether the first class is right
    confidences = [0.9, 0.8, 0.4, 0.3, 0.6]
    correct = [True, False, True, False, True]
    row = ta.threshold_row(confidences, correct, 0.5)
    assert row["review_share"] == pytest.approx(2 / 5)        # 0.4 and 0.3 go to a person
    assert row["auto_accuracy"] == pytest.approx(2 / 3)       # 0.9 right, 0.8 wrong, 0.6 right
    assert row["errors_passed"] == pytest.approx(1 / 5)       # the 0.8 mistake is not checked
    assert row["errors_caught"] == pytest.approx(1 / 2)       # 1 of the 2 mistakes is checked


def test_extreme_thresholds():
    confidences = [0.9, 0.5]
    correct = [True, False]
    assert ta.threshold_row(confidences, correct, 0.0)["review_share"] == 0.0
    everything_reviewed = ta.threshold_row(confidences, correct, 1.0)
    assert everything_reviewed["review_share"] == 1.0
    assert np.isnan(everything_reviewed["auto_accuracy"])     # nothing routed automatically


def test_table_reads_the_first_class_from_the_probabilities():
    probabilities = np.array([[0.7, 0.3], [0.45, 0.55]])
    table = ta.tradeoff_table(probabilities, ["a", "a"], ["a", "b"], [0.5, 0.6])
    first = table.iloc[0]                                    # t = 0.5: both routed, one right
    assert first["review_share"] == 0.0 and first["auto_accuracy"] == pytest.approx(0.5)
    second = table.iloc[1]                                   # t = 0.6: the 0.55 ticket goes to a person
    assert second["review_share"] == pytest.approx(0.5) and second["auto_accuracy"] == pytest.approx(1.0)


def test_thresholds_follow_the_config():
    config = {"evaluation": {"threshold_analysis": {"start": 0.1, "stop": 0.9, "step": 0.05}}}
    values = ta.thresholds_from_config(config)
    assert values[0] == 0.1 and values[-1] == 0.9 and len(values) == 17
    assert 0.5 in values
