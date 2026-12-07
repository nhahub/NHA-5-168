"""
Tests for src/scratch_transformer.py (a few seconds on CPU).
Run from the project root:  pytest tests/test_scratch_transformer.py
"""

import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import scratch_transformer as st  # noqa: E402


def small_model(classes=10, dropout=0.0):
    torch.manual_seed(0)
    return st.ScratchTransformerClassifier(vocab_size=50, number_of_classes=classes, max_length=32,
                                           d_model=16, heads=4, layers=2, feed_forward=32, dropout=dropout)


# ------------------------------------------------------------------ 1. positional encoding
def test_positional_encoding_values_and_shape():
    table = st.sinusoidal_positional_encoding(10, 8)
    assert table.shape == (10, 8)
    # position 0: sin(0) = 0 on even dims, cos(0) = 1 on odd dims
    assert torch.allclose(table[0], torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]))
    assert math.isclose(table[3, 0].item(), math.sin(3.0), abs_tol=1e-6)
    assert math.isclose(table[3, 1].item(), math.cos(3.0), abs_tol=1e-6)


# ------------------------------------------------------------------ 2. hand-written attention = PyTorch's
def test_attention_matches_torch_multihead_attention():
    torch.manual_seed(0)
    d_model, heads = 16, 4
    ours = st.MultiHeadSelfAttention(d_model, heads, dropout=0.0).eval()
    reference = torch.nn.MultiheadAttention(d_model, heads, dropout=0.0, batch_first=True).eval()
    with torch.no_grad():
        reference.in_proj_weight.copy_(torch.cat([ours.query.weight, ours.key.weight, ours.value.weight]))
        reference.in_proj_bias.copy_(torch.cat([ours.query.bias, ours.key.bias, ours.value.bias]))
        reference.out_proj.weight.copy_(ours.output.weight)
        reference.out_proj.bias.copy_(ours.output.bias)

    x = torch.randn(3, 7, d_model)
    padding = torch.zeros(3, 7, dtype=torch.bool)
    padding[1, 5:] = True                     # second sequence has 2 padding positions
    padding[2, 3:] = True                     # third has 4

    with torch.no_grad():
        mine = ours(x, padding)
        theirs, _ = reference(x, x, x, key_padding_mask=padding, need_weights=False)
    assert torch.allclose(mine, theirs, atol=1e-5)


def test_attention_gives_zero_weight_to_padding_keys():
    torch.manual_seed(0)
    attention = st.MultiHeadSelfAttention(16, 4, dropout=0.0).eval()
    x = torch.randn(1, 6, 16)
    padding = torch.tensor([[False, False, False, False, True, True]])
    _, weights = attention(x, padding, return_weights=True)
    assert torch.all(weights[..., 4:] == 0)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(1, 4, 6))


# ------------------------------------------------------------------ 3. the whole model
def test_output_shape():
    model = small_model(classes=4).eval()
    logits = model(torch.randint(1, 50, (5, 12)))
    assert logits.shape == (5, 4)


def test_padding_does_not_change_the_prediction():
    model = small_model().eval()
    ids = torch.tensor([[5, 8, 13, 21]])
    padded = torch.tensor([[5, 8, 13, 21, 0, 0, 0, 0, 0]])
    with torch.no_grad():
        assert torch.allclose(model(ids), model(padded), atol=1e-5)


def test_too_long_input_is_refused():
    model = small_model()
    with pytest.raises(ValueError, match="truncate"):
        model(torch.randint(1, 50, (1, 40)))


def test_pad_batch_truncates_and_pads():
    batch = st.pad_batch([[1, 2, 3], [4], list(range(1, 50))], max_length=5, pad_id=0)
    assert batch.tolist() == [[1, 2, 3, 0, 0], [4, 0, 0, 0, 0], [1, 2, 3, 4, 5]]


# ------------------------------------------------------------------ 4. sanity checks before real training
def test_first_loss_is_close_to_ln_of_the_number_of_classes():
    model = small_model(classes=10).eval()
    torch.manual_seed(1)
    ids = torch.randint(1, 50, (64, 12))
    labels = torch.randint(0, 10, (64,))
    with torch.no_grad():
        loss = torch.nn.functional.cross_entropy(model(ids), labels).item()
    assert abs(loss - math.log(10)) < 0.5          # ln(10) = 2.30: the model starts by guessing


def test_model_can_overfit_one_batch():
    model = small_model(classes=3)
    torch.manual_seed(2)
    ids = torch.randint(1, 50, (8, 10))
    labels = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(150):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(ids), labels)
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05                     # it can learn: forward, loss and backward are wired


def test_parameter_count_of_the_project_size():
    model = st.ScratchTransformerClassifier(vocab_size=7575, number_of_classes=10)
    assert 1_000_000 < st.count_parameters(model) < 1_500_000
