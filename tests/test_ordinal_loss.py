"""Tests for src/models/ordinal_loss.py and src/models/weight_matrices.py."""

import math
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.ordinal_loss import weighted_loss
from src.models.weight_matrices import RAW, RELEASED_DEFAULT, adjusted_weights

AUTHORS_LOSS_UTIL = Path("external/GradingKneeOA/ClsKL/utils/loss_util.py")


def test_hand_computed_wm04_batch():
    # wm04 adjusted (raw + 1, diagonal zeroed); rows = true label:
    #   row0 [ 0, 4, 7, 8, 10]
    #   row1 [ 5, 0, 5, 6,  8]
    #   row4 [10, 8, 6, 4,  0]
    # Logits are ln(p), so softmax returns p exactly (each p sums to 1).
    p = [[0.50, 0.20, 0.10, 0.10, 0.10],   # true label 0
         [0.10, 0.60, 0.10, 0.10, 0.10],   # true label 1
         [0.05, 0.05, 0.10, 0.30, 0.50]]   # true label 4
    labels = [0, 1, 4]
    # sample 1: (0.5*0)^2 + (0.2*4)^2 + (0.1*7)^2 + (0.1*8)^2 + (0.1*10)^2 = 0 + 0.64 + 0.49 + 0.64 + 1.00 = 2.77
    # sample 2: (0.1*5)^2 + (0.6*0)^2 + (0.1*5)^2 + (0.1*6)^2 + (0.1*8)^2  = 0.25 + 0 + 0.25 + 0.36 + 0.64 = 1.50
    # sample 3: (0.05*10)^2 + (0.05*8)^2 + (0.1*6)^2 + (0.3*4)^2 + (0.5*0)^2 = 0.25 + 0.16 + 0.36 + 1.44 + 0 = 2.21
    # loss = (2.77 + 1.50 + 2.21) / 3 = 6.48 / 3 = 2.16
    expected = 2.16
    logits = torch.tensor([[math.log(v) for v in row] for row in p], dtype=torch.float64)
    loss = weighted_loss(logits, torch.tensor(labels), "wm04")
    assert abs(loss.item() - expected) < 1e-6


def test_uses_row_of_true_label_not_column():
    # wm04 is asymmetric: adjusted row1 = [5,0,5,6,8], adjusted column1 = [4,0,5,6,8].
    # With uniform predictions (p = 0.2) and true label 1, the row gives 0.04*(25+0+25+36+64) = 6.0;
    # reading the column would give 0.04*(16+0+25+36+64) = 5.64.
    logits = torch.zeros(1, 5, dtype=torch.float64)
    loss = weighted_loss(logits, torch.tensor([1]), "wm04")
    assert abs(loss.item() - 6.0) < 1e-6


def _reference_weighted_loss(outputs, labels, init_weights):
    """Authors' loss_util.py:7-57 line for line, with only .cuda()/Variable removed and the matrix passed in."""
    softmax_op = torch.nn.Softmax(1)
    prob_pred = softmax_op(outputs)
    adjusted_weights_ = np.array(init_weights, dtype=float) + 1.0
    np.fill_diagonal(adjusted_weights_, 0)
    cls_weights = adjusted_weights_
    batch_num, class_num = outputs.size()
    class_hot = np.zeros([batch_num, class_num], dtype=np.float32)
    labels_np = labels.data.cpu().numpy()
    for ind in range(batch_num):
        class_hot[ind, :] = cls_weights[labels_np[ind], :]
    class_hot = torch.from_numpy(class_hot)
    loss = torch.sum((prob_pred * class_hot)**2) / batch_num
    return loss


@pytest.mark.parametrize("name", ["wm01", "wm02", "wm03", "wm04"])
def test_matches_authors_arithmetic_on_random_batches(name):
    g = torch.Generator().manual_seed(0)
    for batch in (1, 7, 24):
        outputs = torch.randn(batch, 5, generator=g) * 3
        labels = torch.randint(0, 5, (batch,), generator=g)
        ours = weighted_loss(outputs, labels, name)
        ref = _reference_weighted_loss(outputs, labels, RAW[name])
        assert ours.dtype == ref.dtype == torch.float32
        assert torch.equal(ours, ref)


def test_gradient_flows():
    outputs = torch.randn(4, 5, requires_grad=True)
    weighted_loss(outputs, torch.tensor([0, 1, 2, 3]), "wm04").backward()
    assert outputs.grad is not None and torch.isfinite(outputs.grad).all()


def test_matrix_is_required():
    with pytest.raises(TypeError):
        weighted_loss(torch.zeros(1, 5), torch.tensor([0]))


def test_matrices_transcribed_exactly_from_authors_file():
    text = AUTHORS_LOSS_UTIL.read_text()
    parsed = {}
    for name in RAW:
        m = re.search(rf"\({name}\)\s*\n(.*?)dtype=np\.float\)", text, re.S)
        assert m, f"{name} block not found in {AUTHORS_LOSS_UTIL}"
        rows = re.findall(r"\[([\d,\s]+)\]", m.group(1))
        parsed[name] = [[int(v) for v in row.split(",")] for row in rows]
    assert parsed == RAW
    active = re.search(r"^\s{8}# weight matrix (\d\d) \(wm\d\d\)", text, re.M)
    assert f"wm{active.group(1)}" == RELEASED_DEFAULT


@pytest.mark.parametrize("name", ["wm01", "wm02", "wm03", "wm04"])
def test_adjustment_plus_one_zero_diagonal(name):
    adj = adjusted_weights(name)
    raw = np.array(RAW[name], dtype=float)
    off = ~np.eye(5, dtype=bool)
    assert np.all(np.diag(adj) == 0)
    assert np.array_equal(adj[off], raw[off] + 1.0)
