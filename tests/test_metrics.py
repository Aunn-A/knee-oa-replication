"""Tests for src/eval/metrics.py."""

import numpy as np
from sklearn.metrics import confusion_matrix, mean_absolute_error, mean_squared_error

from src.eval.metrics import build_cof_mat, confusion_metrics, fixed_confusion_matrix, ordinal_mse

LABELS = [0, 0, 1, 2, 2, 3, 4, 4, 1, 3, 0, 2]
PREDS  = [0, 1, 1, 2, 4, 3, 2, 4, 0, 1, 3, 2]


def test_cof_mat():
    assert build_cof_mat(5, poly_num=1)[0, 4] == 4
    assert build_cof_mat(5, poly_num=2)[1, 4] == 9


def test_poly1_is_mae_poly2_is_mse():
    c = confusion_matrix(LABELS, PREDS)
    assert np.isclose(ordinal_mse(c, poly_num=1), mean_absolute_error(LABELS, PREDS))
    assert np.isclose(ordinal_mse(c, poly_num=2), mean_squared_error(LABELS, PREDS))
    assert np.isclose(ordinal_mse(c), mean_squared_error(LABELS, PREDS))  # default is MSE


def test_confusion_metrics_matches_eval_test():
    acc, mse = confusion_metrics(LABELS, PREDS)
    assert np.isclose(acc, np.mean(np.array(LABELS) == np.array(PREDS)))
    assert np.isclose(mse, mean_squared_error(LABELS, PREDS))


def test_dc1_fixed_matrix_when_a_grade_is_absent():
    # Before the DC1 fix, confusion_matrix without labels= shrank to 3x3 here and counted
    # true 0 predicted 2 as distance 1 (MSE 1/3). Now the matrix is always 5x5 over KL 0-4.
    labels, preds = [0, 2, 3], [2, 2, 3]
    acc, mse = confusion_metrics(labels, preds)
    c = fixed_confusion_matrix(labels, preds)
    assert c.shape == (5, 5) and c[0, 2] == 1
    assert np.isclose(mse, 4 / 3) and np.isclose(mse, mean_squared_error(labels, preds))
    assert np.isclose(ordinal_mse(c, poly_num=1), mean_absolute_error(labels, preds))


def test_dc1_sample_missing_kl4_entirely():
    # A resample with no KL4 in labels or predictions: still 5x5, row and column 4 all zero,
    # and ordinal distances are the true grade differences (e.g. 0 -> 3 is distance 3).
    labels = [0, 0, 1, 1, 2, 2, 3, 3, 0, 3]
    preds  = [0, 3, 1, 2, 2, 0, 3, 1, 1, 0]
    c = fixed_confusion_matrix(labels, preds)
    assert c.shape == (5, 5)
    assert c[4, :].sum() == 0 and c[:, 4].sum() == 0
    assert c[0, 3] == 1 and c[3, 0] == 1 and c[2, 0] == 1
    abs_err = [abs(t - p) for t, p in zip(labels, preds)]          # 0,3,0,1,0,2,0,2,1,3
    assert np.isclose(ordinal_mse(c, poly_num=1), sum(abs_err) / len(labels))                # 12/10
    assert np.isclose(ordinal_mse(c, poly_num=2), sum(e * e for e in abs_err) / len(labels))  # 28/10
    acc, mse = confusion_metrics(labels, preds)
    assert np.isclose(acc, 4 / 10) and np.isclose(mse, 2.8)
