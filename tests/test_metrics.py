"""Tests for src/eval/metrics.py."""

import numpy as np
from sklearn.metrics import confusion_matrix, mean_absolute_error, mean_squared_error

from src.eval.metrics import build_cof_mat, confusion_metrics, ordinal_mse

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


def test_latent_shrink_when_a_class_is_absent_is_preserved():
    # Faithful to eval_eng.py:38: confusion_matrix is called without labels=, so if a grade never
    # occurs in labels or predictions the matrix shrinks and |i-j| uses the wrong distances.
    # Kept unchanged in the port (PORTING_NOTES.md); the real test fold contains all 5 grades.
    labels, preds = [0, 2, 3], [2, 2, 3]   # grade 1 and 4 absent; true 0 predicted 2 (distance 2)
    acc, mse = confusion_metrics(labels, preds)
    assert confusion_matrix(labels, preds).shape == (3, 3)
    assert np.isclose(mse, 1 / 3)                                   # distance counted as 1
    assert np.isclose(mean_squared_error(labels, preds), 4 / 3)     # correct value
