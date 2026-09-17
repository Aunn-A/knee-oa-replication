"""Confusion-matrix metrics ported from the authors' code (external/GradingKneeOA @ dc19c24).

build_cof_mat, ordinal_mse: ClsKL/utils/eval_util.py:6-23, unchanged.
confusion_metrics:          the metric part of eval_test, ClsKL/utils/eval_eng.py:38-42, with one fix:
                            the confusion matrix is always a fixed 5x5 over KL grades 0-4 (PORTING_NOTES DC1).

Naming trap (DISCREPANCY_LOG D5): ordinal_mse(C, poly_num=1) is the MAE; poly_num=2 (the default) is the MSE.
Stage 5 adds QWK, F1, error decomposition and bootstrap CIs on top of these.
"""

import numpy as np
from sklearn.metrics import confusion_matrix

KL_GRADES = [0, 1, 2, 3, 4]


def build_cof_mat(num, poly_num=2):
    assert num > 2, "num should bigger than 2"
    cof_mat = np.zeros((num, num), dtype=np.float32)
    for i in range(0, num):
        for j in range(0, num):
            cof_mat[i, j] = np.power(np.absolute(i-j), poly_num)

    return cof_mat


def ordinal_mse(confusion_matrix, poly_num=2):
    category_num = confusion_matrix.shape[0]
    cof_mat = build_cof_mat(category_num, poly_num=poly_num)

    err_mat = np.multiply(confusion_matrix, cof_mat)
    mse_val = np.sum(err_mat) * 1.0 / np.sum(confusion_matrix)

    return mse_val


def fixed_confusion_matrix(labels_all, preds_all):
    """Always 5x5, rows = true KL grade, columns = predicted grade, even if a grade never occurs (DC1)."""
    return confusion_matrix(labels_all, preds_all, labels=KL_GRADES)


def confusion_metrics(labels_all, preds_all):
    """eval_eng.py:38-42. Returns (acc, mse) as eval_test does; MSE uses poly_num=2.
    Original line 38: conf_matrix = confusion_matrix(labels_all, preds_all)  -- shrank when a grade was absent."""
    conf_matrix = fixed_confusion_matrix(labels_all, preds_all)
    acc = 1.0*np.trace(conf_matrix)/np.sum(conf_matrix)
    mse = ordinal_mse(conf_matrix)

    return acc, mse
