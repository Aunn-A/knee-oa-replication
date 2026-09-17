"""The four ordinal-loss weight matrices from ClsKL/utils/loss_util.py:12-43 (external/GradingKneeOA @ dc19c24).

RAW holds each matrix exactly as written in the source (wm02 is the one left uncommented there;
wm01, wm03 and wm04 are commented out). adjusted_weights() applies the source's transform:
add 1.0 to every entry, then set the diagonal to 0. Rows index the TRUE label.
"""

import numpy as np

RAW = {
    "wm01": [[1, 2, 3, 4, 5],
             [2, 1, 2, 3, 4],
             [3, 2, 1, 2, 3],
             [4, 3, 2, 1, 2],
             [5, 4, 3, 2, 1]],
    "wm02": [[1, 3, 5, 7, 9],
             [3, 1, 3, 5, 7],
             [5, 3, 1, 3, 5],
             [7, 5, 3, 1, 3],
             [9, 7, 5, 3, 1]],
    "wm03": [[1, 4, 7, 10, 13],
             [4, 1, 4, 7, 10],
             [7, 4, 1, 4, 7],
             [10, 7, 4, 1, 4],
             [13, 10, 7, 4, 1]],
    "wm04": [[1, 3, 6, 7, 9],
             [4, 1, 4, 5, 7],
             [6, 4, 1, 3, 5],
             [7, 5, 3, 1, 3],
             [9, 7, 5, 3, 1]],
}
RELEASED_DEFAULT = "wm02"  # uncommented in loss_util.py:20-24


def adjusted_weights(name):
    init_weights = np.array(RAW[name], dtype=float)   # original: dtype=np.float
    adjusted = init_weights + 1.0
    np.fill_diagonal(adjusted, 0)
    return adjusted
