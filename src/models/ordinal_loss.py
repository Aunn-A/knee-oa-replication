"""Port of weighted_loss from ClsKL/utils/loss_util.py:7-57 (external/GradingKneeOA @ dc19c24).

Arithmetic is unchanged:
    p      = softmax(outputs, dim=1)
    w_i    = adjusted_weights[true_label_i, :]          (row of the true label)
    loss   = sum_i sum_j (p_ij * w_ij) ** 2 / batch_size   (squared, summed, divided by batch size)
No log term, no class normalisation.

Changes (PORTING_NOTES.md): the matrix is a required argument instead of being chosen by commenting
code in and out (the released file silently uses wm02); Variable(...).cuda() becomes .to(outputs.device).
"""

import numpy as np
import torch

from src.models.weight_matrices import adjusted_weights


def weighted_loss(outputs, labels, matrix):
    softmax_op = torch.nn.Softmax(1)
    prob_pred = softmax_op(outputs)

    cls_weights = adjusted_weights(matrix)

    batch_num, class_num = outputs.size()
    class_hot = np.zeros([batch_num, class_num], dtype=np.float32)
    labels_np = labels.data.cpu().numpy()
    for ind in range(batch_num):
        class_hot[ind, :] = cls_weights[labels_np[ind], :]
    class_hot = torch.from_numpy(class_hot).to(outputs.device)

    loss = torch.sum((prob_pred * class_hot)**2) / batch_num

    return loss
