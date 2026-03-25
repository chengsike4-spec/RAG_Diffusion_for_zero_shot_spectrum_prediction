import torch
import torch.nn.functional as F


def compute_base_loss(y_base, y_true):
    mae = F.l1_loss(y_base, y_true)
    mse = F.mse_loss(y_base, y_true)
    return mae + 0.5 * mse


def compute_smoothness_loss(y_pred, y_true):
    loss = y_pred.new_zeros(())
    if y_pred.shape[1] > 1:
        pred_time_diff = y_pred[:, 1:, :] - y_pred[:, :-1, :]
        true_time_diff = y_true[:, 1:, :] - y_true[:, :-1, :]
        loss = loss + F.l1_loss(pred_time_diff, true_time_diff)
    if y_pred.shape[2] > 1:
        pred_freq_diff = y_pred[:, :, 1:] - y_pred[:, :, :-1]
        true_freq_diff = y_true[:, :, 1:] - y_true[:, :, :-1]
        loss = loss + 0.5 * F.l1_loss(pred_freq_diff, true_freq_diff)
    return loss


def compute_domain_adv_loss(domain_logits, domain_labels):
    valid_mask = domain_labels >= 0
    if valid_mask.sum().item() == 0:
        return domain_logits.sum() * 0.0
    return F.cross_entropy(domain_logits[valid_mask], domain_labels[valid_mask])
