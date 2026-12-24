import torch
import torch.nn.functional as F

__all__ = ['binary_ova_loss', 'detector_consistency_loss',
           'binary_entropy_minimization', 'compute_open_logits']


def binary_ova_loss(o, label, num_classes):
    """Class-weighted one-vs-all loss for the outlier detector (Eq. 1).

    o: (B, K) outlier scores in [0, 1], label: (B,) ID class indices.
    """
    o = o.float()
    target = torch.zeros_like(o)
    target.scatter_(1, label.view(-1, 1), 1.0)

    pos_weight = num_classes - 1
    o = torch.clamp(o, 1e-4, 1.0 - 1e-4)

    loss_pos = - target * torch.log(1 - o) * pos_weight
    loss_neg = - (1 - target) * torch.log(o)

    return (loss_pos + loss_neg).mean(dim=1).mean()


def binary_entropy_minimization(o, mask=None):
    """Entropy minimization on the outlier scores of confident samples (Eq. 10)."""
    o = o.float()
    o = torch.clamp(o, 1e-7, 1.0 - 1e-7)
    entropy = - (o * torch.log(o) + (1 - o) * torch.log(1 - o))

    if mask is None:
        mask = torch.ones_like(o)
    if mask.dim() == 1:
        mask = mask.view(-1, 1)

    return (entropy * mask).mean()


def detector_consistency_loss(o_strong, o_weak, mask=None):
    """Soft consistency between weak / strong view outlier scores (Eq. 9)."""
    o_strong = o_strong.float()
    o_weak = torch.clamp(o_weak.detach().float(), 1e-7, 1.0 - 1e-7)

    loss = F.mse_loss(o_strong, o_weak, reduction='none')
    if loss.dim() > 1:
        loss = loss.mean(dim=1, keepdim=True)

    if mask is None:
        return loss.mean()
    if mask.dim() == 1:
        mask = mask.view(-1, 1)
    return (loss * mask.float()).mean()


def compute_open_logits(z, o, agg='lse', T=1.0):
    """Build (K+1)-way open-set logits from classifier logits z and outlier scores o (Eq. 2-4).

    ID logits:  (1 - o_k) * z_k
    OOD logit:  aggregation of o_k * z_k ('lse' with temperature T is the default).
    """
    dtype_org = z.dtype
    z = z.float()
    o = o.float()
    weighted_scores = z * o

    if agg == 'lse':
        v_ood = torch.logsumexp(weighted_scores / T, dim=1, keepdim=True)
    elif agg == 'sum':
        v_ood = weighted_scores.sum(dim=1, keepdim=True)
    elif agg == 'mean':
        v_ood = weighted_scores.mean(dim=1, keepdim=True)
    elif agg == 'max':
        v_ood = weighted_scores.max(dim=1, keepdim=True).values
    else:
        raise ValueError(f"Unsupported aggregation: '{agg}'. Choose from lse, sum, mean, max.")

    v_id = z * (1 - o)
    return torch.cat([v_id, v_ood], dim=1).to(dtype_org)
