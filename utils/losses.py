import torch
import torch.nn.functional as F
import warnings
warnings.filterwarnings(action='ignore')

__all__ = ['binary_ova_loss','detector_consistency_loss','binary_entropy_minimization','compute_open_logits']

def binary_ova_loss(o, label, num_classes):
    o = o.float()

    target = torch.zeros_like(o)
    target.scatter_(1, label.view(-1, 1), 1.0)
    
    pos_weight = num_classes - 1

    eps = 1e-4
    o = torch.clamp(o, eps, 1.0 - eps)
    
    loss_pos = - target * torch.log(1 - o) * pos_weight
    
    loss_neg = - (1 - target) * torch.log(o)
    
    loss = loss_pos + loss_neg
    
    Lo = loss.mean(dim=1).mean()

    return Lo

def binary_entropy_minimization(o, mask=None):
    o = o.float()
    eps = 1e-7
    o = torch.clamp(o, eps, 1.0 - eps)
    
    entropy = - (o * torch.log(o) + (1 - o) * torch.log(1 - o))

    if mask is None:
        mask = torch.ones_like(o)
    
    if mask.dim() == 1: mask = mask.view(-1, 1)
    
    loss = (entropy * mask).mean()
    
    return loss

def detector_consistency_loss(o_strong, o_weak, mask):

    o_strong = o_strong.float()
    o_weak = o_weak.detach().float()

    eps = 1e-7
    o_weak = torch.clamp(o_weak, eps, 1.0 - eps)

    loss = F.mse_loss(o_strong, o_weak, reduction='none')
    
    if loss.dim() > 1: 
        loss = loss.mean(dim=1, keepdim=True)
    
    if mask is None:
        return loss.mean()
    else:
        if mask.dim() == 1: mask = mask.view(-1, 1)
        mask = mask.float()
        
        return (loss * mask).mean()

def compute_open_logits(z, o):

    dtype_org = z.dtype
    z = z.float()
    o = o.float()

    weighted_scores = (z * o)
    
    v_ood_raw = torch.logsumexp(weighted_scores, dim=1, keepdim=True)
    
    eps_log = torch.tensor(1e-7).log().to(z.device)
    v_ood = torch.logaddexp(v_ood_raw, eps_log)
    
    v_id = z * (1 - o)
    
    v_final = torch.cat([v_id, v_ood], dim=1)
    
    return v_final.to(dtype_org)