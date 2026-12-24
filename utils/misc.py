import logging
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
from torchmetrics.functional import accuracy, f1_score, recall, precision

from utils.losses import compute_open_logits

logger = logging.getLogger(__name__)

__all__ = ['AverageMeter', 'compute_roc', 'roc_id_ood', 'test', 'test_ood']


class AverageMeter(object):
    """Computes and stores the average and current value
       Imported from https://github.com/pytorch/examples/blob/master/imagenet/main.py#L247-L262
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        if val is not None:
            self.val = val
            self.sum += val * n
            self.count += n
            self.avg = self.sum / self.count


def compute_roc(unk_all, label_all, num_known):
    Y_test = np.zeros(unk_all.shape[0])
    Y_test[np.where(label_all >= num_known)[0]] = 1
    return roc_auc_score(Y_test, unk_all)


def roc_id_ood(score_id, score_ood):
    id_all = np.r_[score_id, score_ood]
    Y_test = np.zeros(score_id.shape[0] + score_ood.shape[0])
    Y_test[score_id.shape[0]:] = 1
    return roc_auc_score(Y_test, id_all)


@torch.no_grad()
def _inference(args, loader, model):
    """Run the model over a loader and collect every score used for evaluation."""
    model.eval()
    out = {k: [] for k in ['target', 'pred_close', 'pred_open', 'msp', 'unk']}
    if not args.no_progress:
        loader = tqdm(loader)
    for inputs, targets in loader:
        inputs = inputs.to(args.device)
        targets = targets.to(args.device).clone()
        targets[targets >= args.num_classes] = args.num_classes

        z, o = model(inputs)
        msp, pred_close = F.softmax(z, dim=1).max(dim=1)
        p_open = torch.softmax(compute_open_logits(z, o, args.agg, args.T_lse), dim=1)

        out['target'].append(targets)
        out['pred_close'].append(pred_close)
        out['pred_open'].append(p_open.argmax(dim=1))      # (K+1)-way prediction
        out['msp'].append(msp)                             # maximum softmax probability
        out['unk'].append(p_open[:, -1])                   # p(K+1 | x)
    if not args.no_progress:
        loader.close()
    return {k: torch.cat(v) for k, v in out.items()}


def _open_metrics(pred, target, K):
    """Macro (K+1)-way metrics and binary OOD-class metrics on the (K+1)-way prediction."""
    kw = dict(task='multiclass', num_classes=K + 1, average='macro')
    p_ood, t_ood = (pred == K).long(), (target == K).long()
    return {
        'acc_open_macro': accuracy(pred, target, **kw).item(),
        'f1_open': f1_score(pred, target, **kw).item(),
        'recall_open': recall(pred, target, **kw).item(),
        'precision_open': precision(pred, target, **kw).item(),
        'f1_ood': f1_score(p_ood, t_ood, task='binary').item(),
        'recall_ood': recall(p_ood, t_ood, task='binary').item(),
        'precision_ood': precision(p_ood, t_ood, task='binary').item(),
    }


def test(args, test_loader, model, val=False):
    """Evaluate on the ID test set (with seen OOD). Returns closed acc if val=True, else a metric dict."""
    K = args.num_classes
    r = _inference(args, test_loader, model)
    target = r['target']
    known = target < K

    # closed-set accuracy on ID samples
    closed_acc = (r['pred_close'][known] == target[known]).float().mean().item() * 100
    logger.info("Closed acc: {:.3f}".format(closed_acc))
    if val:
        return closed_acc

    # closed-set prediction, rejected as OOD when the (K+1)-way prediction is K+1
    pred_final = r['pred_close'].clone()
    pred_final[r['pred_open'] == K] = K
    overall_acc = (pred_final == target).float().mean().item() * 100
    unk_acc = (pred_final[~known] == K).float().mean().item() if (~known).any() else 0.

    label = target.cpu().numpy()
    unk, msp = r['unk'].cpu().numpy(), r['msp'].cpu().numpy()
    res = {
        'closed_acc': closed_acc,
        'overall_acc': overall_acc,
        'unk_acc': unk_acc,
        'roc': compute_roc(unk, label, K),
        'roc_softm': compute_roc(-msp, label, K),
    }
    res.update(_open_metrics(r['pred_open'], target, K))

    # ID-only scores, reused when evaluating against unseen OOD datasets
    idx = known.cpu().numpy()
    res['id'] = {'unk': unk[idx], 'msp': msp[idx],
                 'target': target[known], 'pred_open': r['pred_open'][known]}

    for k in ['overall_acc', 'unk_acc', 'roc', 'roc_softm',
              'acc_open_macro', 'f1_open', 'recall_open', 'precision_open',
              'f1_ood', 'recall_ood', 'precision_ood']:
        logger.info("{}: {:.3f}".format(k, res[k]))
    return res


def test_ood(args, id_res, test_loader, model):
    """Evaluate ID test samples vs. an unseen OOD dataset. id_res = test(...)['id']."""
    K = args.num_classes
    r = _inference(args, test_loader, model)
    pred = torch.cat([id_res['pred_open'], r['pred_open']])
    target = torch.cat([id_res['target'], torch.full_like(r['pred_open'], K)])

    res = {
        'roc': roc_id_ood(id_res['unk'], r['unk'].cpu().numpy()),
        'roc_softm': roc_id_ood(-id_res['msp'], -r['msp'].cpu().numpy()),
        'overall_acc': (pred == target).float().mean().item() * 100,
    }
    res.update(_open_metrics(pred, target, K))
    return res
