import logging
import time
import copy
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torch.cuda import amp
from torch.utils.data import DataLoader, RandomSampler
from dataset import TransformOpenMatch, cifar10_mean, cifar10_std, \
    cifar100_std, cifar100_mean, normal_mean, \
    normal_std, TransformFixMatch_Imagenet_Weak

from utils.losses import binary_ova_loss, detector_consistency_loss, binary_entropy_minimization, compute_open_logits
from utils import AverageMeter, save_checkpoint, test, make_description

logger = logging.getLogger(__name__)
best_acc_val = 0


def train(args, labeled_trainloader, unlabeled_dataset, test_loader, val_loader,
          model, optimizer, ema_model, scheduler):

    global best_acc_val
    logger.info('training start')

    scaler = amp.GradScaler(enabled=args.amp)
    num_classes = args.num_classes
    test_accs = []

    default_out = "Epoch:{epoch}/{epochs}. " \
                  "LR:{lr:.4f}. " \
                  "Lx:{Lx:.4f}. " \
                  "Lo:{Lo:.4f}. " \
                  "Lu:{Lu:.4f}. " \
                  "Lcon:{Lcon:.4f}. " \
                  "Lent:{Lent:.4f}. " \
                  "M:{mean_mask:.4f}. " \
                  "PLacc:{PLacc:.4f}. " \
                  "PLacc_ID:{PLacc_ID:.4f}. "
                  
    output_args = {'epochs': args.epochs}

    model.train()

    if args.dataset == 'cifar10':
        mean, std, func_trans = cifar10_mean, cifar10_std, TransformOpenMatch
    elif args.dataset == 'cifar100':
        mean, std, func_trans = cifar100_mean, cifar100_std, TransformOpenMatch
    elif args.dataset == 'imagenet':
        mean, std, func_trans = normal_mean, normal_std, TransformFixMatch_Imagenet_Weak

    labeled_dataset = copy.deepcopy(labeled_trainloader.dataset)
    labeled_dataset.transform = func_trans(mean=mean, std=std)

    labeled_trainloader = DataLoader(
        labeled_dataset,
        sampler=RandomSampler(labeled_dataset, replacement=True),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        drop_last=True)
    unlabeled_trainloader = DataLoader(
        unlabeled_dataset,
        sampler=RandomSampler(unlabeled_dataset),
        batch_size=int(args.batch_size * args.mu),
        num_workers=args.num_workers,
        drop_last=True)

    log_keys = ['batch_time', 'data_time', 'mean_mask', 'Lx', 'Lo', 'Lu', 'Lcon', 'Lent']

    labeled_iter = iter(labeled_trainloader)
    unlabeled_iter = iter(unlabeled_trainloader)

    end = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        log_dict = {'epoch': epoch + 1}
        log_dict.update({k: AverageMeter() for k in log_keys})
        PLacc = AverageMeter()
        PLacc_ID = AverageMeter()

        output_args["epoch"] = epoch + 1
        if not args.no_progress:
            p_bar = tqdm(range(args.eval_step))

        for batch_idx in range(args.eval_step):
            batch_dict = {}
            ## Data loading
            try:
                (inputs_x, inputs_x_s, _), targets_x = next(labeled_iter)
            except StopIteration:
                labeled_iter = iter(labeled_trainloader)
                (inputs_x, inputs_x_s, _), targets_x = next(labeled_iter)
            try:
                (inputs_u_w, inputs_u_s, _), targets_u_gt = next(unlabeled_iter)
            except StopIteration:
                unlabeled_iter = iter(unlabeled_trainloader)
                (inputs_u_w, inputs_u_s, _), targets_u_gt = next(unlabeled_iter)
            # ground-truth of unlabeled data is used only for logging pseudo-label accuracy
            targets_u_gt[targets_u_gt >= num_classes] = num_classes
            batch_dict['data_time'] = time.time() - end

            with amp.autocast(enabled=args.amp):
                b_size = inputs_x.shape[0]
                u_size = inputs_u_w.shape[0]

                targets_x = targets_x.to(args.device).long()
                targets_u_gt = targets_u_gt.to(args.device).long()

                inputs = torch.cat([inputs_x, inputs_x_s, inputs_u_w, inputs_u_s], 0).to(args.device)
                logits, o_scores = model(inputs)

                logits_x = logits[:2 * b_size]
                o_x = o_scores[:2 * b_size]
                logits_u_w = logits[2 * b_size: 2 * b_size + u_size]
                logits_u_s = logits[2 * b_size + u_size:]
                o_u_w = o_scores[2 * b_size: 2 * b_size + u_size]
                o_u_s = o_scores[2 * b_size + u_size:]

                ## 1. Labeled loss: classifier CE + detector OVA (Eq. 1)
                Lx = F.cross_entropy(logits_x, targets_x.repeat(2), reduction='mean')
                Lo = binary_ova_loss(o_x, targets_x.repeat(2), num_classes)

                ## 2. Open-set pseudo-labels from the weak view (Eq. 2-4)
                with torch.no_grad():
                    logits_uw_open = compute_open_logits(logits_u_w.detach(), o_u_w.detach(),
                                                         args.agg, args.T_lse)
                    pseudo_label = torch.softmax(logits_uw_open, dim=1)
                    max_prob, targets_u_pred = pseudo_label.max(dim=1)
                    mask = max_prob.ge(args.threshold).float()

                    if mask.sum() > 0:
                        correct = torch.eq(targets_u_pred[mask.bool()], targets_u_gt[mask.bool()]).sum().item()
                        PLacc.update(correct / mask.sum().item(), mask.sum().item())

                        pl_id_mask = mask.bool() & (targets_u_pred != num_classes)
                        if pl_id_mask.sum() > 0:
                            correct = torch.eq(targets_u_pred[pl_id_mask], targets_u_gt[pl_id_mask]).sum().item()
                            PLacc_ID.update(correct / pl_id_mask.sum().item(), pl_id_mask.sum().item())

                ## 3. Unlabeled losses
                # OOD-aware consistency regularization (Eq. 7)
                logits_us_open = compute_open_logits(logits_u_s, o_u_w.detach(), args.agg, args.T_lse)
                L_u = (F.cross_entropy(logits_us_open, targets_u_pred, reduction='none') * mask).mean()
                # detector soft consistency (Eq. 9)
                L_con = detector_consistency_loss(o_u_s, o_u_w, mask)
                # detector entropy minimization after E_start (Eq. 10)
                if args.start_ent <= epoch:
                    L_ent = binary_entropy_minimization(o_u_w, mask)
                else:
                    L_ent = torch.zeros(1).mean()

                loss = Lx + Lo + args.lambda_u * L_u + args.lambda_con * L_con + args.lambda_ent * L_ent

                batch_dict['Lx'] = Lx.item()
                batch_dict['Lo'] = Lo.item()
                batch_dict['Lu'] = L_u.item()
                batch_dict['Lcon'] = L_con.item()
                batch_dict['Lent'] = L_ent.item()
                batch_dict['mean_mask'] = mask.mean().item()

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            scaler.step(optimizer)
            scaler.update()
            if args.opt != 'adam':
                scheduler.step()
            if args.use_ema:
                ema_model.update(model)
            model.zero_grad()

            batch_dict['batch_time'] = time.time() - end
            end = time.time()

            for k, v in log_dict.items():
                if type(v) == AverageMeter:
                    v.update(batch_dict[k])

            output_args.update({k: log_dict[k].avg for k in ['Lx', 'Lo', 'Lu', 'Lcon', 'Lent', 'mean_mask']})
            output_args.update({
                "batch": batch_idx,
                "PLacc": PLacc.avg,
                "PLacc_ID": PLacc_ID.avg,
                "lr": [group["lr"] for group in optimizer.param_groups][0],
            })

            if not args.no_progress:
                p_bar.set_description(default_out.format(**output_args))
                p_bar.update()

        if not args.no_progress:
            p_bar.close()

        # logging
        log_dict['PLacc'] = PLacc
        log_dict['PLacc_ID'] = PLacc_ID
        logger.info(make_description(log_dict, prefix='[Train] '))
        for num, (k, v) in enumerate(log_dict.items()):
            if k != 'epoch':
                args.writer.add_scalar(f'Epoch_History/{num}.{k}', v.avg, epoch + 1)

        test_model = ema_model.ema if args.use_ema else model

        val_acc = test(args, val_loader, test_model, val=True)
        res = test(args, test_loader, test_model)

        args.writer.add_scalar('test/1.test_acc_close', res['closed_acc'], epoch + 1)
        args.writer.add_scalar('test/2.test_acc_all', res['overall_acc'], epoch + 1)
        args.writer.add_scalar('test/3.unk_acc', res['unk_acc'], epoch + 1)
        args.writer.add_scalar('test/4.roc', res['roc'], epoch + 1)
        args.writer.add_scalar('test/5.roc_softm', res['roc_softm'], epoch + 1)

        # model_best_val.pth.tar: best closed-set validation accuracy
        is_best = val_acc > best_acc_val
        best_acc_val = max(val_acc, best_acc_val)
        if is_best:
            best_res = res

        # checkpoint.pth.tar is overwritten every epoch (for resume)
        save_checkpoint({
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'ema_state_dict': ema_model.ema.state_dict() if args.use_ema else None,
            'acc close': res['closed_acc'],
            'acc overall': res['overall_acc'],
            'unk': res['unk_acc'],
            'best_acc_val': best_acc_val,
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
        }, is_best, args.save_dir)

        test_accs.append(res['closed_acc'])
        logger.info('Best val closed acc: {:.3f}'.format(best_acc_val))
        logger.info('Best Test overall acc: {:.3f}'.format(best_res['overall_acc']))
        logger.info('Best Test roc: {:.3f}'.format(best_res['roc']))
        logger.info('Mean top-1 acc: {:.3f}\n'.format(np.mean(test_accs[-20:])))

    args.writer.close()
