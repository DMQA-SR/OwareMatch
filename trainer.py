import logging
import time
import copy
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torch.cuda import amp
from torch.utils.data import DataLoader, RandomSampler
from torch.utils.data.distributed import DistributedSampler
from dataset import TransformOpenMatch, cifar10_mean, cifar10_std, \
    cifar100_std, cifar100_mean, normal_mean, \
    normal_std, TransformFixMatch_Imagenet_Weak

from utils.losses import binary_ova_loss, detector_consistency_loss, binary_entropy_minimization, compute_open_logits
from utils import AverageMeter, save_checkpoint, test, make_description

logger = logging.getLogger(__name__)
best_acc = 0
best_acc_val = 0

def train(args, labeled_trainloader, unlabeled_dataset, test_loader, val_loader,
          ood_loaders, model, optimizer, ema_model, scheduler):

    global best_acc
    global best_acc_val
    logger.info('training start')
    
    scaler = amp.GradScaler(enabled=args.amp)
    
    test_accs = []

    if args.world_size > 1:
        labeled_epoch = 0
        unlabeled_epoch = 0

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

                  
    output_args = {}
    output_args['epochs'] = args.epochs

    model.train()

    if args.dataset == 'cifar10':
        mean = cifar10_mean
        std = cifar10_std
        func_trans = TransformOpenMatch
    elif args.dataset == 'cifar100':
        mean = cifar100_mean
        std = cifar100_std
        func_trans = TransformOpenMatch
    elif 'imagenet' in args.dataset:
        mean = normal_mean
        std = normal_std
        func_trans = TransformFixMatch_Imagenet_Weak

    labeled_dataset = copy.deepcopy(labeled_trainloader.dataset)
    labeled_dataset.transform = func_trans(mean=mean, std=std)
    train_sampler = RandomSampler if args.local_rank == -1 else DistributedSampler

    labeled_trainloader = DataLoader(
        labeled_dataset,
        sampler=train_sampler(labeled_dataset, replacement=True),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        drop_last=True)
    
    unlabeled_trainloader = DataLoader(unlabeled_dataset,
                                       sampler=train_sampler(unlabeled_dataset),
                                       batch_size=int(args.batch_size * args.mu),
                                       num_workers=args.num_workers,
                                       drop_last=True)
    
    log_keys = ['batch_time', 'data_time', 'mean_mask', 'Lx', 'Lo', 'Lu', 'Lcon', 'Lent']
    
    labeled_iter = iter(labeled_trainloader)
    unlabeled_iter = iter(unlabeled_trainloader)

    end = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        log_dict = {'epoch':epoch+1}
        log_dict.update({k:AverageMeter() for k in log_keys})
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
            except:
                labeled_iter = iter(labeled_trainloader)
                (inputs_x, inputs_x_s, _), targets_x = next(labeled_iter)
            try:
                (inputs_u_w, inputs_u_s, _), targets_u_gt = next(unlabeled_iter)
                targets_u_gt[targets_u_gt >= args.num_classes] = args.num_classes
            except:
                unlabeled_iter = iter(unlabeled_trainloader)
                (inputs_u_w, inputs_u_s, _), targets_u_gt = next(unlabeled_iter)
                targets_u_gt[targets_u_gt >= args.num_classes] = args.num_classes

            batch_dict['data_time'] = time.time() - end
            
            with amp.autocast():
                b_size = inputs_x.shape[0]
                u_size = inputs_u_w.shape[0]
                
                targets_x = targets_x.to(args.device).long()
                targets_u_gt = targets_u_gt.to(args.device).long()
                
                inputs = torch.cat([inputs_x, inputs_x_s, inputs_u_w, inputs_u_s], 0).to(args.device)
                logits, o_scores = model(inputs)
                
                logits_x_w = logits[:b_size]
                o_x_w = o_scores[:b_size]
                
                logits_u_w = logits[2*b_size : 2*b_size + u_size]
                logits_u_s = logits[2*b_size + u_size :]
                o_u_w = o_scores[2*b_size : 2*b_size + u_size]
                o_u_s = o_scores[2*b_size + u_size :]
                
                ## 1. Labeled Loss (Supervised)
                # Classifier: CE Loss
                Lx = F.cross_entropy(logits_x_w, targets_x, reduction='mean')
                
                # Detector: Binary OVA Loss
                Lo = binary_ova_loss(o_x_w, targets_x, args.num_classes)
                
                with torch.no_grad():
                    
                    logits_uw_open = compute_open_logits(logits_u_w.detach(), o_u_w.detach())
                    pseudo_label = torch.softmax(logits_uw_open, dim=1)
                    max_prob, targets_u_pred = pseudo_label.max(dim=1)
                    
                    mask = max_prob.ge(args.threshold).float()
                    
                    if mask.sum() > 0:
                        correct = torch.eq(targets_u_pred[mask.bool()], targets_u_gt[mask.bool()]).sum().item()
                        PLacc.update(correct / mask.sum().item(), mask.sum().item())
                        
                        is_ood = (targets_u_pred == args.num_classes)
                        pl_id_mask = (mask.bool() & ~is_ood)
                        if pl_id_mask.sum() > 0:
                            correct = torch.eq(targets_u_pred[pl_id_mask.bool()], targets_u_gt[pl_id_mask.bool()]).sum().item()
                            PLacc_ID.update(correct / pl_id_mask.sum().item(), pl_id_mask.sum().item())
                    
                logits_us_open = compute_open_logits(logits_u_s, o_u_w.detach())
                L_u = (F.cross_entropy(logits_us_open,
                                        targets_u_pred,
                                        reduction='none') * mask).mean()

                L_con = detector_consistency_loss(o_u_s, o_u_w, mask)
                
                if args.start_ent <= epoch:
                    L_ent = binary_entropy_minimization(o_u_w, mask)
                else:
                    L_ent = torch.zeros(1).mean()
                    
                loss = Lx  + args.lambda_u * L_u + args.lambda_con * L_con + args.lambda_ent * L_ent
                
                batch_dict['Lx'] = Lx.item()
                batch_dict['Lo'] = Lo.item()
                batch_dict['Lu'] = L_u.item()
                batch_dict['Lcon'] = L_con.item()
                batch_dict['Lent'] = L_ent.item()
                batch_dict['mean_mask'] = mask.mean().item()
                
            scaler.scale(loss).backward()
            
            scaler.step(optimizer)
            scaler.update()
            if args.opt != 'adam':
                scheduler.step()
            if args.use_ema:
                ema_model.update(model)
            model.zero_grad()
            
            batch_dict['batch_time'] = time.time() - end
            end = time.time()
            
            for k,v in log_dict.items():
                if type(v) == AverageMeter:
                    v.update(batch_dict[k]) 
            
            output_args["batch"] = batch_idx
            output_args["Lx"] = log_dict['Lx'].avg
            output_args["Lo"] = log_dict['Lo'].avg
            output_args["Lu"] = log_dict['Lu'].avg
            output_args["Lcon"] = log_dict['Lcon'].avg
            output_args["Lent"] = log_dict['Lent'].avg
            output_args["mean_mask"] = log_dict['mean_mask'].avg
            output_args["PLacc"] = PLacc.avg
            output_args["PLacc_ID"] = PLacc_ID.avg
            output_args["lr"] = [group["lr"] for group in optimizer.param_groups][0]
            
            if not args.no_progress:
                p_bar.set_description(default_out.format(**output_args))
                p_bar.update()

        if not args.no_progress:
            p_bar.close()

        # logging
        log_dict['PLacc'] = PLacc
        log_dict['PLacc_ID'] = PLacc_ID
        logger.info(make_description(log_dict, prefix='[Train] '))
        for num, (k,v) in enumerate(log_dict.items()):
            if k != 'epoch':
                args.writer.add_scalar(f'Epoch_History/{num}.{k}',v.avg, epoch+1)
        
        if args.use_ema:
            test_model = ema_model.ema
        else:
            test_model = model

        if args.local_rank in [-1, 0]:

            val_acc = test(args, val_loader, test_model, val=True)

            test_loss, test_acc_close, test_overall, \
            test_unk, test_roc, test_roc_softm, test_id \
                = test(args, test_loader, test_model)
                
            args.writer.add_scalar('test/1.test_acc_close', test_acc_close, epoch+1)
            args.writer.add_scalar('test/2.test_acc_all', test_overall, epoch+1)
            args.writer.add_scalar('test/3.unk_acc', test_unk, epoch+1)
            args.writer.add_scalar('test/4.roc', test_roc, epoch+1)
            args.writer.add_scalar('test/5.roc_softm', test_roc_softm, epoch+1)

            is_best = val_acc > best_acc_val
            best_acc_val = max(val_acc, best_acc_val)
            if is_best:
                overall_test = test_overall
                close_test = test_acc_close
                unk_test = test_unk
                roc_test = test_roc
                roc_softm_test = test_roc_softm
            model_to_save = model.module if hasattr(model, "module") else model
            if args.use_ema:
                ema_to_save = ema_model.ema.module if hasattr(
                    ema_model.ema, "module") else ema_model.ema

            save_checkpoint({
                'epoch': epoch + 1,
                'state_dict': model_to_save.state_dict(),
                'ema_state_dict': ema_to_save.state_dict() if args.use_ema else None,
                'acc close': test_acc_close,
                'acc overall': test_overall,
                'unk': test_unk,
                'best_acc': best_acc,
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
            }, is_best, args.save_dir)
            test_accs.append(test_acc_close)
            logger.info('Best val closed acc: {:.3f}'.format(best_acc_val))
            logger.info('Test closed acc: {:.3f}'.format(close_test))
            logger.info('Test overall acc: {:.3f}'.format(overall_test))
            logger.info('Test unk acc: {:.3f}'.format(unk_test))
            logger.info('Test roc: {:.3f}'.format(roc_test))
            logger.info('Test roc soft: {:.3f}'.format(roc_softm_test))
            logger.info('Mean top-1 acc: {:.3f}\n'.format(
                np.mean(test_accs[-20:])))

    if args.local_rank in [-1, 0]:
        args.writer.close()


