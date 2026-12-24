import os
import math
import random
import shutil
import logging
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from torch.optim.lr_scheduler import LambdaLR

from utils.misc import AverageMeter
from dataset.cifar import DATASET_GETTERS, get_ood

logger = logging.getLogger(__name__)

__all__ = ['create_model', 'set_model_config',
           'set_dataset', 'set_models',
           'save_checkpoint', 'set_seed', 'make_description']


def create_model(args):
    if args.arch == 'wideresnet':
        import models.wideresnet as models
        model = models.build_wideresnet(depth=args.model_depth,
                                        widen_factor=args.model_width,
                                        dropout=0,
                                        num_classes=args.num_classes)
    elif args.arch == 'resnet':
        import models.resnet_imagenet as models
        model = models.resnet18(num_classes=args.num_classes)
    else:
        raise NotImplementedError(args.arch)
    return model


def set_model_config(args):
    if args.dataset in ['cifar10', 'cifar100']:
        args.model_depth = 28
        args.model_width = 2
    if args.dataset == 'cifar100':
        args.num_classes = 55
    elif args.dataset == 'imagenet':
        args.num_classes = 20

    args.image_size = (32, 32, 3)
    if args.dataset == 'cifar10':
        args.ood_data = ['svhn', 'cifar100', 'lsun', 'imagenet', 'places365', 'inaturalist', 'sun']
    elif args.dataset == 'cifar100':
        args.ood_data = ['cifar10', 'svhn', 'lsun', 'imagenet', 'places365', 'inaturalist', 'sun']
    elif args.dataset == 'imagenet':
        args.ood_data = ['lsun', 'dtd', 'cub', 'flowers102', 'caltech_256',
                         'stanford_dogs', 'places365', 'inaturalist', 'sun']
        args.image_size = (224, 224, 3)


def set_dataset(args):
    labeled_dataset, unlabeled_dataset, test_dataset, val_dataset = \
        DATASET_GETTERS[args.dataset](args)

    persistent_workers = args.num_workers > 0
    loader_kwargs = dict(batch_size=args.batch_size,
                         num_workers=args.num_workers,
                         pin_memory=args.pin_memory,
                         persistent_workers=persistent_workers)

    ood_loaders = {}
    for ood in args.ood_data:
        try:
            ood_dataset = get_ood(ood, args.dataset, args.root, image_size=args.image_size)
        except Exception as e:
            logger.warning(f"Skip unseen OOD dataset '{ood}': {e}")
            continue
        ood_loaders[ood] = DataLoader(ood_dataset, **loader_kwargs)

    labeled_trainloader = DataLoader(
        labeled_dataset,
        sampler=RandomSampler(labeled_dataset),
        drop_last=True,
        **loader_kwargs)
    test_loader = DataLoader(
        test_dataset,
        sampler=SequentialSampler(test_dataset),
        **loader_kwargs)
    val_loader = DataLoader(
        val_dataset,
        sampler=SequentialSampler(val_dataset),
        **loader_kwargs)

    return labeled_trainloader, unlabeled_dataset, \
        test_loader, val_loader, ood_loaders


def get_cosine_schedule_with_warmup(optimizer,
                                    num_warmup_steps,
                                    num_training_steps,
                                    num_cycles=7./16.,
                                    last_epoch=-1):
    def _lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        no_progress = float(current_step - num_warmup_steps) / \
            float(max(1, num_training_steps - num_warmup_steps))
        return max(0., math.cos(math.pi * num_cycles * no_progress))

    return LambdaLR(optimizer, _lr_lambda, last_epoch)


def set_models(args):
    model = create_model(args)
    model.to(args.device)

    no_decay = ['bias', 'bn']
    grouped_parameters = [
        {'params': [p for n, p in model.named_parameters() if not any(
            nd in n for nd in no_decay)], 'weight_decay': args.wdecay},
        {'params': [p for n, p in model.named_parameters() if any(
            nd in n for nd in no_decay)], 'weight_decay': 0.0}
    ]
    if args.opt == 'sgd':
        optimizer = optim.SGD(grouped_parameters, lr=args.lr,
                              momentum=0.9, nesterov=args.nesterov)
    elif args.opt == 'adam':
        optimizer = optim.Adam(grouped_parameters, lr=args.lr)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer, args.warmup, args.total_steps)

    return model, optimizer, scheduler


def save_checkpoint(state, is_best, checkpoint, filename='checkpoint.pth.tar'):
    filepath = os.path.join(checkpoint, filename)
    torch.save(state, filepath)
    if is_best:
        shutil.copyfile(filepath, os.path.join(checkpoint, filename))


def set_seed(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.n_gpu > 0:
        torch.cuda.manual_seed_all(args.seed)


def make_description(args_dict: dict, prefix=""):
    str_list = []
    for arg_name, arg in args_dict.items():
        if type(arg) == AverageMeter:
            arg = arg.avg
        if type(arg) == float:
            arg = round(arg, 4) if arg < 10 else round(arg, 2)
        str_list.append(f'{arg_name} : {arg}')
    return prefix + ' | '.join(str_list)
