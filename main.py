import logging
logging.disable(logging.DEBUG)
logger = logging.getLogger(__name__)

import os
import torch
from utils.logger import setup_logging
from torch.utils.tensorboard import SummaryWriter
from utils import set_model_config, \
    set_dataset, set_models, set_parser, \
    set_seed
from eval import eval_model
from trainer import train

logger = logging.getLogger(__name__)

def main():
    args = set_parser()

    args.save_dir = os.path.join(args.out, f"{args.dataset}_{args.num_labeled}@seed{args.seed}")
    if args.dataset == 'cifar100':
        args.save_dir+=f"@num_super_{args.num_super}"
        
    setup_logging(output=args.save_dir)
    
    global best_acc
    global best_acc_val

    if args.local_rank == -1:
        device = torch.device('cuda', args.gpu_id)
        args.world_size = 1
        args.n_gpu = torch.cuda.device_count()
    else:
        torch.cuda.set_device(args.local_rank)
        device = torch.device('cuda', args.local_rank)
        torch.distributed.init_process_group(backend='nccl')
        args.world_size = torch.distributed.get_world_size()
        args.n_gpu = 1
    args.device = device
    
    logger.warning(
        f"Process rank: {args.local_rank}, "
        f"device: {args.device}, "
        f"n_gpu: {args.n_gpu}, "
        f"distributed training: {bool(args.local_rank != -1)}, "
        f"16-bits training: {args.amp}",)
    logger.info(dict(args._get_kwargs()))
    if args.seed is not None:
        set_seed(args)
    if args.local_rank in [-1, 0]:
        os.makedirs(args.out, exist_ok=True)
    args.writer = SummaryWriter(os.path.join(args.save_dir,'logs'))
    set_model_config(args)

    if args.local_rank not in [-1, 0]:
        torch.distributed.barrier()

    labeled_trainloader, unlabeled_dataset, test_loader, val_loader, ood_loaders \
        = set_dataset(args)

    model, optimizer, scheduler = set_models(args)
    logger.info(f"Model : {args.arch}")
    logger.info("Total params: {:.2f}M".format(
        sum(p.numel() for p in model.parameters()) / 1e6))

    if args.use_ema:
        from models.ema import ModelEMA
        ema_model = ModelEMA(args, model, args.ema_decay)
    args.start_epoch = 0
    
    ckpt_dir = os.path.join(args.save_dir,'checkpoint.pth.tar')
    
    if os.path.isfile(ckpt_dir):
        checkpoint = torch.load(ckpt_dir, map_location='cpu')
        if checkpoint['epoch'] == args.epochs and not args.eval_only:
            return print(f'{args.save_dir} experiment is already done...')
        else:
            args.resume = True
            
    if args.resume and not args.eval_only:
        logger.info("==> Resuming from checkpoint..")
        assert os.path.isfile(
            ckpt_dir), "Error: no checkpoint directory found!"
        
        best_acc = checkpoint['best_acc']
        args.start_epoch = checkpoint['epoch']
        model.load_state_dict(checkpoint['state_dict'])
        if args.use_ema:
            ema_model.ema.load_state_dict(checkpoint['ema_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])

    if args.local_rank != -1:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.local_rank],
            output_device=args.local_rank, find_unused_parameters=True)

    model.zero_grad()
    if not args.eval_only:
        logger.info("***** Running training *****")
        logger.info(f"  Method = SafeMatch")
        logger.info(f"  Task = {args.dataset}@{args.num_labeled}")
        logger.info(f"  Num Epochs = {args.epochs}")
        logger.info(f"  Batch size per GPU = {args.batch_size}")
        logger.info(f"  Total train batch size = {args.batch_size*args.world_size}")
        logger.info(f"  Total unlabeled train batch size = {args.batch_size*args.world_size*args.mu}")
        logger.info(f"  Total optimization steps = {args.total_steps}")
        train(args, labeled_trainloader, unlabeled_dataset, test_loader, val_loader,
              ood_loaders, model, optimizer, ema_model, scheduler)

    best_dir = os.path.join(args.save_dir,'model_best.pth.tar')
    logger.info("==> Loading best model params from checkpoint..")
    assert os.path.isfile(
        best_dir), "Error: no checkpoint directory found!"
    best_checkpoint = torch.load(best_dir, map_location='cpu')
    model.load_state_dict(best_checkpoint['state_dict'])
    if args.use_ema:
        ema_model.ema.load_state_dict(best_checkpoint['ema_state_dict'])
    logger.info("***** Running Evaluation *****")
    logger.info(f"  Method = OwareMatch")
    logger.info(f"  Task = {args.dataset}@{args.num_labeled}")
    eval_model(args, test_loader, val_loader, 
               ood_loaders, model, ema_model, best_checkpoint["epoch"])
    
if __name__ == '__main__':
    main()