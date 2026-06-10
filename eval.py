import logging, os
import pandas as pd
from utils import test, test_ood

logger = logging.getLogger(__name__)
best_acc = 0
best_acc_val = 0
    
def eval_model(args, test_loader, val_loader, ood_loaders, model, ema_model, best_epoch):

    global best_acc
    global best_acc_val
    model.eval()
    
    result_dict = {'dataset':args.dataset,
                   'seed':args.seed,
                   'best_epoch':best_epoch}
    if args.use_ema:
        test_model = ema_model.ema
    else:
        test_model = model
    epoch = 0
    if args.local_rank in [-1, 0]:
        val_acc = test(args, val_loader, test_model, val=True)
        test_loss, test_acc_close, test_overall, \
            test_unk, test_roc, test_roc_softm, test_id \
            = test(args, test_loader, test_model)
        test_dict={'ACC':test_acc_close,
                   'ACC_open':test_overall,
                   'ROC':test_roc,
                   'ROC_fc':test_roc_softm}
        result_dict.update(test_dict)
    
        for ood in ood_loaders.keys():
            if ood_loaders[ood] is not None:
                roc_ood  = test_ood(args, test_id, ood_loaders[ood], test_model)
                logger.info("ROC vs {ood}: {roc:.3f}".format(ood=ood, roc=roc_ood))
                result_dict[f'ROC_{ood}']=roc_ood
            
        overall_valid = test_overall
        unk_valid = test_unk
        roc_valid = test_roc
        roc_softm_valid = test_roc_softm
        logger.info('validation closed acc: {:.3f}'.format(val_acc))
        logger.info('test closed acc: {:.3f}'.format(test_acc_close))
        logger.info('test overall acc: {:.3f}'.format(overall_valid))
        logger.info('test unk acc: {:.3f}'.format(unk_valid))
        logger.info('test roc: {:.3f}'.format(roc_valid))
        logger.info('test roc soft: {:.3f}'.format(roc_softm_valid))
        
        file_name = f"results_{args.dataset}_{args.num_labeled}"
        if args.dataset == 'cifar100':
            file_name += f'_{args.num_super}'
        file_name += '.csv'
        
        save_dir = os.path.join(args.out, file_name)
        
        if os.path.isfile(save_dir):
            df = pd.read_csv(save_dir)
            df.loc[len(df)] = pd.Series(result_dict)
            df = df.drop_duplicates().reset_index(drop=True)
            df.to_csv(save_dir, index=False)
        else:
            df = pd.DataFrame([result_dict])
            df.to_csv(save_dir, index=False)
    if args.local_rank in [-1, 0]:
        args.writer.close()
