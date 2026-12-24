import logging, os
import pandas as pd
from utils import test, test_ood

logger = logging.getLogger(__name__)


def eval_model(args, test_loader, val_loader, ood_loaders, model, ema_model, best_epoch):
    test_model = ema_model.ema if args.use_ema else model
    test_model.eval()

    result_dict = {'dataset': args.dataset,
                   'seed': args.seed,
                   'best_epoch': best_epoch,
                   'agg': args.agg,
                   'T_lse': args.T_lse}

    val_acc = test(args, val_loader, test_model, val=True)
    res = test(args, test_loader, test_model)
    result_dict.update({'ACC': res['closed_acc'],
                        'ACC_open': res['acc_open_macro'],
                        'BACC': res['overall_acc'],
                        'F1': res['f1_open'],
                        'Rec': res['recall_open'],
                        'Prec': res['precision_open'],
                        'ROC': res['roc'],
                        'ROC_fc': res['roc_softm'],
                        'F1_ood': res['f1_ood'],
                        'Rec_ood': res['recall_ood'],
                        'prec_ood': res['precision_ood']})

    for ood, loader in ood_loaders.items():
        r = test_ood(args, res['id'], loader, test_model)
        logger.info("[Test] vs {}: ROC {:.4f} | OOD F1 {:.4f} | OOD Recall {:.4f} | OOD Precision {:.4f}".format(
            ood, r['roc'], r['f1_ood'], r['recall_ood'], r['precision_ood']))
        result_dict.update({f'ACC_{ood}': r['acc_open_macro'],
                            f'BACC_{ood}': r['overall_acc'],
                            f'F1_{ood}': r['f1_open'],
                            f'Rec_{ood}': r['recall_open'],
                            f'Prec_{ood}': r['precision_open'],
                            f'ROC_{ood}': r['roc'],
                            f'ROC_fc_{ood}': r['roc_softm'],
                            f'F1_ood_{ood}': r['f1_ood'],
                            f'Rec_ood_{ood}': r['recall_ood'],
                            f'prec_ood_{ood}': r['precision_ood']})

    logger.info('validation closed acc: {:.3f}'.format(val_acc))
    logger.info('test closed acc: {:.3f}'.format(res['closed_acc']))
    logger.info('test overall acc: {:.3f}'.format(res['overall_acc']))
    logger.info('test unk acc: {:.3f}'.format(res['unk_acc']))
    logger.info('test roc: {:.3f}'.format(res['roc']))
    logger.info('test roc soft: {:.3f}'.format(res['roc_softm']))

    file_name = f"results_{args.dataset}_{args.num_labeled}"
    if args.dataset == 'cifar100':
        file_name += f'_{args.num_super}'

    save_dir = os.path.join(args.out, file_name + '.csv')

    if os.path.isfile(save_dir):
        df = pd.read_csv(save_dir)
        df.loc[len(df)] = pd.Series(result_dict)
        df = df.drop_duplicates().reset_index(drop=True)
    else:
        df = pd.DataFrame([result_dict])
    df.to_csv(save_dir, index=False)
    args.writer.close()
