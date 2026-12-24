import argparse

__all__ = ['set_parser']


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def set_parser():
    parser = argparse.ArgumentParser(description='OwareMatch Training')
    ## Computational Configurations
    parser.add_argument('--gpu-id', default=0, type=int,
                        help='id of the CUDA device')
    parser.add_argument('--num-workers', type=int, default=4,
                        help='number of workers')
    parser.add_argument('--seed', default=0, type=int,
                        help="random seed")
    parser.add_argument("--pin-memory", default=True, type=str2bool,
                        help="use pinned memory in data loaders")
    parser.add_argument("--amp", default=True, type=str2bool,
                        help="use 16-bit (mixed) precision through pytorch AMP")
    parser.add_argument('--no-progress', action='store_true',
                        help="don't use progress bar")
    parser.add_argument('--eval_only', type=int, default=0,
                        help='1 to evaluate the saved best checkpoint only')
    parser.add_argument('--num_classes', type=int, default=6,
                        help='number of ID classes (set automatically per dataset)')
    parser.add_argument('--out', default='./result',
                        help='directory to output the result')
    parser.add_argument('--resume', default='', type=str,
                        help='path to latest checkpoint (default: none)')
    parser.add_argument('--root', default='./data', type=str,
                        help='path to data directory')
    parser.add_argument('--dataset', default='cifar10', type=str,
                        choices=['cifar10', 'cifar100', 'imagenet'],
                        help='dataset name')
    ## Data
    parser.add_argument('--num-labeled', type=int, default=25,
                        choices=[5, 10, 25, 50, 100, 150, 300, 400],
                        help='number of labeled data per each class')
    parser.add_argument('--ratio', type=float, default=0.0,
                        help='mismatch ratio of OOD samples in unlabeled data')
    parser.add_argument('--num_val', type=int, default=50,
                        help='number of validation data per each class')
    parser.add_argument('--num-super', type=int, default=11,
                        help='number of known super-classes for cifar100: 11 (55/45) or 16 (80/20)')
    parser.add_argument("--expand-labels", default=True, type=str2bool,
                        help="expand labels to fit eval steps")
    parser.add_argument('--arch', default='wideresnet', type=str,
                        choices=['wideresnet', 'resnet'],
                        help='wideresnet for CIFAR, resnet for ImageNet-30')
    ## OwareMatch hyper-parameters
    parser.add_argument('--lambda_u', default=1.0, type=float,
                        help='coefficient of OOD-aware consistency regularization loss')
    parser.add_argument('--lambda_con', default=1.0, type=float,
                        help='coefficient of detector soft consistency loss')
    parser.add_argument('--lambda_ent', default=0.1, type=float,
                        help='coefficient of detector entropy minimization loss')
    parser.add_argument('--start_ent', default=100, type=int,
                        help='epoch to start entropy minimization (E_start)')
    parser.add_argument('--threshold', default=0.95, type=float,
                        help='pseudo label threshold')
    parser.add_argument('--agg', default='lse', type=str,
                        choices=['lse', 'sum', 'mean', 'max'],
                        help='aggregation for the synthesized OOD logit')
    parser.add_argument('--T_lse', default=1.0, type=float,
                        help='temperature of the LSE aggregation')
    ## Optimization
    parser.add_argument('--opt', default='sgd', type=str,
                        choices=['sgd', 'adam'],
                        help='optimizer name')
    parser.add_argument('--mu', default=7, type=int,
                        help='coefficient of unlabeled batch size')
    parser.add_argument('--total-steps', default=2 ** 19, type=int,
                        help='number of total steps to run')
    parser.add_argument('--epochs', default=512, type=int,
                        help='number of epochs to run')
    parser.add_argument('--eval-step', default=1024, type=int,
                        help='number of eval steps to run')
    parser.add_argument('--batch-size', default=64, type=int,
                        help='train batchsize')
    parser.add_argument('--lr', '--learning-rate', default=0.03, type=float,
                        help='initial learning rate')
    parser.add_argument('--warmup', default=0, type=float,
                        help='warmup epochs (unlabeled data based)')
    parser.add_argument('--wdecay', default=5e-4, type=float,
                        help='weight decay')
    parser.add_argument('--nesterov', action='store_true', default=True,
                        help='use nesterov momentum')
    parser.add_argument('--use-ema', type=str2bool, default=True,
                        help='use EMA model')
    parser.add_argument('--ema-decay', default=0.999, type=float,
                        help='EMA decay rate')

    return parser.parse_args()
