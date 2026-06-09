from argparse import ArgumentParser
import os

from models.evaluator import CDEvaluator
import utils_
from utils_ import str2bool


def test(args):
    dataloader = utils_.get_loader(
        args.dataset_root,
        img_size=args.img_size,
        batch_size=args.batch_size,
        is_train=False,
        split='test',
    )
    evaluator = CDEvaluator(args=args, dataloader=dataloader)
    evaluator.eval_models(args)


def normalize_args(args):
    """Keep compatibility with generic helper modules that expect common names."""
    args.project_name = args.run_id
    args.data_name = args.dataset_root
    return args


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('--gpu_ids', type=str, default='0', help='gpu ids: e.g. 0, 0,1, or -1 for CPU')
    parser.add_argument('--run_id', '--project_name', dest='run_id', default='public_eval', type=str)
    parser.add_argument('--checkpoint_root', default='checkpoints', type=str)
    parser.add_argument('--pretrained_backbone', default='', type=str,
                        help='Optional local pretrained backbone path. Empty means random initialization.')

    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--dataset', default='CDDataset', type=str)
    parser.add_argument(
        '--dataset_root',
        '--data_name',
        dest='dataset_root',
        default='datasets/example_change_detection',
        type=str,
        help='Public placeholder. Replace with your local dataset path or registered dataset name.',
    )

    parser.add_argument('--batch_size', default=8, type=int)
    parser.add_argument('--split', default='train', type=str)
    parser.add_argument('--split_val', default='val', type=str)

    parser.add_argument('--use_consistency_gate', default=True, type=str2bool)
    parser.add_argument('--use_auxiliary_mask', default=True, type=str2bool)
    parser.add_argument('--mask_filter', default='suppress', choices=['suppress', 'boost', 'threshold'])
    parser.add_argument('--mask_boost_alpha', default=0.3, type=float)

    parser.add_argument('--img_size', default=512, type=int)

    parser.add_argument('--n_class', default=2, type=int)
    parser.add_argument('--embed_dim', default=64, type=int)
    parser.add_argument('--net_G', default='PublicChangeNet', type=str)
    parser.add_argument('--backbone', default='L-Backbone', type=str,
                        choices=['resnet', 'swin', 'vitae', 'L-Backbone-cross', 'L-Backbone', 'BiFormer'])
    parser.add_argument('--mode', default='None', type=str,
                        choices=['imp', 'res18 ', 'rsp_40', 'rsp_100', 'rsp_120', 'rsp_300', 'rsp_300_sgd', 'seco',
                                 'None'])
    parser.add_argument('--deep_supervision', default=False, type=str2bool)
    parser.add_argument('--loss_SD', default=False, type=str2bool)

    parser.add_argument('--optimizer', default='adamw', type=str, choices=['sgd', 'adamw'])
    parser.add_argument('--lr', default=0.0001, type=float)
    parser.add_argument('--max_epochs', default=200, type=int)
    parser.add_argument('--lr_policy', default='linear', type=str)
    parser.add_argument('--lr_decay_iters', default=200, type=int)

    args = normalize_args(parser.parse_args())
    utils_.get_device(args)
    print(args.gpu_ids)

    args.checkpoint_dir = os.path.join(args.checkpoint_root, args.run_id)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    args.vis_dir = os.path.join('vis', args.run_id)
    os.makedirs(args.vis_dir, exist_ok=True)

    test(args)
