from argparse import ArgumentParser
import os

import torch

from models.trainer import CDTrainer
import utils_
from utils_ import str2bool


def train(args):
    print(f"CUDA Available: {torch.cuda.is_available()}")
    print(f"Starting run: {args.run_id}")
    print(f"Dataset root/name: {args.dataset_root}")

    dataloaders = utils_.get_loaders(args)
    trainer = CDTrainer(args=args, dataloaders=dataloaders)
    trainer.train_models(args=args)


def test(args):
    from models.evaluator import CDEvaluator

    dataloader = utils_.get_loader(
        args.dataset_root,
        img_size=args.img_size,
        batch_size=args.batch_size,
        is_train=False,
        split=args.split_val,
    )
    evaluator = CDEvaluator(args=args, dataloader=dataloader)
    evaluator.eval_models(args)


def normalize_args(args):
    """Keep compatibility with generic helper modules that expect common names."""
    args.project_name = args.run_id
    args.data_name = args.dataset_root
    return args


if __name__ == '__main__':
    parser = ArgumentParser()

    parser.add_argument('--run_id', '--project_name', dest='run_id', default='public_experiment', type=str)
    parser.add_argument('--gpu_ids', type=str, default='0', help='gpu ids: e.g. 0')
    parser.add_argument('--checkpoint_root', default='checkpoints', type=str)
    parser.add_argument('--pretrained_backbone', default='', type=str,
                        help='Optional local pretrained backbone path. Empty means random initialization.')

    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--dataset', default='CDDataset', type=str)
    parser.add_argument(
        '--dataset_root',
        '--data_name',
        dest='dataset_root',
        default='datasets/example_change_detection',
        type=str,
        help='Public placeholder. Replace with your local dataset path or registered dataset name.',
    )

    parser.add_argument('--batch_size', default=16, type=int)
    parser.add_argument('--split', default='train', type=str)
    parser.add_argument('--split_val', default='val', type=str)

    parser.add_argument('--use_consistency_gate', default=True, type=str2bool)
    parser.add_argument('--use_auxiliary_mask', default=True, type=str2bool)
    parser.add_argument('--auxiliary_label_dir', default='auxiliary_labels', type=str)
    parser.add_argument('--mask_filter', default='suppress', type=str)
    parser.add_argument('--mask_boost_alpha', default=0.6, type=float)

    parser.add_argument('--img_size', default=512, type=int)

    parser.add_argument('--n_class', default=2, type=int)
    parser.add_argument('--net_G', default='PublicChangeNet', type=str)
    parser.add_argument('--backbone', default='mobilenetv2', type=str)

    parser.add_argument('--optimizer', default='adamw', type=str)
    parser.add_argument('--lr', default=0.0003, type=float)
    parser.add_argument('--max_epochs', default=200, type=int)
    parser.add_argument('--lr_policy', default='linear', type=str)
    parser.add_argument('--lr_decay_iters', default=200, type=int)

    args = normalize_args(parser.parse_args())

    utils_.get_device(args)
    args.checkpoint_dir = os.path.join(args.checkpoint_root, args.run_id)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    args.vis_dir = os.path.join('vis', args.run_id)
    os.makedirs(args.vis_dir, exist_ok=True)

    train(args)
    test(args)
