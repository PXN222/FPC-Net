import os

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from models.networks5 import define_G, get_scheduler
from misc.metric_tool import ConfuseMatrixMeter
from models.losses import BCEDiceLoss
from misc.logger_tool import Logger, Timer


class CDTrainer:
    def __init__(self, args, dataloaders):
        self.dataloaders = dataloaders
        self.n_class = args.n_class

        self.net_G = define_G(args=args, gpu_ids=args.gpu_ids)
        self.device = torch.device(
            "cuda:%s" % args.gpu_ids[0]
            if torch.cuda.is_available() and len(args.gpu_ids) > 0
            else "cpu"
        )
        self.net_G.to(self.device)

        self.lr = args.lr
        if args.optimizer == "adamw":
            self.optimizer_G = optim.AdamW(
                self.net_G.parameters(),
                lr=self.lr,
                betas=(0.9, 0.999),
                weight_decay=0.01,
            )
        else:
            self.optimizer_G = optim.SGD(
                self.net_G.parameters(),
                lr=self.lr,
                momentum=0.9,
                weight_decay=5e-4,
            )

        self.exp_lr_scheduler_G = get_scheduler(self.optimizer_G, args)

        change_class_weight = torch.tensor([1.0, 8.0]).to(self.device)
        self.criterion_cd_ce = nn.CrossEntropyLoss(weight=change_class_weight)
        self.criterion_dice = BCEDiceLoss

        auxiliary_class_weight = torch.tensor([1.0, 3.0]).to(self.device)
        self.criterion_aux_ce = nn.CrossEntropyLoss(weight=auxiliary_class_weight)

        self.running_metric = ConfuseMatrixMeter(n_class=2)
        self.logger = Logger(os.path.join(args.checkpoint_dir, 'log.txt'))
        self.timer = Timer()
        self.batch_size = args.batch_size
        self.checkpoint_dir = args.checkpoint_dir
        self.vis_dir = args.vis_dir

        self.epoch_id = 0
        self.epoch_to_start = 0
        self.max_num_epochs = args.max_epochs
        self.best_val_acc = 0.0
        self.best_epoch_id = 0
        self.steps_per_epoch = len(dataloaders['train'])
        self.total_steps = (self.max_num_epochs - self.epoch_to_start) * self.steps_per_epoch

    def _load_checkpoint(self, ckpt_name='last_ckpt.pt'):
        checkpoint_path = os.path.join(self.checkpoint_dir, ckpt_name)
        if os.path.exists(checkpoint_path):
            self.logger.write(f'Loading checkpoint from {checkpoint_path}...\n')
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            self.net_G.load_state_dict(checkpoint['model_G_state_dict'])
            self.optimizer_G.load_state_dict(checkpoint['optimizer_G_state_dict'])
            self.epoch_to_start = checkpoint['epoch_id'] + 1
            self.best_val_acc = checkpoint.get('best_val_acc', 0.0)
        else:
            print('No checkpoint found, training from scratch...')

    def _save_checkpoint(self, ckpt_name):
        torch.save({
            'epoch_id': self.epoch_id,
            'best_val_acc': self.best_val_acc,
            'model_G_state_dict': self.net_G.state_dict(),
            'optimizer_G_state_dict': self.optimizer_G.state_dict(),
            'exp_lr_scheduler_G_state_dict': self.exp_lr_scheduler_G.state_dict(),
        }, os.path.join(self.checkpoint_dir, ckpt_name))

    def _forward_pass(self, args, batch):
        self.batch = batch
        image_before = batch['A'].to(self.device)
        image_after = batch['B'].to(self.device)

        self.change_logits, self.aux_logits_t1, self.aux_logits_t2 = self.net_G(image_before, image_after)

        use_auxiliary_mask = getattr(args, 'use_auxiliary_mask', True)
        use_consistency_gate = getattr(args, 'use_consistency_gate', True)
        if use_auxiliary_mask and use_consistency_gate and self.epoch_id < 100:
            self.change_logits = self.apply_auxiliary_mask_filter(
                change_logits=self.change_logits,
                aux_logits_t1=self.aux_logits_t1,
                aux_logits_t2=self.aux_logits_t2,
                args=args,
            )

    def apply_auxiliary_mask_filter(self, change_logits, aux_logits_t1, aux_logits_t2, args):
        mask_t1 = torch.argmax(aux_logits_t1, dim=1, keepdim=True).float()
        mask_t2 = torch.argmax(aux_logits_t2, dim=1, keepdim=True).float()
        auxiliary_region = torch.logical_or(mask_t1.bool(), mask_t2.bool()).float()

        mask_filter = getattr(args, 'mask_filter', 'suppress')
        if mask_filter == 'suppress':
            background_logits = change_logits[:, 0:1, :, :]
            foreground_logits = change_logits[:, 1:2, :, :]
            return torch.cat([background_logits, foreground_logits * auxiliary_region], dim=1)
        if mask_filter == 'boost':
            alpha = getattr(args, 'mask_boost_alpha', 0.6)
            return change_logits * (1.0 + alpha * auxiliary_region)
        return change_logits

    def _backward_G(self, args):
        change_target = self.batch['L'].to(self.device).long()
        aux_target_t1 = self.batch['aux1'].to(self.device).long()
        aux_target_t2 = self.batch['aux2'].to(self.device).long()

        if change_target.dim() == 4:
            change_target = change_target.squeeze(1)
        if aux_target_t1.dim() == 4:
            aux_target_t1 = aux_target_t1.squeeze(1)
        if aux_target_t2.dim() == 4:
            aux_target_t2 = aux_target_t2.squeeze(1)

        self.loss_change = self.criterion_cd_ce(self.change_logits, change_target) + \
                           0.5 * self.criterion_dice(self.change_logits, change_target)
        self.loss_auxiliary = self.criterion_aux_ce(self.aux_logits_t1, aux_target_t1) + \
                              self.criterion_aux_ce(self.aux_logits_t2, aux_target_t2)

        self.loss_total = self.loss_change + 0.2 * self.loss_auxiliary
        self.loss_total.backward()

    def _update_metric(self):
        target = self.batch['L'].to(self.device).detach()
        change_pred = torch.argmax(self.change_logits.detach(), dim=1)
        return self.running_metric.update_cm(pr=change_pred.cpu().numpy(), gt=target.cpu().numpy())

    def train_models(self, args):
        self._load_checkpoint()

        for self.epoch_id in range(self.epoch_to_start, self.max_num_epochs):
            self.is_training = True
            self.net_G.train()
            self.running_metric.clear()

            self.logger.write(f'Epoch {self.epoch_id}, LR: {self.optimizer_G.param_groups[0]["lr"]:.7f}\n')

            for self.batch_id, batch in tqdm(enumerate(self.dataloaders['train'], 0), total=self.steps_per_epoch):
                self._forward_pass(args, batch)

                self.optimizer_G.zero_grad()
                self._backward_G(args)
                self.optimizer_G.step()

                current_f1 = self._update_metric()

                if self.batch_id % 100 == 1:
                    self.logger.write(
                        f'Batch {self.batch_id}/{self.steps_per_epoch}, '
                        f'Loss: {self.loss_total.item():.4f}, F1: {current_f1:.4f}\n'
                    )

            self.logger.write('Begin evaluation...\n')
            self.net_G.eval()
            self.is_training = False
            self.running_metric.clear()

            for batch in self.dataloaders['val']:
                with torch.no_grad():
                    self._forward_pass(args, batch)
                self._update_metric()

            scores = self.running_metric.get_scores()
            self.epoch_acc = scores['F1_1']
            self.logger.write(f'Validation F1: {self.epoch_acc:.4f}\n')

            if self.epoch_acc > self.best_val_acc:
                self.best_val_acc = self.epoch_acc
                self.best_epoch_id = self.epoch_id
                self._save_checkpoint('best_ckpt.pt')

            self._save_checkpoint('last_ckpt.pt')
            self.exp_lr_scheduler_G.step()
