import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR
import time
import math
from tqdm import tqdm
import os


class TransformerTrainer:
    """
    Transformer模型训练器
    实现完整的训练流程，包括学习率调度、梯度裁剪、早停等技巧
    """

    def __init__(self, model, train_loader, val_loader, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config

        self.device = config.device
        self.model.to(self.device)

        print(f"使用设备: {self.device}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB")

        # 优化器 - 使用AdamW，包含权重衰减
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            betas=(0.9, 0.98),
            eps=1e-9,
            weight_decay=0.01
        )

        # 学习率调度器 - 带warmup的cosine衰减
        self.scheduler = self.get_cosine_schedule_with_warmup()

        # 损失函数 - 忽略填充token
        self.criterion = nn.CrossEntropyLoss(ignore_index=config.pad_token_id)

        # 训练历史记录
        self.train_losses = []
        self.val_losses = []
        self.learning_rates = []
        self.best_epoch = 0
        self.best_val_loss = float('inf')

        # 创建检查点目录
        os.makedirs(config.checkpoint_dir, exist_ok=True)
        os.makedirs(config.results_dir, exist_ok=True)

    def get_cosine_schedule_with_warmup(self):
        """带warmup的cosine学习率调度"""

        def lr_lambda(current_step):
            # Warmup阶段
            if current_step < self.config.warmup_steps:
                return float(current_step) / float(max(1, self.config.warmup_steps))
            # Cosine衰减阶段
            progress = float(current_step - self.config.warmup_steps) / float(
                max(1, self.config.total_steps - self.config.warmup_steps)
            )
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        return LambdaLR(self.optimizer, lr_lambda)

    def create_masks(self, src, tgt):
        """
        创建注意力掩码
        - src_mask: 源序列填充掩码
        - tgt_mask: 目标序列填充掩码 + look-ahead掩码
        """
        # 源序列填充掩码 [batch_size, 1, 1, seq_len]
        src_mask = (src != self.config.pad_token_id).unsqueeze(1).unsqueeze(2)

        # 目标序列填充掩码
        tgt_pad_mask = (tgt != self.config.pad_token_id).unsqueeze(1).unsqueeze(2)

        # 目标序列look-ahead掩码（防止看到未来信息）
        seq_length = tgt.size(1)
        nopeak_mask = (1 - torch.triu(
            torch.ones(1, seq_length, seq_length, device=self.device),
            diagonal=1
        )).bool()

        # 合并填充掩码和look-ahead掩码
        tgt_mask = tgt_pad_mask & nopeak_mask

        return src_mask, tgt_mask

    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        total_tokens = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} Training")
        for batch_idx, (src, tgt) in enumerate(pbar):
            # 移动到设备
            src, tgt = src.to(self.device), tgt.to(self.device)

            # 创建掩码
            src_mask, tgt_mask = self.create_masks(src, tgt[:, :-1])

            # 清零梯度
            self.optimizer.zero_grad()

            # 前向传播
            output = self.model(src, tgt[:, :-1], src_mask, tgt_mask)
            logits = output['logits']

            # 计算损失 - 预测下一个token
            loss = self.criterion(
                logits.contiguous().view(-1, logits.size(-1)),
                tgt[:, 1:].contiguous().view(-1)
            )

            # 反向传播
            loss.backward()

            # 梯度裁剪 - 防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)

            # 更新参数
            self.optimizer.step()
            self.scheduler.step()

            # 记录损失
            total_loss += loss.item() * src.size(0)
            total_tokens += src.size(0)

            # 更新进度条
            current_lr = self.scheduler.get_last_lr()[0]
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'lr': f'{current_lr:.6f}'
            })

            # 记录学习率（每100个batch记录一次）
            if batch_idx % 100 == 0:
                self.learning_rates.append(current_lr)

        return total_loss / len(self.train_loader.dataset)

    def validate(self):
        """在验证集上评估模型"""
        self.model.eval()
        total_loss = 0

        with torch.no_grad():
            for src, tgt in tqdm(self.val_loader, desc="Validation"):
                src, tgt = src.to(self.device), tgt.to(self.device)

                # 创建掩码
                src_mask, tgt_mask = self.create_masks(src, tgt[:, :-1])

                # 前向传播
                output = self.model(src, tgt[:, :-1], src_mask, tgt_mask)
                logits = output['logits']

                # 计算损失
                loss = self.criterion(
                    logits.contiguous().view(-1, logits.size(-1)),
                    tgt[:, 1:].contiguous().view(-1)
                )

                total_loss += loss.item() * src.size(0)

        return total_loss / len(self.val_loader.dataset)

    def train(self):
        """完整的训练流程"""
        print("开始训练Transformer模型...")
        print(self.config)

        start_time = time.time()

        for epoch in range(self.config.num_epochs):
            epoch_start_time = time.time()

            # 训练一个epoch
            train_loss = self.train_epoch(epoch + 1)
            self.train_losses.append(train_loss)

            # 验证
            val_loss = self.validate()
            self.val_losses.append(val_loss)

            epoch_time = time.time() - epoch_start_time

            print(f'Epoch {epoch + 1}/{self.config.num_epochs} | '
                  f'Train Loss: {train_loss:.4f} | '
                  f'Val Loss: {val_loss:.4f} | '
                  f'Time: {epoch_time:.2f}s')

            # 保存最佳模型
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                self.save_checkpoint(epoch, val_loss)
                print(f" 新的最佳模型已保存，验证损失: {val_loss:.4f}")

            # 早停检查
            if epoch - self.best_epoch >= self.config.patience:
                print(f" 早停触发! 在epoch {epoch + 1}")
                break

        total_time = time.time() - start_time
        print(f"\n训练完成! 总时间: {total_time:.2f}s")
        print(f"最佳验证损失: {self.best_val_loss:.4f} (epoch {self.best_epoch + 1})")

    def save_checkpoint(self, epoch, val_loss):
        """保存模型检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_loss': val_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'learning_rates': self.learning_rates,
            'config': self.config.__dict__
        }

        torch.save(checkpoint, f'{self.config.checkpoint_dir}/best_model.pth')
        print(f"💾 检查点已保存: {self.config.checkpoint_dir}/best_model.pth")