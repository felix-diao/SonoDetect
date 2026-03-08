"""
Medical MLLM 训练脚本
超声视频骨折与出血检测系统

用法：
    python scripts/train.py --config configs/plan_B_stage1.yaml
"""

import os
import sys
import json
import argparse
import yaml
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, Any
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np


# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.internvl_wrapper import InternVLWithDetection, ModelConfig, create_model, setup_training_stage
from models.detection_head import compute_detection_loss, FocalLoss
from utils.fracture_dataset import FractureDataset, create_fracture_dataloaders


@dataclass
class TrainingConfig:
    """训练配置"""
    model: Dict = field(default_factory=dict)
    training: Dict = field(default_factory=dict)
    data: Dict = field(default_factory=dict)
    loss_weights: Dict = field(default_factory=dict)
    lora: Dict = field(default_factory=dict)
    logging: Dict = field(default_factory=dict)
    checkpoint: Dict = field(default_factory=dict)
    debug: Dict = field(default_factory=dict)


def load_config(config_path: str) -> TrainingConfig:
    """加载YAML配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)
    
    config = TrainingConfig()
    for key, value in config_dict.items():
        if hasattr(config, key):
            setattr(config, key, value)
    
    return config


class MockDataset(Dataset):
    """模拟数据集（用于测试）"""
    
    def __init__(
        self,
        num_samples: int = 100,
        image_size: int = 512,
        max_length: int = 256,
        num_frames: int = 1
    ):
        self.num_samples = num_samples
        self.image_size = image_size
        self.max_length = max_length
        self.num_frames = num_frames
        self.vocab_size = 32000
        
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        if self.num_frames > 1:
            image = torch.randn(self.num_frames, 3, self.image_size, self.image_size)
        else:
            image = torch.randn(3, self.image_size, self.image_size)
        
        input_ids = torch.randint(0, self.vocab_size, (self.max_length,))
        attention_mask = torch.ones(self.max_length)
        labels = input_ids.clone()
        
        has_fracture = idx % 3 == 0
        has_hemorrhage = idx % 5 == 0
        
        return {
            'image': image,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
            'fracture_label': torch.tensor(1.0 if has_fracture else 0.0),
            'hemorrhage_label': torch.tensor(1.0 if has_hemorrhage else 0.0),
            'fracture_has_annotation': torch.tensor(True),
            'hemorrhage_has_annotation': torch.tensor(True),
        }


def create_dataloaders(config: TrainingConfig) -> tuple:
    """创建数据加载器"""
    data_config = config.data if isinstance(config.data, dict) else {}
    image_size = data_config.get('image_size', 512)
    max_length = data_config.get('max_length', 2048)
    num_frames = data_config.get('num_frames', 1)
    use_real_data = data_config.get('use_real_data', False)
    data_dir = data_config.get('data_dir', 'data/sample')
    train_ratio = data_config.get('train_ratio', 0.8)
    enhance = data_config.get('enhance', False)
    
    training_config = config.training if isinstance(config.training, dict) else {}
    batch_size = training_config.get('per_device_train_batch_size', 4)
    
    debug_config = config.debug if isinstance(config.debug, dict) else {}
    
    # 使用真实骨折数据集
    if use_real_data:
        print(f"使用真实数据集: {data_dir}")
        train_dataset = FractureDataset(
            data_dir=data_dir,
            split='train',
            image_size=image_size,
            max_length=max_length,
            num_frames=num_frames,
            train_ratio=train_ratio,
            enhance=enhance
        )
        
        eval_dataset = FractureDataset(
            data_dir=data_dir,
            split='val',
            image_size=image_size,
            max_length=max_length,
            num_frames=num_frames,
            train_ratio=train_ratio,
            enhance=enhance
        )
        
        num_workers = 4
        pin_memory = True
    else:
        # 使用模拟数据集
        if debug_config.get('debug_mode', False):
            train_samples = debug_config.get('max_train_steps', 100) * batch_size
            eval_samples = debug_config.get('max_eval_samples', 10)
        else:
            train_samples = 1000
            eval_samples = 100
        
        train_dataset = MockDataset(
            num_samples=train_samples,
            image_size=image_size,
            max_length=max_length,
            num_frames=num_frames
        )
        
        eval_dataset = MockDataset(
            num_samples=eval_samples,
            image_size=image_size,
            max_length=max_length,
            num_frames=num_frames
        )
        
        num_workers = 0
        pin_memory = False
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    return train_loader, eval_loader


class Trainer:
    """训练器"""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        eval_loader: DataLoader,
        config: TrainingConfig,
        device: torch.device
    ):
        self.model = model
        self.train_loader = train_loader
        self.eval_loader = eval_loader
        self.config = config
        self.device = device
        
        training_config = config.training if isinstance(config.training, dict) else {}
        self.num_epochs = training_config.get('num_train_epochs', 3)
        self.learning_rate = training_config.get('learning_rate', 1e-4)
        self.warmup_ratio = training_config.get('warmup_ratio', 0.03)
        self.weight_decay = training_config.get('weight_decay', 0.01)
        self.fp16 = training_config.get('fp16', False)
        
        loss_config = config.loss_weights if isinstance(config.loss_weights, dict) else {}
        self.lm_loss_weight = loss_config.get('lm_loss', 1.0)
        self.det_loss_weight = loss_config.get('det_loss', 0.5)
        
        logging_config = config.logging if isinstance(config.logging, dict) else {}
        self.output_dir = logging_config.get('output_dir', 'results')
        self.logging_steps = logging_config.get('logging_steps', 10)
        self.save_steps = logging_config.get('save_steps', 500)
        self.eval_steps = logging_config.get('eval_steps', 500)
        
        debug_config = config.debug if isinstance(config.debug, dict) else {}
        self.debug_mode = debug_config.get('debug_mode', False)
        self.max_train_steps = debug_config.get('max_train_steps', None)
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.optimizer = AdamW(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        total_steps = len(train_loader) * self.num_epochs
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps,
            eta_min=self.learning_rate * 0.01
        )
        
        self.writer = SummaryWriter(os.path.join(self.output_dir, 'logs'))
        
        self.global_step = 0
        self.best_eval_loss = float('inf')
        
        self.scaler = torch.cuda.amp.GradScaler() if self.fp16 and device.type == 'cuda' else None
    
    def train(self):
        """完整训练循环"""
        print(f"\n开始训练")
        print(f"  总轮数: {self.num_epochs}")
        print(f"  每轮步数: {len(self.train_loader)}")
        print(f"  学习率: {self.learning_rate}")
        print(f"  设备: {self.device}")
        
        start_time = datetime.now()
        
        for epoch in range(self.num_epochs):
            print(f"\n{'='*50}")
            print(f"Epoch {epoch + 1}/{self.num_epochs}")
            print(f"{'='*50}")
            
            train_loss = self.train_epoch(epoch)
            eval_loss = self.evaluate()
            
            current_lr = self.optimizer.param_groups[0]['lr']
            self.writer.add_scalar('train/learning_rate', current_lr, self.global_step)
            
            print(f"\nEpoch {epoch + 1} 总结:")
            print(f"  训练损失: {train_loss:.4f}")
            print(f"  验证损失: {eval_loss:.4f}")
            print(f"  学习率: {current_lr:.6f}")
            
            if eval_loss < self.best_eval_loss:
                self.best_eval_loss = eval_loss
                self.save_checkpoint('best_model.pt', epoch, eval_loss)
        
        total_time = datetime.now() - start_time
        print(f"\n训练完成！总耗时: {total_time}")
        
        self.save_checkpoint('final_model.pt', self.num_epochs - 1, eval_loss)
        
        self.writer.close()
    
    def train_epoch(self, epoch: int) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f"训练 Epoch {epoch + 1}")
        
        for batch_idx, batch in enumerate(pbar):
            if self.debug_mode and self.max_train_steps and batch_idx >= self.max_train_steps:
                break
            
            images = batch['image'].to(self.device)
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            if self.scaler:
                with torch.cuda.amp.autocast():
                    loss = self.forward_step(images, input_ids, attention_mask, labels, batch)
            else:
                loss = self.forward_step(images, input_ids, attention_mask, labels, batch)
            
            self.optimizer.zero_grad()
            
            if self.scaler:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()
            
            self.scheduler.step()
            
            total_loss += loss.item()
            num_batches += 1
            self.global_step += 1
            
            pbar.set_postfix({'loss': loss.item(), 'lr': self.optimizer.param_groups[0]['lr']})
            
            if self.global_step % self.logging_steps == 0:
                self.writer.add_scalar('train/loss', loss.item(), self.global_step)
            
            if self.global_step % self.save_steps == 0:
                self.save_checkpoint(f'step_{self.global_step}.pt', epoch, loss.item())
        
        return total_loss / num_batches if num_batches > 0 else 0
    
    def forward_step(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        batch: dict
    ) -> torch.Tensor:
        """前向传播步骤"""
        outputs = self.model(
            images=images,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        total_loss = 0
        
        if 'logits' in outputs and self.lm_loss_weight > 0:
            lm_loss = self.compute_lm_loss(outputs['logits'], labels)
            total_loss += self.lm_loss_weight * lm_loss
        
        if 'detection' in outputs and self.det_loss_weight > 0:
            det_loss = self.compute_det_loss(outputs['detection'], batch)
            if det_loss is not None:
                total_loss += self.det_loss_weight * det_loss
        
        return total_loss
    
    def compute_lm_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """计算语言模型损失"""
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        
        loss = nn.functional.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100
        )
        
        return loss
    
    def compute_det_loss(self, detection_outputs: dict, batch: dict) -> Optional[torch.Tensor]:
        """计算检测损失"""
        targets = {
            'fracture': batch.get('fracture_label', torch.zeros(batch['image'].size(0))),
            'hemorrhage': batch.get('hemorrhage_label', torch.zeros(batch['image'].size(0))),
            'fracture_has_annotation': batch.get('fracture_has_annotation', torch.ones(batch['image'].size(0), dtype=torch.bool)),
            'hemorrhage_has_annotation': batch.get('hemorrhage_has_annotation', torch.ones(batch['image'].size(0), dtype=torch.bool))
        }
        
        for key in targets:
            if isinstance(targets[key], torch.Tensor):
                targets[key] = targets[key].to(self.device)
        
        try:
            det_loss = compute_detection_loss(detection_outputs, targets, self.config)
            return det_loss
        except Exception as e:
            print(f"检测损失计算失败: {e}")
            return None
    
    @torch.no_grad()
    def evaluate(self) -> float:
        """评估模型"""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        for batch in tqdm(self.eval_loader, desc="评估"):
            images = batch['image'].to(self.device)
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            if self.scaler:
                with torch.cuda.amp.autocast():
                    loss = self.forward_step(images, input_ids, attention_mask, labels, batch)
            else:
                loss = self.forward_step(images, input_ids, attention_mask, labels, batch)
            
            total_loss += loss.item()
            num_batches += 1
        
        eval_loss = total_loss / num_batches if num_batches > 0 else 0
        self.writer.add_scalar('eval/loss', eval_loss, self.global_step)
        
        return eval_loss
    
    def save_checkpoint(self, filename: str, epoch: int, loss: float):
        """保存检查点"""
        checkpoint_path = os.path.join(self.output_dir, filename)
        
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'loss': loss,
            'best_eval_loss': self.best_eval_loss
        }
        
        if self.scaler:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        torch.save(checkpoint, checkpoint_path)
        print(f"检查点已保存: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.global_step = checkpoint['global_step']
        self.best_eval_loss = checkpoint.get('best_eval_loss', float('inf'))
        
        if self.scaler and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        print(f"检查点已加载: {checkpoint_path}")


def main():
    parser = argparse.ArgumentParser(description='Medical MLLM 训练脚本')
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--resume', type=str, default=None, help='恢复训练的检查点路径')
    parser.add_argument('--device', type=str, default='cuda', help='训练设备')
    args = parser.parse_args()
    
    print(f"加载配置: {args.config}")
    config = load_config(args.config)
    
    if args.device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"使用 GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("使用 CPU")
    
    print("\n创建模型...")
    model = create_model(config)
    model = model.to(device)
    
    setup_training_stage(model, config)
    
    print("\n创建数据加载器...")
    train_loader, eval_loader = create_dataloaders(config)
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        eval_loader=eval_loader,
        config=config,
        device=device
    )
    
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    trainer.train()


if __name__ == '__main__':
    main()