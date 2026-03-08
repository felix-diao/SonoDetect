"""
双任务FPN检测头
用于超声视频骨折和出血检测

特点：
- 骨折线检测：使用浅层FPN特征（高分辨率，保留线状细节）
- 出血区域检测：使用深层FPN特征（语义信息丰富）
- 支持Focal Loss解决正负样本不平衡
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import FeaturePyramidNetwork
from typing import Dict, List, Tuple, Optional
import math


class DualTaskFPNHead(nn.Module):
    """
    双任务FPN检测头
    
    Args:
        in_channels_list: 各层特征通道数列表，如 [256, 512, 1024]
        out_channels: FPN输出通道数，默认256
        num_anchors: 每个位置的锚框数量，默认1
    """
    
    def __init__(
        self,
        in_channels_list: List[int],
        out_channels: int = 256,
        num_anchors: int = 1
    ):
        super().__init__()
        
        # FPN特征金字塔网络
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=in_channels_list,
            out_channels=out_channels,
            extra_blocks=None
        )
        
        # 骨折检测头：接浅层特征（layer3，分辨率高，保留线状结构）
        self.fracture_bbox_head = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.fracture_bbox_pred = nn.Conv2d(out_channels, 4 * num_anchors, kernel_size=1)
        self.fracture_cls_pred = nn.Conv2d(out_channels, 1 * num_anchors, kernel_size=1)
        
        # 出血检测头：接深层特征（layer5，语义丰富，适合区域判断）
        self.hemorrhage_bbox_head = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.hemorrhage_bbox_pred = nn.Conv2d(out_channels, 4 * num_anchors, kernel_size=1)
        self.hemorrhage_cls_pred = nn.Conv2d(out_channels, 1 * num_anchors, kernel_size=1)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化检测头权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
        # 分类头使用特殊初始化（先验概率）
        # 初始化为较小的值，使初始预测偏向背景
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        nn.init.constant_(self.fracture_cls_pred.bias, bias_value)
        nn.init.constant_(self.hemorrhage_cls_pred.bias, bias_value)
    
    def forward(self, feature_maps: Dict[str, torch.Tensor]) -> Dict[str, Tuple]:
        """
        前向传播
        
        Args:
            feature_maps: 各层特征字典，如 {'layer3': tensor, 'layer4': tensor, 'layer5': tensor}
            
        Returns:
            包含骨折和出血检测结果的字典
        """
        # FPN特征融合
        fpn_out = self.fpn(feature_maps)
        
        # 获取FPN输出的键列表（按顺序）
        fpn_keys = list(fpn_out.keys())
        
        # 骨折检测：使用浅层特征（第一个键，分辨率最高）
        fracture_feat = fpn_out[fpn_keys[0]]
        fracture_feat = self.fracture_bbox_head(fracture_feat)
        fracture_bboxes = self.fracture_bbox_pred(fracture_feat)
        fracture_scores = self.fracture_cls_pred(fracture_feat)
        
        # 出血检测：使用深层特征（最后一个键，语义最强）
        hemorrhage_feat = fpn_out[fpn_keys[-1]]
        hemorrhage_feat = self.hemorrhage_bbox_head(hemorrhage_feat)
        hemorrhage_bboxes = self.hemorrhage_bbox_pred(hemorrhage_feat)
        hemorrhage_scores = self.hemorrhage_cls_pred(hemorrhage_feat)
        
        return {
            'fracture': (fracture_bboxes, fracture_scores),
            'hemorrhage': (hemorrhage_bboxes, hemorrhage_scores),
            'cls_logits': fracture_scores,  # 兼容性输出
            'bbox_preds': fracture_bboxes    # 兼容性输出
        }


class MLPDetectionHead(nn.Module):
    """
    简单MLP检测头（用于消融实验Baseline）
    
    Args:
        in_features: 输入特征维度
        hidden_features: 隐藏层维度
        num_classes: 类别数（骨折+出血=2）
    """
    
    def __init__(
        self,
        in_features: int = 1024,
        hidden_features: int = 512,
        num_classes: int = 2
    ):
        super().__init__()
        
        self.classifier = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_features, hidden_features // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )
        
        # 分类头
        self.cls_head = nn.Linear(hidden_features // 2, num_classes)
        # 回归头
        self.bbox_head = nn.Linear(hidden_features // 2, 4)
        
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入特征 [B, D]
            
        Returns:
            包含分类和回归结果的字典
        """
        features = self.classifier(x)
        cls_logits = self.cls_head(features)
        bbox_preds = self.bbox_head(features)
        
        return {
            'cls_logits': cls_logits,
            'bbox_preds': bbox_preds
        }


class FocalLoss(nn.Module):
    """
    Focal Loss实现
    
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    
    Args:
        alpha: 正样本权重
        gamma: 难易样本调节因子
        reduction: 归约方式
    """
    
    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        reduction: str = 'mean'
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        has_annotation: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        计算Focal Loss
        
        Args:
            inputs: 预测 logits [N, 1] 或 [N]
            targets: 目标标签 [N]，值为0或1
            has_annotation: 标注掩码 [N]，True表示该样本有标注
            
        Returns:
            loss: Focal Loss值
        """
        # 转换为概率
        p = torch.sigmoid(inputs)
        
        # 计算交叉熵
        ce_loss = F.binary_cross_entropy_with_logits(
            inputs, targets.float(), reduction='none'
        )
        
        # Focal权重
        p_t = p * targets + (1 - p) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma
        
        # Alpha权重
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        
        # 最终loss
        loss = alpha_t * focal_weight * ce_loss
        
        # 应用标注掩码（处理稀疏标签）
        if has_annotation is not None:
            loss = loss * has_annotation.float()
            if has_annotation.sum() > 0:
                loss = loss[has_annotation]
            else:
                return loss.sum() * 0.0  # 无标注样本返回0
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class DetectionLoss(nn.Module):
    """
    完整的检测损失函数
    
    包含：
    - 分类损失（Focal Loss）
    - 回归损失（GIoU Loss）
    
    Args:
        fracture_alpha: 骨折任务alpha值
        fracture_gamma: 骨折任务gamma值
        hemorrhage_alpha: 出血任务alpha值
        hemorrhage_gamma: 出血任务gamma值
    """
    
    def __init__(
        self,
        fracture_alpha: float = 0.20,
        fracture_gamma: float = 2.5,
        hemorrhage_alpha: float = 0.25,
        hemorrhage_gamma: float = 2.0
    ):
        super().__init__()
        
        self.fracture_cls_loss = FocalLoss(alpha=fracture_alpha, gamma=fracture_gamma)
        self.hemorrhage_cls_loss = FocalLoss(alpha=hemorrhage_alpha, gamma=hemorrhage_gamma)
        
    def forward(
        self,
        predictions: Dict[str, Tuple],
        targets: Dict[str, torch.Tensor],
        has_annotation: Optional[Dict[str, torch.Tensor]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        计算总检测损失
        
        Args:
            predictions: 模型预测结果
            targets: 目标标签
            has_annotation: 标注掩码
            
        Returns:
            包含各项loss的字典
        """
        losses = {}
        
        # 骨折检测损失
        if 'fracture' in predictions:
            fracture_bboxes, fracture_scores = predictions['fracture']
            fracture_targets = targets.get('fracture', torch.zeros_like(fracture_scores))
            fracture_mask = has_annotation.get('fracture', None) if has_annotation else None
            
            # 展平预测
            fracture_scores_flat = fracture_scores.view(-1)
            fracture_targets_flat = fracture_targets.view(-1)
            
            if fracture_mask is not None:
                fracture_mask_flat = fracture_mask.view(-1)
                losses['fracture_cls_loss'] = self.fracture_cls_loss(
                    fracture_scores_flat, fracture_targets_flat, fracture_mask_flat
                )
            else:
                losses['fracture_cls_loss'] = self.fracture_cls_loss(
                    fracture_scores_flat, fracture_targets_flat
                )
        
        # 出血检测损失
        if 'hemorrhage' in predictions:
            hemorrhage_bboxes, hemorrhage_scores = predictions['hemorrhage']
            hemorrhage_targets = targets.get('hemorrhage', torch.zeros_like(hemorrhage_scores))
            hemorrhage_mask = has_annotation.get('hemorrhage', None) if has_annotation else None
            
            # 展平预测
            hemorrhage_scores_flat = hemorrhage_scores.view(-1)
            hemorrhage_targets_flat = hemorrhage_targets.view(-1)
            
            if hemorrhage_mask is not None:
                hemorrhage_mask_flat = hemorrhage_mask.view(-1)
                losses['hemorrhage_cls_loss'] = self.hemorrhage_cls_loss(
                    hemorrhage_scores_flat, hemorrhage_targets_flat, hemorrhage_mask_flat
                )
            else:
                losses['hemorrhage_cls_loss'] = self.hemorrhage_cls_loss(
                    hemorrhage_scores_flat, hemorrhage_targets_flat
                )
        
        # 总损失
        losses['total_det_loss'] = losses.get('fracture_cls_loss', 0) + losses.get('hemorrhage_cls_loss', 0)
        
        return losses


def compute_detection_loss(
    predictions: Dict[str, Tuple],
    targets: Dict[str, torch.Tensor],
    config
) -> torch.Tensor:
    """
    计算双任务检测损失（含稀疏标签Mask）
    
    Args:
        predictions: 模型预测结果
        targets: 目标标签，包含:
            - fracture_has_annotation: [B] bool，True表示有骨折标注
            - hemorrhage_has_annotation: [B] bool，True表示有出血标注
            - fracture_label: [B] 骨折标签 (0或1)
            - hemorrhage_label: [B] 出血标签 (0或1)
        config: 配置对象
            
    Returns:
        总检测损失
    """
    # 获取配置参数
    loss_config = config.loss_weights if isinstance(config.loss_weights, dict) else {}
    focal_config = loss_config.get('focal_loss', {})
    fracture_config = focal_config.get('fracture', {})
    hemorrhage_config = focal_config.get('hemorrhage', {})
    
    fracture_alpha = fracture_config.get('alpha', 0.20)
    fracture_gamma = fracture_config.get('gamma', 2.5)
    hemorrhage_alpha = hemorrhage_config.get('alpha', 0.25)
    hemorrhage_gamma = hemorrhage_config.get('gamma', 2.0)
    
    total_loss = 0.0
    
    # 计算骨折检测损失
    if 'fracture' in predictions:
        fracture_bboxes, fracture_scores = predictions['fracture']  # [B, 4, H, W], [B, 1, H, W]
        fracture_targets = targets.get('fracture_label', None)
        fracture_mask = targets.get('fracture_has_annotation', None)
        
        if fracture_targets is not None:
            # 将批次标签广播到空间维度
            # fracture_scores: [B, 1, H, W] -> [B, H*W]
            B, C, H, W = fracture_scores.shape
            fracture_scores_flat = fracture_scores.view(B, -1)  # [B, H*W]
            
            # 目标: [B] -> [B, 1] -> [B, H*W]
            fracture_targets_expanded = fracture_targets.unsqueeze(1).expand(-1, H*W)  # [B, H*W]
            
            # 标注掩码处理
            if fracture_mask is not None:
                fracture_mask_expanded = fracture_mask.unsqueeze(1).expand(-1, H*W)  # [B, H*W]
            else:
                fracture_mask_expanded = None
            
            # Focal Loss
            criterion = FocalLoss(alpha=fracture_alpha, gamma=fracture_gamma)
            fracture_loss = criterion(
                fracture_scores_flat.view(-1),
                fracture_targets_expanded.float().view(-1),
                fracture_mask_expanded.view(-1) if fracture_mask_expanded is not None else None
            )
            total_loss = total_loss + fracture_loss
    
    # 计算出血检测损失
    if 'hemorrhage' in predictions:
        hemorrhage_bboxes, hemorrhage_scores = predictions['hemorrhage']
        hemorrhage_targets = targets.get('hemorrhage_label', None)
        hemorrhage_mask = targets.get('hemorrhage_has_annotation', None)
        
        if hemorrhage_targets is not None:
            B, C, H, W = hemorrhage_scores.shape
            hemorrhage_scores_flat = hemorrhage_scores.view(B, -1)  # [B, H*W]
            hemorrhage_targets_expanded = hemorrhage_targets.unsqueeze(1).expand(-1, H*W)
            
            if hemorrhage_mask is not None:
                hemorrhage_mask_expanded = hemorrhage_mask.unsqueeze(1).expand(-1, H*W)
            else:
                hemorrhage_mask_expanded = None
            
            criterion = FocalLoss(alpha=hemorrhage_alpha, gamma=hemorrhage_gamma)
            hemorrhage_loss = criterion(
                hemorrhage_scores_flat.view(-1),
                hemorrhage_targets_expanded.float().view(-1),
                hemorrhage_mask_expanded.view(-1) if hemorrhage_mask_expanded is not None else None
            )
            total_loss = total_loss + hemorrhage_loss
    
    return total_loss


# 兼容性：提供sigmoid_focal_loss函数接口
def sigmoid_focal_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
    reduction: str = 'mean'
) -> torch.Tensor:
    """
    兼容torchvision.ops.sigmoid_focal_loss的接口
    
    Args:
        inputs: 预测logits
        targets: 目标标签
        alpha: 正样本权重
        gamma: 难易样本调节因子
        reduction: 归约方式
        
    Returns:
        Focal Loss值
    """
    criterion = FocalLoss(alpha=alpha, gamma=gamma, reduction=reduction)
    return criterion(inputs, targets)