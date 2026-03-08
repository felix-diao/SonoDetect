"""
InternVL2 模型封装
集成视觉编码器、语言模型和检测头

支持：
- 双任务检测（骨折+出血）
- 时序帧聚合
- 报告生成
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

from .detection_head import DualTaskFPNHead, MLPDetectionHead
from .temporal_aggregation import TemporalFrameAggregator


@dataclass
class ModelConfig:
    """模型配置"""
    vision_encoder: str = "InternViT-300M"
    llm: str = "Qwen2-7B"
    mode: str = "detection"
    detection_head: str = "fpn_dual"
    fpn_levels: List[int] = None
    use_multiscale: bool = True
    fusion_method: str = "attention"
    lesion_types: List[str] = None
    freeze_llm: bool = False
    freeze_vision_encoder: bool = False
    feature_dim: int = 1024
    num_frames: int = 5
    
    def __post_init__(self):
        if self.fpn_levels is None:
            self.fpn_levels = [3, 4, 5]
        if self.lesion_types is None:
            self.lesion_types = ["fracture", "hemorrhage"]


class MockVisionEncoder(nn.Module):
    """
    模拟视觉编码器（用于测试）
    实际使用时替换为InternViT
    """
    
    def __init__(self, feature_dim: int = 1024, image_size: int = 512):
        super().__init__()
        self.feature_dim = feature_dim
        self.image_size = image_size
        
        # 模拟多层特征输出
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)
        self.conv4 = nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1)
        self.conv5 = nn.Conv2d(512, feature_dim, kernel_size=3, stride=2, padding=1)
        
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        前向传播，返回多层特征
        
        Args:
            x: [B, C, H, W] 输入图像
            
        Returns:
            特征字典
        """
        features = {}
        
        x = self.relu(self.conv1(x))  # 64通道
        x = self.relu(self.conv2(x))  # 128通道
        x = self.conv3(x)
        features['layer3'] = self.relu(x)  # 256通道，浅层
        x = self.conv4(features['layer3'])
        features['layer4'] = self.relu(x)  # 512通道，中层
        x = self.conv5(features['layer4'])
        features['layer5'] = self.relu(x)  # feature_dim通道，深层
        
        # 全局特征
        global_feat = self.pool(features['layer5'])
        features['global'] = global_feat.view(global_feat.size(0), -1)
        
        return features


class MockLLM(nn.Module):
    """
    模拟语言模型（用于测试）
    实际使用时替换为Qwen2
    """
    
    def __init__(self, vocab_size: int = 32000, hidden_dim: int = 1024):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Tuple[torch.Tensor, Dict]:
        """
        前向传播
        
        Args:
            input_ids: [B, L] 输入token ID
            attention_mask: [B, L] 注意力掩码
            
        Returns:
            logits: [B, L, V] 输出logits
            hidden_states: 隐藏状态字典
        """
        x = self.embedding(input_ids)
        output, (hidden, cell) = self.lstm(x)
        logits = self.fc(output)
        
        return logits, {'hidden_states': hidden}


class InternVLWithDetection(nn.Module):
    """
    InternVL2 + 检测头完整模型
    
    集成：
    - 视觉编码器（InternViT）
    - 语言模型（Qwen2）
    - 双任务FPN检测头
    - 时序帧聚合模块
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        # 视觉编码器
        self.vision_encoder = MockVisionEncoder(
            feature_dim=config.feature_dim
        )
        
        # 语言模型
        self.llm = MockLLM(hidden_dim=config.feature_dim)
        
        # 时序帧聚合模块
        if config.num_frames > 1:
            self.temporal_aggregator = TemporalFrameAggregator(
                feature_dim=config.feature_dim,
                num_frames=config.num_frames,
                aggregation_method=getattr(config, 'fusion_method', 'attention')
            )
        else:
            self.temporal_aggregator = None
        
        # 检测头
        if config.mode == 'detection':
            if config.detection_head == 'fpn_dual':
                # FPN需要各层通道数
                in_channels_list = [256, 512, config.feature_dim]
                self.detection_head = DualTaskFPNHead(
                    in_channels_list=in_channels_list,
                    out_channels=256
                )
            elif config.detection_head == 'fpn':
                in_channels_list = [256, 512, config.feature_dim]
                self.detection_head = DualTaskFPNHead(
                    in_channels_list=in_channels_list,
                    out_channels=256
                )
            else:
                self.detection_head = MLPDetectionHead(
                    in_features=config.feature_dim,
                    hidden_features=512
                )
        else:
            self.detection_head = None
        
        # 视觉-语言投影层
        self.vision_proj = nn.Linear(config.feature_dim, config.feature_dim)
        
        # 应用冻结策略
        self._apply_freeze_strategy()
    
    def _apply_freeze_strategy(self):
        """应用冻结策略"""
        if self.config.freeze_llm:
            for param in self.llm.parameters():
                param.requires_grad = False
        
        if self.config.freeze_vision_encoder:
            for param in self.vision_encoder.parameters():
                param.requires_grad = False
    
    def encode_image(
        self,
        image: torch.Tensor,
        return_multiscale: bool = False
    ) -> torch.Tensor:
        """
        编码图像
        
        Args:
            image: [B, C, H, W] 或 [B, T, C, H, W]
            return_multiscale: 是否返回多尺度特征
            
        Returns:
            特征张量或特征字典
        """
        if image.dim() == 5:
            # 时序输入 [B, T, C, H, W]
            B, T, C, H, W = image.shape
            image_flat = image.view(B * T, C, H, W)
            features = self.vision_encoder(image_flat)
            
            # 对每个特征层做时序聚合
            if self.temporal_aggregator is not None:
                aggregated_features = {}
                for key, feat in features.items():
                    if key == 'global':
                        # [B*T, D] -> [B, T, D] -> [B, D]
                        feat = feat.view(B, T, -1)
                        aggregated_features[key] = feat.mean(dim=1)
                    else:
                        # 空间特征，暂时取平均
                        Bf, Cf, Hf, Wf = feat.shape
                        feat = feat.view(B, T, Cf, Hf, Wf)
                        aggregated_features[key] = feat.mean(dim=1)
                features = aggregated_features
            else:
                # 取中心帧
                center_idx = T // 2
                for key in features:
                    if key == 'global':
                        features[key] = features[key].view(B, T, -1)[:, center_idx]
                    else:
                        Bf, Cf, Hf, Wf = features[key].shape
                        features[key] = features[key].view(B, T, Cf, Hf, Wf)[:, center_idx]
        else:
            # 单帧输入 [B, C, H, W]
            features = self.vision_encoder(image)
        
        if return_multiscale:
            return features
        else:
            return features['global']
    
    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        temporal_images: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播
        
        Args:
            images: [B, C, H, W] 输入图像
            input_ids: [B, L] 输入token ID
            attention_mask: [B, L] 注意力掩码
            labels: [B, L] 标签
            temporal_images: [B, T, C, H, W] 时序图像（可选）
            
        Returns:
            输出字典，包含：
            - logits: 语言模型输出
            - detection: 检测结果（如果启用）
            - loss: 损失（如果提供标签）
        """
        outputs = {}
        
        # 编码图像
        if temporal_images is not None:
            image_features = self.encode_image(temporal_images, return_multiscale=True)
        else:
            image_features = self.encode_image(images, return_multiscale=True)
        
        # 视觉特征投影
        global_feat = self.vision_proj(image_features['global'])
        
        # 语言模型前向 - 直接使用已嵌入的输入
        llm_input = self._prepare_llm_input(input_ids, global_feat)
        # llm_input 已经是 [B, L+1, D] 的嵌入向量
        output, (hidden, cell) = self.llm.lstm(llm_input)
        logits = self.llm.fc(output)
        outputs['logits'] = logits
        outputs['hidden_states'] = {'hidden_states': hidden}
        
        # 检测头前向
        if self.detection_head is not None and isinstance(self.detection_head, DualTaskFPNHead):
            detection_out = self.detection_head({
                'layer3': image_features['layer3'],
                'layer4': image_features['layer4'],
                'layer5': image_features['layer5']
            })
            outputs['detection'] = detection_out
        elif self.detection_head is not None:
            detection_out = self.detection_head(global_feat)
            outputs['detection'] = detection_out
        
        return outputs
    
    def _prepare_llm_input(
        self,
        input_ids: torch.Tensor,
        image_features: torch.Tensor
    ) -> torch.Tensor:
        """
        准备语言模型输入
        
        Args:
            input_ids: [B, L]
            image_features: [B, D]
            
        Returns:
            combined: [B, L+1, D] 已嵌入的序列
        """
        # 获取词嵌入
        embeddings = self.llm.embedding(input_ids)
        
        # 将图像特征作为前缀
        img_feat = image_features.unsqueeze(1)  # [B, 1, D]
        combined = torch.cat([img_feat, embeddings], dim=1)
        
        return combined
    
    def generate(
        self,
        images: torch.Tensor,
        prompt: str,
        max_length: int = 256,
        **kwargs
    ) -> str:
        """
        生成报告
        
        Args:
            images: [B, C, H, W] 输入图像
            prompt: 输入提示
            max_length: 最大生成长度
            
        Returns:
            生成的报告文本
        """
        self.eval()
        with torch.no_grad():
            # 简化实现：返回模拟报告
            if images.dim() == 4:
                B = images.size(0)
            else:
                B = 1
            
            # 实际实现需要调用真实的LLM生成
            reports = []
            for _ in range(B):
                reports.append("超声图像显示骨皮质连续性良好，未见明显骨折线。周围软组织未见异常回声。建议结合临床症状综合判断。")
            
            return reports[0] if B == 1 else reports
    
    def detect(
        self,
        images: torch.Tensor,
        threshold: float = 0.5
    ) -> Dict[str, Any]:
        """
        检测病灶
        
        Args:
            images: [B, C, H, W] 输入图像
            threshold: 检测阈值
            
        Returns:
            检测结果字典
        """
        self.eval()
        with torch.no_grad():
            # 编码图像
            features = self.encode_image(images, return_multiscale=True)
            
            # 检测头推理
            if isinstance(self.detection_head, DualTaskFPNHead):
                detection_out = self.detection_head({
                    'layer3': features['layer3'],
                    'layer4': features['layer4'],
                    'layer5': features['layer5']
                })
            else:
                detection_out = self.detection_head(features['global'])
            
            # 后处理
            results = self._postprocess_detection(detection_out, threshold)
            
            return results
    
    def _postprocess_detection(
        self,
        detection_out: Dict,
        threshold: float
    ) -> Dict[str, Any]:
        """后处理检测结果"""
        results = {}
        
        if 'fracture' in detection_out:
            bboxes, scores = detection_out['fracture']
            probs = torch.sigmoid(scores)
            results['fracture'] = {
                'scores': probs,
                'bboxes': bboxes,
                'detected': (probs > threshold).any().item()
            }
        
        if 'hemorrhage' in detection_out:
            bboxes, scores = detection_out['hemorrhage']
            probs = torch.sigmoid(scores)
            results['hemorrhage'] = {
                'scores': probs,
                'bboxes': bboxes,
                'detected': (probs > threshold).any().item()
            }
        
        return results


def setup_training_stage(model: nn.Module, config) -> None:
    """
    根据配置冻结/解冻模型各部分参数
    
    Args:
        model: 模型实例
        config: 配置对象
    """
    config_dict = config.model if hasattr(config, 'model') else config
    
    if isinstance(config_dict, dict):
        freeze_llm = config_dict.get('freeze_llm', False)
        freeze_vision = config_dict.get('freeze_vision_encoder', False)
    else:
        freeze_llm = getattr(config_dict, 'freeze_llm', False)
        freeze_vision = getattr(config_dict, 'freeze_vision_encoder', False)
    
    if freeze_llm:
        for name, param in model.named_parameters():
            if 'llm' in name or 'language_model' in name:
                param.requires_grad = False
        print("✓ LLM参数已冻结，仅训练检测头")
    
    if freeze_vision:
        for name, param in model.named_parameters():
            if 'vision_encoder' in name or 'vit' in name:
                param.requires_grad = False
        print("✓ 视觉编码器已冻结")
    
    # 统计可训练参数
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"✓ 可训练参数：{trainable/1e6:.1f}M / {total/1e6:.1f}M ({trainable/total:.1%})")


def create_model(config) -> InternVLWithDetection:
    """
    根据配置创建模型
    
    Args:
        config: 配置对象
        
    Returns:
        模型实例
    """
    # 提取模型配置
    if hasattr(config, 'model'):
        model_config = ModelConfig(
            vision_encoder=getattr(config.model, 'vision_encoder', 'InternViT-300M'),
            llm=getattr(config.model, 'llm', 'Qwen2-7B'),
            mode=getattr(config.model, 'mode', 'detection'),
            detection_head=getattr(config.model, 'detection_head', 'fpn_dual'),
            fpn_levels=getattr(config.model, 'fpn_levels', [3, 4, 5]),
            use_multiscale=getattr(config.model, 'use_multiscale', True),
            fusion_method=getattr(config.model, 'fusion_method', 'attention'),
            freeze_llm=getattr(config.model, 'freeze_llm', False),
            freeze_vision_encoder=getattr(config.model, 'freeze_vision_encoder', False),
            num_frames=getattr(config.data, 'num_frames', 1) if hasattr(config, 'data') else 1
        )
    else:
        model_config = config
    
    model = InternVLWithDetection(model_config)
    
    return model