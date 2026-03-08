"""
时序帧聚合模块
用于超声视频处理中的多帧特征融合

核心思想：
- 运动变化小的帧（探头稳定）→ 权重高，特征更可靠
- 运动变化大的帧（探头抖动）→ 权重低，可能有伪影
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple
import cv2
import numpy as np


class TemporalFrameAggregator(nn.Module):
    """
    时序帧聚合模块
    
    输入：T帧的视觉特征 [T, N, D]（T=帧数, N=patch数, D=特征维度）
    输出：聚合后的单帧特征 [N, D]
    
    Args:
        feature_dim: 特征维度
        num_frames: 帧数（默认5）
        aggregation_method: 聚合方法，可选 'attention', 'mean', 'max'
    """
    
    def __init__(
        self,
        feature_dim: int,
        num_frames: int = 5,
        aggregation_method: str = 'attention'
    ):
        super().__init__()
        self.num_frames = num_frames
        self.feature_dim = feature_dim
        self.aggregation_method = aggregation_method
        
        if aggregation_method == 'attention':
            # 学习帧间重要性的注意力网络
            self.frame_attention = nn.Sequential(
                nn.Linear(feature_dim, 128),
                nn.ReLU(inplace=True),
                nn.Linear(128, 1)
            )
        elif aggregation_method == 'weighted_mean':
            # 基于中心帧距离的固定权重
            self.register_buffer('weights', self._compute_temporal_weights(num_frames))
    
    def _compute_temporal_weights(self, num_frames: int) -> torch.Tensor:
        """计算基于中心帧距离的权重（高斯分布）"""
        center = num_frames // 2
        weights = torch.zeros(num_frames)
        for i in range(num_frames):
            weights[i] = np.exp(-0.5 * ((i - center) / 1.0) ** 2)
        weights = weights / weights.sum()
        return weights
    
    def forward(self, frame_features: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            frame_features: [T, N, D] 或 [B, T, N, D]
            
        Returns:
            aggregated: [N, D] 或 [B, N, D]
        """
        if frame_features.dim() == 3:
            # [T, N, D] -> [N, D]
            return self._aggregate_single(frame_features)
        elif frame_features.dim() == 4:
            # [B, T, N, D] -> [B, N, D]
            return self._aggregate_batch(frame_features)
        else:
            raise ValueError(f"Unexpected tensor dimension: {frame_features.dim()}")
    
    def _aggregate_single(self, frame_features: torch.Tensor) -> torch.Tensor:
        """单样本聚合"""
        T, N, D = frame_features.shape
        
        if self.aggregation_method == 'attention':
            # 计算每帧的重要性权重
            pooled = frame_features.mean(dim=1)  # [T, D] 帧级别表示
            weights = self.frame_attention(pooled)  # [T, 1]
            weights = F.softmax(weights, dim=0)  # 归一化
            
            # 加权聚合
            aggregated = (frame_features * weights.unsqueeze(1)).sum(dim=0)  # [N, D]
            
        elif self.aggregation_method == 'weighted_mean':
            aggregated = (frame_features * self.weights.view(-1, 1, 1)).sum(dim=0)
            
        elif self.aggregation_method == 'mean':
            aggregated = frame_features.mean(dim=0)
            
        elif self.aggregation_method == 'max':
            aggregated = frame_features.max(dim=0)[0]
            
        else:
            raise ValueError(f"Unknown aggregation method: {self.aggregation_method}")
        
        return aggregated
    
    def _aggregate_batch(self, frame_features: torch.Tensor) -> torch.Tensor:
        """批量聚合"""
        B, T, N, D = frame_features.shape
        
        if self.aggregation_method == 'attention':
            # 重塑为 [B*T, N, D]
            frame_features_flat = frame_features.view(B * T, N, D)
            pooled = frame_features_flat.mean(dim=1)  # [B*T, D]
            weights = self.frame_attention(pooled)  # [B*T, 1]
            weights = weights.view(B, T, 1)
            weights = F.softmax(weights, dim=1)
            
            # 加权聚合
            aggregated = (frame_features * weights.unsqueeze(2)).sum(dim=1)  # [B, N, D]
            
        elif self.aggregation_method == 'weighted_mean':
            aggregated = (frame_features * self.weights.view(1, -1, 1, 1)).sum(dim=1)
            
        elif self.aggregation_method == 'mean':
            aggregated = frame_features.mean(dim=1)
            
        elif self.aggregation_method == 'max':
            aggregated = frame_features.max(dim=1)[0]
            
        else:
            raise ValueError(f"Unknown aggregation method: {self.aggregation_method}")
        
        return aggregated


def compute_optical_flow_warp(frames: List[np.ndarray]) -> List[np.ndarray]:
    """
    用Farneback稠密光流将所有帧对齐到中心帧
    
    Args:
        frames: 灰度帧列表（已增强），长度T
        
    Returns:
        warped_frames: 对齐后的帧列表，与输入等长
    """
    T = len(frames)
    if T == 0:
        return frames
    
    ref_idx = T // 2  # 中心帧作为参考
    ref_frame = frames[ref_idx]
    warped = []
    
    for i, frame in enumerate(frames):
        if i == ref_idx:
            warped.append(frame)
            continue
        
        # 确保帧形状一致
        if frame.shape != ref_frame.shape:
            frame = cv2.resize(frame, (ref_frame.shape[1], ref_frame.shape[0]))
        
        # 计算当前帧 → 参考帧的光流场
        try:
            flow = cv2.calcOpticalFlowFarneback(
                frame, ref_frame,
                None,
                pyr_scale=0.5,    # 图像金字塔缩放比
                levels=3,         # 金字塔层数
                winsize=15,       # 窗口大小（超声推荐13-17）
                iterations=3,
                poly_n=5,
                poly_sigma=1.2,
                flags=0
            )
            
            # 用光流场对当前帧做反向映射（warp）
            H, W = frame.shape
            map_x = (np.tile(np.arange(W), (H, 1)) + flow[..., 0]).astype(np.float32)
            map_y = (np.tile(np.arange(H), (W, 1)).T + flow[..., 1]).astype(np.float32)
            warped_frame = cv2.remap(
                frame, map_x, map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE
            )
            warped.append(warped_frame)
        except Exception as e:
            # 光流计算失败时直接使用原帧
            warped.append(frame)
    
    return warped


def compute_frame_motion_consistency(frames: List[np.ndarray]) -> torch.Tensor:
    """
    计算帧间运动一致性分数
    
    Args:
        frames: 灰度帧列表
        
    Returns:
        consistency_scores: [T] 每帧的一致性分数
    """
    T = len(frames)
    if T <= 1:
        return torch.ones(T)
    
    scores = []
    for i in range(T):
        # 计算当前帧与相邻帧的差异
        if i == 0:
            diff = np.abs(frames[i].astype(float) - frames[i+1].astype(float)).mean()
        elif i == T - 1:
            diff = np.abs(frames[i].astype(float) - frames[i-1].astype(float)).mean()
        else:
            diff = np.abs(frames[i].astype(float) - frames[i-1].astype(float)).mean()
            diff += np.abs(frames[i].astype(float) - frames[i+1].astype(float)).mean()
            diff /= 2
        
        # 差异小 → 一致性高 → 权重应该高
        # 转换为0-1分数
        score = np.exp(-diff / 10.0)  # 10是经验值
        scores.append(score)
    
    # 归一化
    scores = torch.tensor(scores, dtype=torch.float32)
    scores = scores / scores.sum()
    
    return scores


def prepare_temporal_window(
    frame_paths: List[str],
    enhance_fn,
    use_optical_flow: bool = True
) -> List[np.ndarray]:
    """
    完整的时序窗口预处理流程：
    增强 → 转灰度 → 光流对齐 → 转回BGR（供InternVL2编码）
    
    Args:
        frame_paths: 帧图像路径列表
        enhance_fn: 图像增强函数
        use_optical_flow: 是否使用光流对齐
        
    Returns:
        aligned_bgr: 对齐后的BGR帧列表
    """
    # Step 1: 读取并增强
    frames_bgr = []
    for p in frame_paths:
        img = cv2.imread(p)
        if img is not None:
            enhanced = enhance_fn(img)
            frames_bgr.append(enhanced)
    
    if len(frames_bgr) == 0:
        return []
    
    # Step 2: 转灰度用于光流计算
    frames_gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames_bgr]
    
    # Step 3: 光流对齐（以中心帧为参考）
    if use_optical_flow and len(frames_gray) > 1:
        aligned_gray = compute_optical_flow_warp(frames_gray)
    else:
        aligned_gray = frames_gray
    
    # Step 4: 转回BGR送入InternVL2
    aligned_bgr = [cv2.cvtColor(g, cv2.COLOR_GRAY2BGR) for g in aligned_gray]
    
    return aligned_bgr


class TemporalConsistencyChecker:
    """
    时序一致性检查器
    用于检测伪影型幻觉
    """
    
    def __init__(self, variance_threshold: float = 0.08):
        """
        Args:
            variance_threshold: 时序置信度方差阈值，超过此值认为不稳定
        """
        self.variance_threshold = variance_threshold
    
    def check_consistency(
        self,
        temporal_scores: List[float]
    ) -> Tuple[bool, float]:
        """
        检查时序置信度一致性
        
        Args:
            temporal_scores: 相邻帧的检测置信度列表
            
        Returns:
            is_stable: 是否稳定（True表示可能是真实病灶）
            variance: 置信度方差
        """
        if len(temporal_scores) < 2:
            return True, 0.0
        
        scores = np.array(temporal_scores)
        variance = np.var(scores)
        
        # 方差大 → 时序不稳定 → 可能是伪影
        is_stable = variance < self.variance_threshold
        
        return is_stable, variance
    
    def detect_flash_detection(
        self,
        temporal_scores: List[float],
        threshold: float = 0.5
    ) -> bool:
        """
        检测一过性高置信度（闪烁检测）
        
        Args:
            temporal_scores: 时序置信度
            threshold: 高置信度阈值
            
        Returns:
            is_flash: 是否为一过性检测
        """
        if len(temporal_scores) == 0:
            return False
        
        high_conf_frames = sum(s > threshold for s in temporal_scores)
        current_high = temporal_scores[len(temporal_scores) // 2] > threshold
        
        # 当前帧高置信但仅1帧高置信 → 闪烁
        return current_high and high_conf_frames <= 1