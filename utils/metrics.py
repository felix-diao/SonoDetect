"""
评估指标计算模块
用于超声骨折和出血检测的评估
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict


def compute_iou(
    box1: List[float],
    box2: List[float],
    format: str = 'xyxy'
) -> float:
    """
    计算两个边界框的IoU
    
    Args:
        box1: 边界框1 [x1, y1, x2, y2] 或 [x, y, w, h]
        box2: 边界框2
        format: 边界框格式 'xyxy' 或 'xywh'
        
    Returns:
        IoU值
    """
    if format == 'xywh':
        box1 = [box1[0], box1[1], box1[0] + box1[2], box1[1] + box1[3]]
        box2 = [box2[0], box2[1], box2[0] + box2[2], box2[1] + box2[3]]
    
    # 计算交集
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    if x2 <= x1 or y2 <= y1:
        return 0.0
    
    intersection = (x2 - x1) * (y2 - y1)
    
    # 计算并集
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0


def compute_dice(
    mask1: np.ndarray,
    mask2: np.ndarray
) -> float:
    """
    计算两个掩码的Dice系数
    
    Args:
        mask1: 掩码1 (二值图)
        mask2: 掩码2 (二值图)
        
    Returns:
        Dice系数
    """
    mask1 = mask1.astype(bool)
    mask2 = mask2.astype(bool)
    
    intersection = np.logical_and(mask1, mask2).sum()
    total = mask1.sum() + mask2.sum()
    
    if total == 0:
        return 1.0 if intersection == 0 else 0.0
    
    return 2 * intersection / total


def compute_metrics(
    predictions: List[Dict],
    targets: List[Dict],
    iou_threshold: float = 0.5,
    classes: List[str] = ['fracture', 'hemorrhage']
) -> Dict[str, Any]:
    """
    计算完整的检测指标
    
    Args:
        predictions: 预测结果列表
        targets: 目标标签列表
        iou_threshold: IoU阈值
        classes: 类别列表
        
    Returns:
        指标字典
    """
    metrics = {
        'per_class': {},
        'overall': {},
        'confusion_matrix': {}
    }
    
    # 初始化统计
    for cls in classes:
        metrics['per_class'][cls] = {
            'tp': 0,
            'fp': 0,
            'fn': 0,
            'tn': 0,
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0
        }
    
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0
    
    # 遍历每个样本
    for pred, target in zip(predictions, targets):
        for cls in classes:
            pred_has = pred.get(cls, {}).get('detected', False)
            target_has = target.get(cls, {}).get('has_annotation', False)
            
            if pred_has and target_has:
                # TP: 预测有且实际有
                metrics['per_class'][cls]['tp'] += 1
                total_tp += 1
            elif pred_has and not target_has:
                # FP: 预测有但实际没有
                metrics['per_class'][cls]['fp'] += 1
                total_fp += 1
            elif not pred_has and target_has:
                # FN: 预测没有但实际有
                metrics['per_class'][cls]['fn'] += 1
                total_fn += 1
            else:
                # TN: 预测没有且实际没有
                metrics['per_class'][cls]['tn'] += 1
                total_tn += 1
    
    # 计算每个类别的指标
    for cls in classes:
        stats = metrics['per_class'][cls]
        
        tp = stats['tp']
        fp = stats['fp']
        fn = stats['fn']
        
        # Precision
        if tp + fp > 0:
            stats['precision'] = tp / (tp + fp)
        
        # Recall
        if tp + fn > 0:
            stats['recall'] = tp / (tp + fn)
        
        # F1
        if stats['precision'] + stats['recall'] > 0:
            stats['f1'] = 2 * stats['precision'] * stats['recall'] / (stats['precision'] + stats['recall'])
    
    # 计算整体指标
    metrics['overall'] = {
        'accuracy': (total_tp + total_tn) / (total_tp + total_tn + total_fp + total_fn) if (total_tp + total_tn + total_fp + total_fn) > 0 else 0,
        'precision': total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0,
        'recall': total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0,
        'f1': 2 * total_tp / (2 * total_tp + total_fp + total_fn) if (2 * total_tp + total_fp + total_fn) > 0 else 0
    }
    
    # 计算mAP（简化版本）
    metrics['overall']['mAP'] = np.mean([
        metrics['per_class'][cls]['precision'] 
        for cls in classes
    ])
    
    # 混淆矩阵
    metrics['confusion_matrix'] = {
        'tp': total_tp,
        'fp': total_fp,
        'fn': total_fn,
        'tn': total_tn
    }
    
    return metrics


class MetricsTracker:
    """
    训练过程中的指标追踪器
    """
    
    def __init__(self):
        self.history = defaultdict(list)
        self.current_epoch = defaultdict(list)
    
    def update(self, metrics: Dict[str, float], prefix: str = ''):
        """
        更新指标
        
        Args:
            metrics: 指标字典
            prefix: 指标前缀
        """
        for key, value in metrics.items():
            full_key = f"{prefix}_{key}" if prefix else key
            if isinstance(value, (int, float)):
                self.current_epoch[full_key].append(value)
    
    def epoch_end(self) -> Dict[str, float]:
        """
        结束一个epoch，计算平均值
        
        Returns:
            平均指标
        """
        avg_metrics = {}
        for key, values in self.current_epoch.items():
            if values:
                avg_metrics[key] = np.mean(values)
                self.history[key].append(avg_metrics[key])
        
        self.current_epoch.clear()
        return avg_metrics
    
    def get_best(self, metric_name: str, mode: str = 'max') -> Tuple[float, int]:
        """
        获取最佳指标值和对应的epoch
        
        Args:
            metric_name: 指标名称
            mode: 'max' 或 'min'
            
        Returns:
            (最佳值, epoch索引)
        """
        if metric_name not in self.history or not self.history[metric_name]:
            return (float('-inf') if mode == 'max' else float('inf'), -1)
        
        values = self.history[metric_name]
        if mode == 'max':
            best_idx = np.argmax(values)
        else:
            best_idx = np.argmin(values)
        
        return values[best_idx], best_idx


def compute_pr_curve(
    scores: List[float],
    labels: List[int],
    num_thresholds: int = 100
) -> Dict[str, np.ndarray]:
    """
    计算Precision-Recall曲线
    
    Args:
        scores: 预测分数
        labels: 真实标签 (0或1)
        num_thresholds: 阈值数量
        
    Returns:
        包含precision, recall, thresholds的字典
    """
    scores = np.array(scores)
    labels = np.array(labels)
    
    # 排序
    sorted_indices = np.argsort(scores)[::-1]
    scores = scores[sorted_indices]
    labels = labels[sorted_indices]
    
    # 计算累积TP和FP
    tp_cumsum = np.cumsum(labels)
    fp_cumsum = np.cumsum(1 - labels)
    
    # 计算precision和recall
    precision = tp_cumsum / (tp_cumsum + fp_cumsum)
    recall = tp_cumsum / labels.sum()
    
    return {
        'precision': precision,
        'recall': recall,
        'thresholds': scores
    }


def compute_ap(pr_curve: Dict[str, np.ndarray]) -> float:
    """
    计算Average Precision (11点插值)
    
    Args:
        pr_curve: PR曲线数据
        
    Returns:
        AP值
    """
    precision = pr_curve['precision']
    recall = pr_curve['recall']
    
    # 11点插值
    recall_levels = np.linspace(0, 1, 11)
    ap = 0
    
    for r in recall_levels:
        mask = recall >= r
        if mask.any():
            ap += np.max(precision[mask])
    
    return ap / 11


def format_metrics_report(metrics: Dict[str, Any]) -> str:
    """
    格式化指标报告
    
    Args:
        metrics: 指标字典
        
    Returns:
        格式化的报告字符串
    """
    lines = []
    lines.append("=" * 50)
    lines.append("评估报告")
    lines.append("=" * 50)
    
    # 整体指标
    lines.append("\n整体指标:")
    overall = metrics.get('overall', {})
    for key in ['accuracy', 'precision', 'recall', 'f1', 'mAP']:
        if key in overall:
            lines.append(f"  {key}: {overall[key]:.4f}")
    
    # 每类指标
    lines.append("\n各类别指标:")
    per_class = metrics.get('per_class', {})
    for cls, stats in per_class.items():
        lines.append(f"\n  {cls}:")
        for key in ['precision', 'recall', 'f1']:
            if key in stats:
                lines.append(f"    {key}: {stats[key]:.4f}")
    
    # 混淆矩阵
    lines.append("\n混淆矩阵:")
    cm = metrics.get('confusion_matrix', {})
    lines.append(f"  TP: {cm.get('tp', 0)}, FP: {cm.get('fp', 0)}")
    lines.append(f"  FN: {cm.get('fn', 0)}, TN: {cm.get('tn', 0)}")
    
    lines.append("\n" + "=" * 50)
    
    return "\n".join(lines)


if __name__ == '__main__':
    # 测试示例
    predictions = [
        {'fracture': {'detected': True}, 'hemorrhage': {'detected': False}},
        {'fracture': {'detected': False}, 'hemorrhage': {'detected': True}},
        {'fracture': {'detected': True}, 'hemorrhage': {'detected': False}},
    ]
    
    targets = [
        {'fracture': {'has_annotation': True}, 'hemorrhage': {'has_annotation': False}},
        {'fracture': {'has_annotation': False}, 'hemorrhage': {'has_annotation': True}},
        {'fracture': {'has_annotation': False}, 'hemorrhage': {'has_annotation': False}},
    ]
    
    metrics = compute_metrics(predictions, targets)
    print(format_metrics_report(metrics))