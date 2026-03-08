"""
数据工具函数
用于数据处理和验证
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime


def create_sample_data(output_dir: str, num_samples: int = 10) -> Dict[str, str]:
    """
    创建示例数据用于测试
    
    Args:
        output_dir: 输出目录
        num_samples: 样本数量
        
    Returns:
        创建的文件路径字典
    """
    output_path = Path(output_dir)
    images_dir = output_path / "images"
    annotations_dir = output_path / "annotations"
    
    images_dir.mkdir(parents=True, exist_ok=True)
    annotations_dir.mkdir(parents=True, exist_ok=True)
    
    created_files = {'images': [], 'annotations': []}
    
    for i in range(num_samples):
        # 创建模拟超声图像
        img = np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)
        
        # 添加一些模拟的骨皮质线
        cv2.line(img, (100, 200), (400, 200), (200, 200, 200), 3)
        
        # 随机添加骨折线
        has_fracture = i % 3 == 0
        if has_fracture:
            cv2.line(img, (250, 150), (250, 250), (150, 150, 150), 2)
        
        # 随机添加出血区域
        has_hemorrhage = i % 5 == 0
        if has_hemorrhage:
            cv2.ellipse(img, (300, 300), (50, 30), 0, 0, 360, (100, 100, 100), -1)
        
        # 保存图像
        img_path = images_dir / f"sample_{i:04d}.jpg"
        cv2.imwrite(str(img_path), img)
        created_files['images'].append(str(img_path))
        
        # 创建标注
        annotation = {
            "image_id": i,
            "file_name": f"sample_{i:04d}.jpg",
            "width": 512,
            "height": 512,
            "annotations": {
                "fracture": {
                    "has_annotation": has_fracture,
                    "bbox": [245, 150, 255, 250] if has_fracture else None,
                    "confidence": 1.0 if has_fracture else 0.0
                },
                "hemorrhage": {
                    "has_annotation": has_hemorrhage,
                    "bbox": [250, 270, 350, 330] if has_hemorrhage else None,
                    "confidence": 1.0 if has_hemorrhage else 0.0
                }
            },
            "report": generate_sample_report(has_fracture, has_hemorrhage),
            "metadata": {
                "patient_id": f"P{i:04d}",
                "study_date": datetime.now().strftime("%Y-%m-%d"),
                "modality": "ultrasound",
                "body_part": "extremity"
            }
        }
        
        # 保存标注
        ann_path = annotations_dir / f"sample_{i:04d}.json"
        with open(ann_path, 'w', encoding='utf-8') as f:
            json.dump(annotation, f, ensure_ascii=False, indent=2)
        created_files['annotations'].append(str(ann_path))
    
    # 创建数据集清单
    manifest = {
        "dataset_name": "Ultrasound Fracture Detection Sample Dataset",
        "version": "1.0.0",
        "num_samples": num_samples,
        "classes": ["fracture", "hemorrhage"],
        "image_size": [512, 512],
        "created_at": datetime.now().isoformat(),
        "samples": [
            {
                "image": f"images/sample_{i:04d}.jpg",
                "annotation": f"annotations/sample_{i:04d}.json"
            }
            for i in range(num_samples)
        ]
    }
    
    manifest_path = output_path / "manifest.json"
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    
    print(f"✓ 已创建 {num_samples} 个样本")
    print(f"  图像目录: {images_dir}")
    print(f"  标注目录: {annotations_dir}")
    print(f"  清单文件: {manifest_path}")
    
    return created_files


def generate_sample_report(has_fracture: bool, has_hemorrhage: bool) -> str:
    """生成示例报告"""
    if has_fracture and has_hemorrhage:
        return "超声检查显示骨皮质连续性中断，可见骨折线影。周围软组织可见低回声区，提示血肿形成。建议进一步X线检查确诊。"
    elif has_fracture:
        return "超声检查显示骨皮质连续性中断，可见骨折线影。周围软组织未见明显异常。建议进一步X线检查确诊。"
    elif has_hemorrhage:
        return "超声检查显示骨皮质连续性良好。周围软组织可见低回声区，考虑血肿可能，建议结合临床病史。"
    else:
        return "超声检查显示骨皮质连续性良好，未见明显骨折线。周围软组织未见异常回声。建议结合临床症状综合判断。"


def validate_data_format(data_dir: str) -> Dict[str, Any]:
    """
    验证数据格式
    
    Args:
        data_dir: 数据目录
        
    Returns:
        验证结果
    """
    data_path = Path(data_dir)
    results = {
        'valid': True,
        'errors': [],
        'warnings': [],
        'stats': {
            'total_images': 0,
            'total_annotations': 0,
            'missing_annotations': 0,
            'invalid_annotations': 0
        }
    }
    
    # 检查目录结构
    if not data_path.exists():
        results['valid'] = False
        results['errors'].append(f"数据目录不存在: {data_dir}")
        return results
    
    images_dir = data_path / "images"
    annotations_dir = data_path / "annotations"
    
    if not images_dir.exists():
        results['warnings'].append("图像目录不存在: images/")
    
    if not annotations_dir.exists():
        results['warnings'].append("标注目录不存在: annotations/")
    
    # 统计图像文件
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
    image_files = list(images_dir.glob("*")) if images_dir.exists() else []
    image_files = [f for f in image_files if f.suffix.lower() in image_extensions]
    results['stats']['total_images'] = len(image_files)
    
    # 统计标注文件
    annotation_files = list(annotations_dir.glob("*.json")) if annotations_dir.exists() else []
    results['stats']['total_annotations'] = len(annotation_files)
    
    # 检查图像-标注配对
    for img_file in image_files:
        ann_file = annotations_dir / f"{img_file.stem}.json"
        if not ann_file.exists():
            results['stats']['missing_annotations'] += 1
            results['warnings'].append(f"缺少标注: {img_file.name}")
    
    # 验证标注格式
    for ann_file in annotation_files:
        try:
            with open(ann_file, 'r', encoding='utf-8') as f:
                ann = json.load(f)
            
            # 检查必要字段
            required_fields = ['image_id', 'annotations']
            for field in required_fields:
                if field not in ann:
                    results['stats']['invalid_annotations'] += 1
                    results['errors'].append(f"标注缺少字段 '{field}': {ann_file.name}")
                    break
            
        except json.JSONDecodeError:
            results['stats']['invalid_annotations'] += 1
            results['errors'].append(f"JSON解析错误: {ann_file.name}")
        except Exception as e:
            results['stats']['invalid_annotations'] += 1
            results['errors'].append(f"标注读取错误: {ann_file.name} - {str(e)}")
    
    # 设置验证状态
    if results['stats']['invalid_annotations'] > 0:
        results['valid'] = False
    
    # 打印摘要
    print(f"\n数据验证结果:")
    print(f"  图像数量: {results['stats']['total_images']}")
    print(f"  标注数量: {results['stats']['total_annotations']}")
    print(f"  缺少标注: {results['stats']['missing_annotations']}")
    print(f"  无效标注: {results['stats']['invalid_annotations']}")
    print(f"  验证状态: {'✓ 通过' if results['valid'] else '✗ 失败'}")
    
    if results['errors']:
        print(f"\n错误 ({len(results['errors'])}):")
        for err in results['errors'][:5]:
            print(f"  - {err}")
    
    if results['warnings']:
        print(f"\n警告 ({len(results['warnings'])}):")
        for warn in results['warnings'][:5]:
            print(f"  - {warn}")
    
    return results


def convert_bbox_format(bbox: List[float], from_format: str, to_format: str) -> List[float]:
    """
    转换边界框格式
    
    Args:
        bbox: 边界框坐标
        from_format: 源格式 ('xyxy', 'xywh', 'cxcywh')
        to_format: 目标格式
        
    Returns:
        转换后的边界框
    """
    if from_format == to_format:
        return bbox
    
    # 转换为xyxy格式
    if from_format == 'xywh':
        x, y, w, h = bbox
        xyxy = [x, y, x + w, y + h]
    elif from_format == 'cxcywh':
        cx, cy, w, h = bbox
        xyxy = [cx - w/2, cy - h/2, cx + w/2, cy + h/2]
    else:
        xyxy = bbox
    
    # 从xyxy转换为目标格式
    if to_format == 'xyxy':
        return xyxy
    elif to_format == 'xywh':
        return [xyxy[0], xyxy[1], xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]]
    elif to_format == 'cxcywh':
        w = xyxy[2] - xyxy[0]
        h = xyxy[3] - xyxy[1]
        return [xyxy[0] + w/2, xyxy[1] + h/2, w, h]
    
    return bbox


def split_dataset(
    data_dir: str,
    output_dir: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42
) -> Dict[str, List[str]]:
    """
    划分数据集
    
    Args:
        data_dir: 数据目录
        output_dir: 输出目录
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
        seed: 随机种子
        
    Returns:
        划分结果
    """
    np.random.seed(seed)
    
    data_path = Path(data_dir)
    images_dir = data_path / "images"
    
    if not images_dir.exists():
        raise ValueError(f"图像目录不存在: {images_dir}")
    
    # 获取所有图像文件
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
    image_files = [f.stem for f in images_dir.glob("*") if f.suffix.lower() in image_extensions]
    
    # 打乱顺序
    np.random.shuffle(image_files)
    
    # 计算划分点
    n = len(image_files)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    
    splits = {
        'train': image_files[:train_end],
        'val': image_files[train_end:val_end],
        'test': image_files[val_end:]
    }
    
    # 保存划分结果
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for split_name, files in splits.items():
        split_file = output_path / f"{split_name}.txt"
        with open(split_file, 'w', encoding='utf-8') as f:
            for file_stem in files:
                f.write(f"{file_stem}\n")
        
        print(f"  {split_name}: {len(files)} 样本 -> {split_file}")
    
    return splits


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='数据工具')
    parser.add_argument('--create_sample', type=str, help='创建示例数据到指定目录')
    parser.add_argument('--validate', type=str, help='验证数据目录')
    parser.add_argument('--num_samples', type=int, default=10, help='示例数据数量')
    
    args = parser.parse_args()
    
    if args.create_sample:
        create_sample_data(args.create_sample, args.num_samples)
    elif args.validate:
        validate_data_format(args.validate)
    else:
        parser.print_help()