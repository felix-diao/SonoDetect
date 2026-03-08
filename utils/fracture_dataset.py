"""
骨折数据集加载器
适配 LabelMe 格式的骨折已标记数据集
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from torch.utils.data import Dataset
import torch
from PIL import Image
import torchvision.transforms as transforms


class FractureDataset(Dataset):
    """
    骨折超声数据集
    
    数据目录结构:
    骨折已标记/
    ├── AZW-11_XINGMEI_20220329_091547_0003/
    │   ├── AZW-11_XINGMEI_20220329_091547_0003_frame0.jpg
    │   ├── AZW-11_XINGMEI_20220329_091547_0003_frame0.json
    │   ├── AZW-11_XINGMEI_20220329_091547_0003_frame10.jpg
    │   ├── AZW-11_XINGMEI_20220329_091547_0003_frame10.json
    │   └── ...
    └── ...
    
    LabelMe JSON 格式:
    {
        "shapes": [
            {
                "label": "fracture" / "hemorrhage" / "none",
                "points": [[x1, y1], [x2, y2]],
                "shape_type": "rectangle"
            }
        ],
        "imagePath": "...",
        "imageHeight": 600,
        "imageWidth": 800
    }
    """
    
    # 标签映射
    LABEL_MAP = {
        'fracture': 1,
        'hemorrhage': 2,
        'blood': 2,  # 出血的别名
        'none': 0,
        'background': 0
    }
    
    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        image_size: int = 512,
        max_length: int = 2048,
        num_frames: int = 1,
        train_ratio: float = 0.8,
        seed: int = 42,
        transform: Optional[transforms.Compose] = None,
        enhance: bool = False
    ):
        """
        初始化数据集
        
        Args:
            data_dir: 数据目录路径 (骨折已标记 文件夹)
            split: 数据集划分 ('train', 'val', 'test')
            image_size: 图像大小
            max_length: 序列最大长度
            num_frames: 时序帧数
            train_ratio: 训练集比例
            seed: 随机种子
            transform: 自定义变换
            enhance: 是否启用图像增强
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.image_size = image_size
        self.max_length = max_length
        self.num_frames = num_frames
        self.enhance = enhance
        
        # 默认变换
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transform
        
        # 扫描并收集所有样本
        self.samples = self._scan_samples()
        
        # 划分数据集
        self._split_dataset(train_ratio, seed)
        
        print(f"✓ {split} 数据集加载完成: {len(self.samples)} 个样本")
        
    def _scan_samples(self) -> List[Dict]:
        """扫描数据目录，收集所有样本"""
        samples = []
        
        if not self.data_dir.exists():
            print(f"警告: 数据目录不存在: {self.data_dir}")
            return samples
        
        # 遍历所有病例文件夹
        for case_dir in sorted(self.data_dir.iterdir()):
            if not case_dir.is_dir():
                continue
            
            # 收集该病例下的所有帧
            frame_files = {}
            for file in case_dir.glob("*.jpg"):
                # 提取帧号
                stem = file.stem
                json_file = case_dir / f"{stem}.json"
                
                if json_file.exists():
                    frame_files[stem] = {
                        'image': str(file),
                        'json': str(json_file),
                        'case': case_dir.name,
                        'frame': stem
                    }
            
            # 按帧号排序
            sorted_frames = sorted(frame_files.keys())
            
            for frame_name in sorted_frames:
                samples.append(frame_files[frame_name])
        
        return samples
    
    def _split_dataset(self, train_ratio: float, seed: int):
        """划分数据集"""
        np.random.seed(seed)
        
        n = len(self.samples)
        indices = np.random.permutation(n)
        
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * (1 - train_ratio) / 2)
        
        if self.split == 'train':
            selected_indices = indices[:train_end]
        elif self.split == 'val':
            selected_indices = indices[train_end:val_end]
        else:  # test
            selected_indices = indices[val_end:]
        
        self.samples = [self.samples[i] for i in selected_indices]
    
    def _parse_labelme_json(self, json_path: str) -> Dict:
        """解析 LabelMe 格式的 JSON 文件"""
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        annotations = {
            'fracture': {'has_annotation': False, 'bbox': None},
            'hemorrhage': {'has_annotation': False, 'bbox': None}
        }
        
        shapes = data.get('shapes', [])
        
        for shape in shapes:
            label = shape.get('label', '').lower()
            points = shape.get('points', [])
            shape_type = shape.get('shape_type', '')
            
            if len(points) < 2:
                continue
            
            # 获取边界框
            if shape_type == 'rectangle' or len(points) == 2:
                x1, y1 = points[0]
                x2, y2 = points[1]
            else:
                # 多边形转边界框
                xs = [p[0] for p in points]
                ys = [p[1] for p in points]
                x1, y1 = min(xs), min(ys)
                x2, y2 = max(xs), max(ys)
            
            bbox = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
            
            # 分类标签
            if 'fracture' in label or '骨折' in label:
                annotations['fracture'] = {
                    'has_annotation': True,
                    'bbox': bbox
                }
            elif 'hemorrhage' in label or 'blood' in label or '出血' in label or '血肿' in label:
                annotations['hemorrhage'] = {
                    'has_annotation': True,
                    'bbox': bbox
                }
        
        return annotations
    
    def _enhance_image(self, image: np.ndarray) -> np.ndarray:
        """图像增强 (CLAHE + 降噪)"""
        # 转换为LAB颜色空间
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        
        # CLAHE 对比度增强
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        # 合并并转回RGB
        lab = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        # NLM 降噪
        enhanced = cv2.fastNlMeansDenoisingColored(enhanced, None, 10, 10, 7, 21)
        
        return enhanced
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        
        # 加载图像
        image_path = sample['image']
        image = Image.open(image_path).convert('RGB')
        original_size = image.size  # (width, height)
        
        # 图像增强
        if self.enhance:
            image_np = np.array(image)
            image_np = self._enhance_image(image_np)
            image = Image.fromarray(image_np)
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
        
        # 解析标注
        json_path = sample['json']
        annotations = self._parse_labelme_json(json_path)
        
        # 提取骨折和出血标签
        has_fracture = annotations['fracture']['has_annotation']
        has_hemorrhage = annotations['hemorrhage']['has_annotation']
        
        # 归一化边界框坐标
        fracture_bbox = None
        if has_fracture and annotations['fracture']['bbox']:
            bbox = annotations['fracture']['bbox']
            fracture_bbox = [
                bbox[0] / original_size[0],
                bbox[1] / original_size[1],
                bbox[2] / original_size[0],
                bbox[3] / original_size[1]
            ]
        
        hemorrhage_bbox = None
        if has_hemorrhage and annotations['hemorrhage']['bbox']:
            bbox = annotations['hemorrhage']['bbox']
            hemorrhage_bbox = [
                bbox[0] / original_size[0],
                bbox[1] / original_size[1],
                bbox[2] / original_size[0],
                bbox[3] / original_size[1]
            ]
        
        # 模拟语言模型输入 (实际使用时需要 tokenizer)
        input_ids = torch.randint(0, 32000, (self.max_length,))
        attention_mask = torch.ones(self.max_length)
        labels = input_ids.clone()
        
        return {
            'image': image,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
            'fracture_label': torch.tensor(1.0 if has_fracture else 0.0),
            'hemorrhage_label': torch.tensor(1.0 if has_hemorrhage else 0.0),
            'fracture_bbox': torch.tensor(fracture_bbox if fracture_bbox else [0, 0, 0, 0], dtype=torch.float32),
            'hemorrhage_bbox': torch.tensor(hemorrhage_bbox if hemorrhage_bbox else [0, 0, 0, 0], dtype=torch.float32),
            'fracture_has_annotation': torch.tensor(has_fracture),
            'hemorrhage_has_annotation': torch.tensor(has_hemorrhage),
            'image_path': image_path,
            'case_name': sample['case']
        }


def create_fracture_dataloaders(
    data_dir: str,
    batch_size: int = 4,
    image_size: int = 512,
    num_workers: int = 4,
    train_ratio: float = 0.8,
    enhance: bool = False
) -> Tuple:
    """
    创建骨折数据加载器
    
    Args:
        data_dir: 数据目录
        batch_size: 批次大小
        image_size: 图像大小
        num_workers: 数据加载线程数
        train_ratio: 训练集比例
        enhance: 是否启用图像增强
    
    Returns:
        (train_loader, val_loader, test_loader)
    """
    from torch.utils.data import DataLoader
    
    train_dataset = FractureDataset(
        data_dir=data_dir,
        split='train',
        image_size=image_size,
        train_ratio=train_ratio,
        enhance=enhance
    )
    
    val_dataset = FractureDataset(
        data_dir=data_dir,
        split='val',
        image_size=image_size,
        train_ratio=train_ratio,
        enhance=enhance
    )
    
    test_dataset = FractureDataset(
        data_dir=data_dir,
        split='test',
        image_size=image_size,
        train_ratio=train_ratio,
        enhance=enhance
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    # 测试数据集加载
    import argparse
    
    parser = argparse.ArgumentParser(description='骨折数据集测试')
    parser.add_argument('--data_dir', type=str, 
                       default='/root/autodl-tmp/SonoDetect/骨折已标记',
                       help='数据目录路径')
    parser.add_argument('--split', type=str, default='train', help='数据集划分')
    args = parser.parse_args()
    
    print(f"测试数据集: {args.data_dir}")
    
    dataset = FractureDataset(
        data_dir=args.data_dir,
        split=args.split,
        image_size=512,
        enhance=True
    )
    
    print(f"\n数据集大小: {len(dataset)}")
    
    if len(dataset) > 0:
        sample = dataset[0]
        print(f"\n样本键: {sample.keys()}")
        print(f"图像形状: {sample['image'].shape}")
        print(f"骨折标签: {sample['fracture_label'].item()}")
        print(f"出血标签: {sample['hemorrhage_label'].item()}")
        print(f"病例名称: {sample['case_name']}")