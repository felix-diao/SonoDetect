"""
超声影像增强预处理模块

四步增强流水线：
1. 分辨率归一化到512x512
2. CLAHE对比度增强
3. NLM散斑噪声抑制
4. Unsharp Masking骨皮质边缘锐化

用法：
    python scripts/enhance_images.py --input_dir data/frames/ --output_dir data/enhanced/
"""

import os
import argparse
import cv2
import numpy as np
from tqdm import tqdm
from typing import Tuple, Optional


def enhance_ultrasound(
    image: np.ndarray,
    target_size: Tuple[int, int] = (512, 512),
    clahe_clip: float = 2.0,
    denoise_h: int = 10,
    sharpen_sigma: float = 2.0
) -> np.ndarray:
    """
    超声影像四步增强流水线
    
    Step 0: 分辨率归一化到512×512
        - 超声成像分辨率本就有限，过高分辨率只引入更多散斑噪声
        - 512×512是兼顾精度与速度的最优平衡点
    
    Step 1: CLAHE对比度增强
        - 解决超声整体对比度低的问题
        - 用"局部"对比度增强（而非全局），避免过增强伪影区域
        - clipLimit=2.0是超声的推荐值
    
    Step 2: NLM散斑噪声抑制
        - 超声散斑（Speckle）是相干干涉产生的颗粒状噪声
        - NLM（Non-Local Means）比高斯模糊更好地保留边缘
    
    Step 3: Unsharp Masking骨皮质边缘锐化
        - 增强骨折线的线状边缘，让FPN浅层特征更容易捕捉
    
    Args:
        image: 输入图像（BGR格式）
        target_size: 目标分辨率，默认(512, 512)
        clahe_clip: CLAHE限幅阈值，默认2.0
        denoise_h: NLM滤波强度，默认10
        sharpen_sigma: Unsharp锐化sigma值，默认2.0
        
    Returns:
        增强后的图像（BGR格式）
    """
    # Step 0: 统一分辨率（在所有增强之前做）
    if image.shape[0] != target_size[1] or image.shape[1] != target_size[0]:
        image = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
    
    # 转灰度（超声图像本质是灰度图）
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Step 1: CLAHE（限制对比度自适应直方图均衡化）
    clahe = cv2.createCLAHE(
        clipLimit=clahe_clip,
        tileGridSize=(8, 8)  # 局部窗口大小，512×512下推荐(8,8)
    )
    enhanced = clahe.apply(gray)
    
    # Step 2: NLM散斑抑制
    denoised = cv2.fastNlMeansDenoising(
        enhanced,
        h=denoise_h,              # 滤波强度，超声推荐8-12
        templateWindowSize=7,
        searchWindowSize=21
    )
    
    # Step 3: Unsharp Masking边缘锐化（专门增强骨皮质线）
    blurred = cv2.GaussianBlur(denoised, (0, 0), sigmaX=sharpen_sigma)
    sharpened = cv2.addWeighted(
        denoised, 1.5,     # 原图权重
        blurred, -0.5,     # 减去模糊图，等效于加上高频边缘
        0
    )
    
    # 转回3通道（InternVL2期望RGB输入）
    result = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)
    
    return result


def batch_enhance(
    input_dir: str,
    output_dir: str,
    target_size: Tuple[int, int] = (512, 512),
    clahe_clip: float = 2.0,
    denoise_h: int = 10,
    sharpen_sigma: float = 2.0,
    extensions: tuple = ('.jpg', '.png', '.bmp', '.tiff')
) -> dict:
    """
    批量处理所有抽帧图像
    
    Args:
        input_dir: 输入目录
        output_dir: 输出目录
        target_size: 目标分辨率
        clahe_clip: CLAHE限幅阈值
        denoise_h: NLM滤波强度
        sharpen_sigma: Unsharp锐化sigma值
        extensions: 支持的图像格式
        
    Returns:
        处理统计信息
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 收集所有图像文件
    image_files = []
    for root, dirs, files in os.walk(input_dir):
        for fname in files:
            if fname.lower().endswith(extensions):
                image_files.append(os.path.join(root, fname))
    
    if not image_files:
        print(f"警告: 在 {input_dir} 中未找到图像文件")
        return {'total': 0, 'success': 0, 'failed': 0}
    
    print(f"找到 {len(image_files)} 个图像文件")
    
    # 处理统计
    stats = {'total': len(image_files), 'success': 0, 'failed': 0, 'failed_files': []}
    
    # 批量处理
    for img_path in tqdm(image_files, desc="增强图像"):
        try:
            # 读取图像
            img = cv2.imread(img_path)
            if img is None:
                stats['failed'] += 1
                stats['failed_files'].append(img_path)
                continue
            
            # 增强
            enhanced = enhance_ultrasound(
                img,
                target_size=target_size,
                clahe_clip=clahe_clip,
                denoise_h=denoise_h,
                sharpen_sigma=sharpen_sigma
            )
            
            # 构建输出路径（保持相对目录结构）
            rel_path = os.path.relpath(img_path, input_dir)
            out_path = os.path.join(output_dir, rel_path)
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            
            # 保存
            cv2.imwrite(out_path, enhanced)
            stats['success'] += 1
            
        except Exception as e:
            stats['failed'] += 1
            stats['failed_files'].append(f"{img_path}: {str(e)}")
    
    # 打印统计
    print(f"\n处理完成:")
    print(f"  成功: {stats['success']}")
    print(f"  失败: {stats['failed']}")
    
    if stats['failed_files']:
        print(f"\n失败文件列表（前5个）:")
        for f in stats['failed_files'][:5]:
            print(f"  - {f}")
    
    return stats


def visualize_enhancement(
    image_path: str,
    output_path: Optional[str] = None,
    target_size: Tuple[int, int] = (512, 512)
) -> np.ndarray:
    """
    可视化增强效果对比
    
    Args:
        image_path: 输入图像路径
        output_path: 输出图像路径（可选）
        target_size: 目标分辨率
        
    Returns:
        对比图（原始 | CLAHE | 去噪 | 锐化）
    """
    # 读取图像
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"无法读取图像: {image_path}")
    
    # 调整大小
    img_resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
    
    # 转灰度
    if len(img_resized.shape) == 3:
        gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_resized.copy()
    
    # Step 1: CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_result = clahe.apply(gray)
    
    # Step 2: NLM去噪
    denoised = cv2.fastNlMeansDenoising(clahe_result, h=10, templateWindowSize=7, searchWindowSize=21)
    
    # Step 3: Unsharp锐化
    blurred = cv2.GaussianBlur(denoised, (0, 0), sigmaX=2.0)
    sharpened = cv2.addWeighted(denoised, 1.5, blurred, -0.5, 0)
    
    # 创建对比图
    comparison = np.hstack([
        cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(clahe_result, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)
    ])
    
    # 添加标签
    labels = ['原始', 'CLAHE', 'NLM去噪', 'Unsharp锐化']
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, label in enumerate(labels):
        x = i * target_size[0] + 10
        cv2.putText(comparison, label, (x, 30), font, 0.7, (0, 255, 0), 2)
    
    # 保存
    if output_path:
        cv2.imwrite(output_path, comparison)
        print(f"对比图已保存: {output_path}")
    
    return comparison


def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(description='超声影像增强预处理')
    parser.add_argument('--input_dir', type=str, required=True, help='输入目录')
    parser.add_argument('--output_dir', type=str, required=True, help='输出目录')
    parser.add_argument('--target_size', type=int, default=512, help='目标分辨率')
    parser.add_argument('--clahe_clip', type=float, default=2.0, help='CLAHE限幅阈值')
    parser.add_argument('--denoise_h', type=int, default=10, help='NLM滤波强度')
    parser.add_argument('--sharpen_sigma', type=float, default=2.0, help='Unsharp锐化sigma')
    parser.add_argument('--visualize', type=str, default=None, help='可视化单张图像并保存')
    
    args = parser.parse_args()
    
    if args.visualize:
        # 可视化模式
        visualize_enhancement(args.visualize, args.output_dir)
    else:
        # 批量处理模式
        batch_enhance(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            target_size=(args.target_size, args.target_size),
            clahe_clip=args.clahe_clip,
            denoise_h=args.denoise_h,
            sharpen_sigma=args.sharpen_sigma
        )


if __name__ == '__main__':
    main()