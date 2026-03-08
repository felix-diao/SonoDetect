"""
SonoDetect - 超声视频骨折与出血检测系统
主入口文件

功能：
- 模型训练
- 模型推理
- 数据预处理
- 系统检查

用法：
    python main.py train --config configs/plan_B_stage1.yaml
    python main.py inference --image path/to/image.jpg --model results/best_model.pt
    python main.py preprocess --input data/videos/ --output data/frames/
    python main.py check
"""

import os
import sys
import argparse
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))


def run_training(args):
    """运行训练"""
    from scripts.train import main as train_main
    
    # 构建训练参数
    sys.argv = ['train.py', '--config', args.config]
    if args.resume:
        sys.argv.extend(['--resume', args.resume])
    if args.device:
        sys.argv.extend(['--device', args.device])
    
    train_main()


def run_inference(args):
    """运行推理"""
    import torch
    import cv2
    import numpy as np
    
    print(f"\n{'='*60}")
    print("SonoDetect 推理模式")
    print(f"{'='*60}")
    
    # 加载模型
    print(f"\n加载模型: {args.model}")
    
    from models.internvl_wrapper import InternVLWithDetection, ModelConfig
    
    # 创建模型配置
    config = ModelConfig(
        mode='detection',
        detection_head='fpn_dual',
        num_frames=1
    )
    
    model = InternVLWithDetection(config)
    
    # 加载权重（如果提供）
    if args.model and os.path.exists(args.model):
        checkpoint = torch.load(args.model, map_location='cpu')
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print("✓ 模型权重已加载")
    else:
        print("○ 使用未训练的模型（演示模式）")
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    
    # 处理输入
    if args.image:
        # 单图像推理
        print(f"\n处理图像: {args.image}")
        
        img = cv2.imread(args.image)
        if img is None:
            print(f"错误: 无法读取图像 {args.image}")
            return
        
        # 预处理
        from scripts.enhance_images import enhance_ultrasound
        enhanced = enhance_ultrasound(img)
        
        # 转换为张量
        img_tensor = torch.from_numpy(enhanced).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        img_tensor = img_tensor.to(device)
        
        # 推理
        with torch.no_grad():
            # 检测
            det_results = model.detect(img_tensor, threshold=args.threshold)
            
            # 生成报告
            report = model.generate(img_tensor, "请分析这张超声图像")
        
        # 输出结果
        print(f"\n检测结果:")
        print(f"  骨折: {'检测到' if det_results.get('fracture', {}).get('detected', False) else '未检测到'}")
        print(f"  出血: {'检测到' if det_results.get('hemorrhage', {}).get('detected', False) else '未检测到'}")
        
        print(f"\n诊断报告:")
        print(f"  {report}")
        
        # 保存结果
        if args.output:
            output_dir = Path(args.output)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # 保存带标注的图像
            result_img = enhanced.copy()
            
            # 在图像上绘制检测结果
            if det_results.get('fracture', {}).get('detected', False):
                cv2.putText(result_img, "Fracture Detected", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            if det_results.get('hemorrhage', {}).get('detected', False):
                cv2.putText(result_img, "Hemorrhage Detected", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            output_path = output_dir / f"result_{Path(args.image).stem}.jpg"
            cv2.imwrite(str(output_path), result_img)
            print(f"\n✓ 结果已保存: {output_path}")
            
            # 保存报告
            report_path = output_dir / f"report_{Path(args.image).stem}.txt"
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(f"图像: {args.image}\n")
                f.write(f"骨折检测: {'阳性' if det_results.get('fracture', {}).get('detected', False) else '阴性'}\n")
                f.write(f"出血检测: {'阳性' if det_results.get('hemorrhage', {}).get('detected', False) else '阴性'}\n")
                f.write(f"\n诊断报告:\n{report}\n")
            print(f"✓ 报告已保存: {report_path}")
    
    elif args.input_dir:
        # 批量推理
        print(f"\n批量处理目录: {args.input_dir}")
        
        input_path = Path(args.input_dir)
        image_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
        image_files = [f for f in input_path.rglob('*') if f.suffix.lower() in image_extensions]
        
        print(f"找到 {len(image_files)} 个图像文件")
        
        results = []
        for img_path in image_files:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            enhanced = enhance_ultrasound(img)
            img_tensor = torch.from_numpy(enhanced).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            img_tensor = img_tensor.to(device)
            
            with torch.no_grad():
                det_results = model.detect(img_tensor, threshold=args.threshold)
            
            results.append({
                'file': str(img_path),
                'fracture': det_results.get('fracture', {}).get('detected', False),
                'hemorrhage': det_results.get('hemorrhage', {}).get('detected', False)
            })
        
        # 统计结果
        fracture_count = sum(1 for r in results if r['fracture'])
        hemorrhage_count = sum(1 for r in results if r['hemorrhage'])
        
        print(f"\n批量处理结果:")
        print(f"  总图像数: {len(results)}")
        print(f"  检测到骨折: {fracture_count}")
        print(f"  检测到出血: {hemorrhage_count}")


def run_preprocess(args):
    """运行数据预处理"""
    from scripts.enhance_images import batch_enhance
    from scripts.preprocess_video import extract_key_frames, batch_process_videos
    
    print(f"\n{'='*60}")
    print("SonoDetect 数据预处理")
    print(f"{'='*60}")
    
    if args.mode == 'enhance':
        # 图像增强
        print(f"\n图像增强模式")
        batch_enhance(
            input_dir=args.input,
            output_dir=args.output,
            target_size=(args.size, args.size)
        )
    
    elif args.mode == 'extract':
        # 视频抽帧
        print(f"\n视频抽帧模式")
        if args.video:
            extract_key_frames(
                video_path=args.video,
                output_dir=args.output,
                fps=args.fps,
                blur_threshold=args.blur_threshold
            )
        else:
            batch_process_videos(
                input_dir=args.input,
                output_dir=args.output,
                fps=args.fps,
                blur_threshold=args.blur_threshold,
                use_optical_flow=not args.no_optical_flow
            )
    
    print("\n✓ 预处理完成")


def run_check(args):
    """运行系统检查"""
    import sanity_check
    
    # 构建检查参数
    sys.argv = ['sanity_check.py']
    
    if args.quick:
        sys.argv.append('--quick')
    if args.create_sample:
        sys.argv.extend(['--create_sample', '--data_dir', args.data_dir or 'data/sample'])
    if args.skip_model:
        sys.argv.append('--skip_model')
    
    sanity_check.main()


def run_evaluate(args):
    """运行评估"""
    import torch
    import json
    from pathlib import Path
    
    print(f"\n{'='*60}")
    print("SonoDetect 模型评估")
    print(f"{'='*60}")
    
    from models.internvl_wrapper import InternVLWithDetection, ModelConfig
    from utils.metrics import compute_metrics, format_metrics_report
    
    # 加载模型
    config = ModelConfig(mode='detection', detection_head='fpn_dual')
    model = InternVLWithDetection(config)
    
    if args.model and os.path.exists(args.model):
        checkpoint = torch.load(args.model, map_location='cpu')
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"✓ 加载模型: {args.model}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    
    # 加载数据
    data_path = Path(args.data_dir)
    images_dir = data_path / "images"
    annotations_dir = data_path / "annotations"
    
    if not images_dir.exists():
        print(f"错误: 图像目录不存在 {images_dir}")
        return
    
    # 收集数据
    predictions = []
    targets = []
    
    image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
    
    from scripts.enhance_images import enhance_ultrasound
    from tqdm import tqdm
    
    print(f"\n评估 {len(image_files)} 个样本...")
    
    for img_path in tqdm(image_files):
        # 加载图像
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        enhanced = enhance_ultrasound(img)
        img_tensor = torch.from_numpy(enhanced).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        img_tensor = img_tensor.to(device)
        
        # 推理
        with torch.no_grad():
            det_results = model.detect(img_tensor, threshold=args.threshold)
        
        predictions.append(det_results)
        
        # 加载标注
        ann_path = annotations_dir / f"{img_path.stem}.json"
        if ann_path.exists():
            with open(ann_path, 'r', encoding='utf-8') as f:
                ann = json.load(f)
            targets.append(ann.get('annotations', {}))
        else:
            targets.append({})
    
    # 计算指标
    metrics = compute_metrics(predictions, targets)
    
    # 输出报告
    report = format_metrics_report(metrics)
    print(report)
    
    # 保存结果
    if args.output:
        output_path = Path(args.output)
        output_path.mkdir(parents=True, exist_ok=True)
        
        with open(output_path / "evaluation_results.json", 'w', encoding='utf-8') as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        
        with open(output_path / "evaluation_report.txt", 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"\n✓ 结果已保存到 {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='SonoDetect - 超声视频骨折与出血检测系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 训练模型
  python main.py train --config configs/plan_B_stage1.yaml

  # 单图像推理
  python main.py inference --image data/sample/images/sample_0001.jpg

  # 批量推理
  python main.py inference --input_dir data/sample/images/

  # 数据预处理 - 图像增强
  python main.py preprocess --mode enhance --input data/raw/ --output data/enhanced/

  # 数据预处理 - 视频抽帧
  python main.py preprocess --mode extract --input data/videos/ --output data/frames/

  # 系统检查
  python main.py check --create_sample

  # 模型评估
  python main.py evaluate --data_dir data/sample/ --model results/best_model.pt
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='子命令')
    
    # 训练命令
    train_parser = subparsers.add_parser('train', help='训练模型')
    train_parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    train_parser.add_argument('--resume', type=str, default=None, help='恢复训练的检查点')
    train_parser.add_argument('--device', type=str, default='cuda', help='训练设备')
    
    # 推理命令
    inference_parser = subparsers.add_parser('inference', help='模型推理')
    inference_parser.add_argument('--image', type=str, help='输入图像路径')
    inference_parser.add_argument('--input_dir', type=str, help='输入图像目录（批量模式）')
    inference_parser.add_argument('--model', type=str, help='模型权重路径')
    inference_parser.add_argument('--output', type=str, help='输出目录')
    inference_parser.add_argument('--threshold', type=float, default=0.5, help='检测阈值')
    inference_parser.add_argument('--device', type=str, default='cuda', help='推理设备')
    
    # 预处理命令
    preprocess_parser = subparsers.add_parser('preprocess', help='数据预处理')
    preprocess_parser.add_argument('--mode', type=str, choices=['enhance', 'extract'], 
                                   required=True, help='预处理模式')
    preprocess_parser.add_argument('--input', type=str, help='输入目录')
    preprocess_parser.add_argument('--video', type=str, help='视频文件路径')
    preprocess_parser.add_argument('--output', type=str, required=True, help='输出目录')
    preprocess_parser.add_argument('--size', type=int, default=512, help='目标图像大小')
    preprocess_parser.add_argument('--fps', type=int, default=5, help='抽帧帧率')
    preprocess_parser.add_argument('--blur_threshold', type=float, default=100, help='模糊阈值')
    preprocess_parser.add_argument('--no_optical_flow', action='store_true', help='禁用光流对齐')
    
    # 检查命令
    check_parser = subparsers.add_parser('check', help='系统检查')
    check_parser.add_argument('--quick', action='store_true', help='快速检查')
    check_parser.add_argument('--create_sample', action='store_true', help='创建示例数据')
    check_parser.add_argument('--data_dir', type=str, default='data/sample', help='数据目录')
    check_parser.add_argument('--skip_model', action='store_true', help='跳过模型测试')
    
    # 评估命令
    eval_parser = subparsers.add_parser('evaluate', help='模型评估')
    eval_parser.add_argument('--data_dir', type=str, required=True, help='数据目录')
    eval_parser.add_argument('--model', type=str, help='模型权重路径')
    eval_parser.add_argument('--output', type=str, help='输出目录')
    eval_parser.add_argument('--threshold', type=float, default=0.5, help='检测阈值')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        run_training(args)
    elif args.command == 'inference':
        run_inference(args)
    elif args.command == 'preprocess':
        run_preprocess(args)
    elif args.command == 'check':
        run_check(args)
    elif args.command == 'evaluate':
        run_evaluate(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()