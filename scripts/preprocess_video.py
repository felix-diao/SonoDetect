"""
视频预处理模块
用于超声视频抽帧和光流对齐

功能：
- 视频抽帧（关键帧提取，去除运动模糊帧）
- 光流对齐（帧间运动补偿）
"""

import os
import argparse
import cv2
import numpy as np
from tqdm import tqdm
from typing import List, Tuple, Optional


def compute_blur_score(image: np.ndarray) -> float:
    """
    计算图像模糊度分数（拉普拉斯方差）
    
    Args:
        image: 输入图像
        
    Returns:
        模糊度分数（越低越模糊）
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def extract_key_frames(
    video_path: str,
    output_dir: str,
    fps: int = 5,
    blur_threshold: float = 100,
    min_frame_interval: int = 1
) -> dict:
    """
    从超声视频中提取清晰帧
    
    Args:
        video_path: 视频文件路径
        output_dir: 输出目录
        fps: 目标帧率（超声视频30fps，抽到5fps即可，减少冗余）
        blur_threshold: 拉普拉斯方差低于此值的帧视为模糊帧，丢弃
        min_frame_interval: 最小帧间隔
        
    Returns:
        提取统计信息
    """
    os.makedirs(output_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"错误: 无法打开视频 {video_path}")
        return {'total_frames': 0, 'saved_frames': 0}
    
    orig_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if orig_fps <= 0:
        orig_fps = 30  # 默认帧率
    
    interval = max(int(orig_fps / fps), min_frame_interval)
    
    print(f"视频信息:")
    print(f"  原始帧率: {orig_fps:.1f} fps")
    print(f"  总帧数: {total_frames}")
    print(f"  抽帧间隔: {interval}")
    print(f"  模糊阈值: {blur_threshold}")
    
    frame_idx = 0
    saved_idx = 0
    blur_stats = []
    
    # 获取视频名称作为子目录
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    frame_output_dir = os.path.join(output_dir, video_name)
    os.makedirs(frame_output_dir, exist_ok=True)
    
    with tqdm(total=total_frames, desc="抽帧中") as pbar:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx % interval == 0:
                # 计算模糊度
                blur_score = compute_blur_score(frame)
                blur_stats.append(blur_score)
                
                if blur_score >= blur_threshold:
                    out_path = os.path.join(frame_output_dir, f"frame_{saved_idx:05d}.jpg")
                    cv2.imwrite(out_path, frame)
                    saved_idx += 1
            
            frame_idx += 1
            pbar.update(1)
    
    cap.release()
    
    # 统计
    stats = {
        'total_frames': frame_idx,
        'saved_frames': saved_idx,
        'rejected_frames': (frame_idx // interval) - saved_idx,
        'avg_blur_score': np.mean(blur_stats) if blur_stats else 0,
        'video_name': video_name,
        'output_dir': frame_output_dir
    }
    
    print(f"\n抽帧完成:")
    print(f"  原始帧数: {stats['total_frames']}")
    print(f"  保留帧数: {stats['saved_frames']}")
    print(f"  模糊丢弃: {stats['rejected_frames']}")
    print(f"  平均清晰度: {stats['avg_blur_score']:.1f}")
    print(f"  输出目录: {stats['output_dir']}")
    
    return stats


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
            print(f"光流计算失败 (帧 {i}): {e}")
            warped.append(frame)
    
    return warped


def process_temporal_windows(
    frames_dir: str,
    output_dir: str,
    window_size: int = 5,
    use_optical_flow: bool = True,
    stride: int = 1
) -> dict:
    """
    处理时序窗口，生成对齐后的帧序列
    
    Args:
        frames_dir: 输入帧目录
        output_dir: 输出目录
        window_size: 时序窗口大小
        use_optical_flow: 是否使用光流对齐
        stride: 窗口滑动步长
        
    Returns:
        处理统计信息
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取所有帧文件
    frame_files = sorted([
        f for f in os.listdir(frames_dir)
        if f.endswith(('.jpg', '.png', '.bmp'))
    ])
    
    if len(frame_files) < window_size:
        print(f"警告: 帧数不足 ({len(frame_files)} < {window_size})")
        return {'windows_processed': 0}
    
    print(f"处理 {len(frame_files)} 帧，窗口大小 {window_size}")
    
    # 读取所有帧
    frames = []
    for f in frame_files:
        img = cv2.imread(os.path.join(frames_dir, f))
        if img is not None:
            if len(img.shape) == 3:
                frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            else:
                frames.append(img)
    
    # 滑动窗口处理
    windows_processed = 0
    half_window = window_size // 2
    
    for i in tqdm(range(half_window, len(frames) - half_window, stride), desc="处理窗口"):
        window_frames = frames[i - half_window:i + half_window + 1]
        
        # 光流对齐
        if use_optical_flow:
            aligned_frames = compute_optical_flow_warp(window_frames)
        else:
            aligned_frames = window_frames
        
        # 保存中心帧（对齐后）
        center_idx = half_window
        center_frame = aligned_frames[center_idx]
        
        # 保存到输出目录
        out_path = os.path.join(output_dir, frame_files[i])
        cv2.imwrite(out_path, cv2.cvtColor(center_frame, cv2.COLOR_GRAY2BGR))
        windows_processed += 1
    
    print(f"处理完成: {windows_processed} 个窗口")
    
    return {'windows_processed': windows_processed}


def batch_process_videos(
    input_dir: str,
    output_dir: str,
    fps: int = 5,
    blur_threshold: float = 100,
    use_optical_flow: bool = True
) -> dict:
    """
    批量处理视频目录
    
    Args:
        input_dir: 输入视频目录
        output_dir: 输出目录
        fps: 目标帧率
        blur_threshold: 模糊阈值
        use_optical_flow: 是否使用光流对齐
        
    Returns:
        批量处理统计信息
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 查找所有视频文件
    video_extensions = ('.mp4', '.avi', '.mov', '.mkv', '.wmv')
    video_files = []
    for f in os.listdir(input_dir):
        if f.lower().endswith(video_extensions):
            video_files.append(os.path.join(input_dir, f))
    
    if not video_files:
        print(f"警告: 在 {input_dir} 中未找到视频文件")
        return {'videos_processed': 0}
    
    print(f"找到 {len(video_files)} 个视频文件")
    
    # 批量处理
    all_stats = []
    frames_output_dir = os.path.join(output_dir, 'frames')
    aligned_output_dir = os.path.join(output_dir, 'aligned')
    
    for video_path in tqdm(video_files, desc="处理视频"):
        # 抽帧
        stats = extract_key_frames(
            video_path,
            frames_output_dir,
            fps=fps,
            blur_threshold=blur_threshold
        )
        
        # 光流对齐（如果启用）
        if use_optical_flow and stats['saved_frames'] > 0:
            video_name = stats['video_name']
            process_temporal_windows(
                os.path.join(frames_output_dir, video_name),
                os.path.join(aligned_output_dir, video_name),
                window_size=5,
                use_optical_flow=True
            )
        
        all_stats.append(stats)
    
    # 汇总
    total_stats = {
        'videos_processed': len(video_files),
        'total_frames': sum(s['total_frames'] for s in all_stats),
        'total_saved': sum(s['saved_frames'] for s in all_stats),
        'total_rejected': sum(s['rejected_frames'] for s in all_stats)
    }
    
    print(f"\n批量处理完成:")
    print(f"  处理视频: {total_stats['videos_processed']}")
    print(f"  总帧数: {total_stats['total_frames']}")
    print(f"  保留帧数: {total_stats['total_saved']}")
    print(f"  丢弃帧数: {total_stats['total_rejected']}")
    
    return total_stats


def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(description='超声视频预处理')
    
    subparsers = parser.add_subparsers(dest='command', help='子命令')
    
    # 单视频抽帧
    extract_parser = subparsers.add_parser('extract', help='提取关键帧')
    extract_parser.add_argument('--video', type=str, required=True, help='视频文件路径')
    extract_parser.add_argument('--output', type=str, required=True, help='输出目录')
    extract_parser.add_argument('--fps', type=int, default=5, help='目标帧率')
    extract_parser.add_argument('--blur_threshold', type=float, default=100, help='模糊阈值')
    
    # 批量处理
    batch_parser = subparsers.add_parser('batch', help='批量处理视频')
    batch_parser.add_argument('--input_dir', type=str, required=True, help='输入视频目录')
    batch_parser.add_argument('--output_dir', type=str, required=True, help='输出目录')
    batch_parser.add_argument('--fps', type=int, default=5, help='目标帧率')
    batch_parser.add_argument('--blur_threshold', type=float, default=100, help='模糊阈值')
    batch_parser.add_argument('--no_optical_flow', action='store_true', help='禁用光流对齐')
    
    # 光流对齐
    align_parser = subparsers.add_parser('align', help='光流对齐')
    align_parser.add_argument('--frames_dir', type=str, required=True, help='帧目录')
    align_parser.add_argument('--output_dir', type=str, required=True, help='输出目录')
    align_parser.add_argument('--window_size', type=int, default=5, help='窗口大小')
    
    args = parser.parse_args()
    
    if args.command == 'extract':
        extract_key_frames(args.video, args.output, args.fps, args.blur_threshold)
    elif args.command == 'batch':
        batch_process_videos(
            args.input_dir,
            args.output_dir,
            args.fps,
            args.blur_threshold,
            use_optical_flow=not args.no_optical_flow
        )
    elif args.command == 'align':
        process_temporal_windows(
            args.frames_dir,
            args.output_dir,
            args.window_size,
            use_optical_flow=True
        )
    else:
        parser.print_help()


if __name__ == '__main__':
    main()