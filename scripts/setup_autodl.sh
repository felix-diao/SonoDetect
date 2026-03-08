#!/bin/bash
# ============================================================
# SonoDetect AutoDL 一键部署脚本
# ============================================================

set -e

echo "============================================================"
echo "SonoDetect AutoDL 环境配置"
echo "============================================================"

# 配置环境变量
export HF_HOME=/root/autodl-tmp/huggingface
export TRANSFORMERS_CACHE=/root/autodl-tmp/huggingface/transformers
export DATA_DIR=/root/autodl-tmp/data

# 创建目录
mkdir -p /root/autodl-tmp/huggingface
mkdir -p /root/autodl-tmp/data
mkdir -p /root/autodl-tmp/checkpoints
mkdir -p /root/autodl-tmp/logs

echo "[1/5] 检查GPU环境..."
nvidia-smi
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}')"

echo "[2/5] 安装依赖..."
pip install -q --upgrade pip
pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu118 || true
pip install -q transformers>=4.41.0
pip install -q sentence-transformers
pip install -q faiss-gpu || pip install -q faiss-cpu
pip install -q opencv-python-headless
pip install -q pyyaml tqdm tensorboard
pip install -q scikit-learn scipy
pip install -q pillow

echo "[3/5] 验证安装..."
python -c "
import torch
import transformers
import cv2
import numpy as np
print('✓ All core dependencies installed')
print(f'  - PyTorch: {torch.__version__}')
print(f'  - Transformers: {transformers.__version__}')
print(f'  - OpenCV: {cv2.__version__}')
print(f'  - NumPy: {np.__version__}')
print(f'  - CUDA: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  - GPU: {torch.cuda.get_device_name(0)}')
    print(f'  - VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')
"

echo "[4/5] 下载InternVL预训练权重（可选，首次运行时自动下载）..."
echo "提示：模型会在首次训练时自动下载到 /root/autodl-tmp/huggingface"

echo "[5/5] 配置完成！"
echo ""
echo "============================================================"
echo "使用说明"
echo "============================================================"
echo ""
echo "1. 上传数据到: /root/autodl-tmp/data/"
echo "   目录结构:"
echo "   /root/autodl-tmp/data/"
echo "   ├── train/"
echo "   │   ├── images/"
echo "   │   └── annotations.json"
echo "   └── val/"
echo "       ├── images/"
echo "       └── annotations.json"
echo ""
echo "2. 开始训练:"
echo "   cd /root/autodl-tmp/SonoDetect"
echo "   python main.py --config configs/plan_C.yaml"
echo ""
echo "3. 使用tmux防止断连:"
echo "   tmux new -s train"
echo "   python main.py --config configs/plan_C.yaml 2>&1 | tee train.log"
echo ""
echo "4. 监控训练:"
echo "   tensorboard --logdir /root/autodl-tmp/logs --port 6006"
echo ""
echo "============================================================"
echo "GPU配置推荐"
echo "============================================================"
echo ""
echo "| 方案 | GPU | 显存 | 价格参考 |"
echo "|------|-----|------|----------|"
echo "| 方案C (LoRA) ⭐ | RTX 4090 | 24GB | ~2-4元/时 |"
echo "| 方案B (两阶段) | A800/A100 | 40GB | ~8-12元/时 |"
echo "| 方案A (全参数) | A100 | 80GB | ~15-20元/时 |"
echo ""
echo "推荐：RTX 4090 + 方案C (LoRA) 最经济实惠！"
echo "============================================================"