# SonoDetect - 超声视频骨折与出血检测系统

基于医学多模态大语言模型（Medical MLLM）的超声视频骨折与出血检测系统。

## 🎯 项目特性

- **双任务检测架构**：同时检测骨折线和出血区域
- **多尺度特征融合**：FPN架构融合浅层（骨折线）和深层（出血区域）特征
- **时序帧聚合**：利用光流对齐增强时序一致性
- **影像增强流水线**：CLAHE + NLM + Unsharp Masking
- **Focal Loss**：处理正负样本不平衡
- **RAG检索增强**：知识库支持的不确定性表达

## 📁 项目结构

```
SonoDetect/
├── configs/                    # 配置文件
│   ├── plan_A.yaml            # 方案A：仅LLM微调
│   ├── plan_B_stage1.yaml     # 方案B第一阶段：检测头预训练
│   ├── plan_B_stage2.yaml     # 方案B第二阶段：联合微调
│   ├── plan_C.yaml            # 方案C：RAG增强
│   ├── debug.yaml             # 调试配置
│   └── ablation_*.yaml        # 消融实验配置
├── models/                     # 模型模块
│   ├── detection_head.py      # 双任务FPN检测头
│   ├── temporal_aggregation.py # 时序帧聚合
│   ├── internvl_wrapper.py    # InternVL2封装
│   └── rag_retriever.py       # RAG检索器
├── scripts/                    # 脚本
│   ├── train.py               # 训练脚本
│   ├── enhance_images.py      # 图像增强
│   └── preprocess_video.py    # 视频预处理
├── utils/                      # 工具函数
│   ├── data_utils.py          # 数据处理
│   └── metrics.py             # 评估指标
├── data/                       # 数据目录（需创建）
│   ├── sample/                # 示例数据
│   │   ├── images/            # 图像文件
│   │   └── annotations/       # 标注文件
│   └── knowledge_base/        # 知识库
├── results/                    # 训练结果
├── main.py                     # 主入口
├── sanity_check.py            # 系统检查
├── requirements.txt           # 依赖列表
└── README.md                  # 说明文档
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 系统检查

```bash
# 完整检查
python main.py check --create_sample

# 快速检查
python main.py check --quick
```

### 3. 创建示例数据

```bash
python -c "from utils.data_utils import create_sample_data; create_sample_data('data/sample', 10)"
```

### 4. 训练模型

```bash
# 调试模式（快速验证）
python main.py train --config configs/debug.yaml

# 方案B第一阶段：检测头预训练
python main.py train --config configs/plan_B_stage1.yaml

# 方案B第二阶段：联合微调
python main.py train --config configs/plan_B_stage2.yaml
```

### 5. 模型推理

```bash
# 单图像推理
python main.py inference --image data/sample/images/sample_0001.jpg

# 批量推理
python main.py inference --input_dir data/sample/images/ --output results/inference/
```

### 6. 模型评估

```bash
python main.py evaluate --data_dir data/sample/ --model results/best_model.pt --output results/eval/
```

## 📋 数据格式

### 图像格式
- 支持格式：JPG, PNG, BMP
- 推荐分辨率：512×512
- 输入：超声图像（自动增强处理）

### 标注格式（JSON）

```json
{
  "image_id": 1,
  "file_name": "sample_0001.jpg",
  "width": 512,
  "height": 512,
  "annotations": {
    "fracture": {
      "has_annotation": true,
      "bbox": [245, 150, 255, 250],
      "confidence": 1.0
    },
    "hemorrhage": {
      "has_annotation": false,
      "bbox": null,
      "confidence": 0.0
    }
  },
  "report": "超声检查显示骨皮质连续性中断...",
  "metadata": {
    "patient_id": "P0001",
    "study_date": "2026-03-08",
    "modality": "ultrasound",
    "body_part": "extremity"
  }
}
```

## ⚙️ 配置说明

### 方案对比

| 方案 | 描述 | 适用场景 |
|------|------|----------|
| A | 仅LLM微调 | 报告生成优化 |
| B | 检测头预训练 + 联合微调 | 推荐方案 |
| C | RAG检索增强 | 不确定性表达 |

### 消融实验

- `ablation_baseline.yaml` - 基线（MLP头）
- `ablation_fpn.yaml` - +FPN多尺度
- `ablation_focal.yaml` - +Focal Loss
- `ablation_enhance.yaml` - +影像增强
- `ablation_temporal.yaml` - +时序聚合

## 🔧 数据预处理

### 图像增强

```bash
python main.py preprocess --mode enhance --input data/raw/ --output data/enhanced/
```

增强流水线：
1. 分辨率归一化（512×512）
2. CLAHE对比度增强
3. NLM散斑噪声抑制
4. Unsharp Masking边缘锐化

### 视频抽帧

```bash
python main.py preprocess --mode extract --input data/videos/ --output data/frames/
```

参数：
- `--fps 5`：目标帧率
- `--blur_threshold 100`：模糊阈值
- `--no_optical_flow`：禁用光流对齐

## 📊 评估指标

- **骨折检测**：Precision, Recall, F1, AP
- **出血检测**：Precision, Recall, F1, AP
- **整体**：mAP, Accuracy

## 🏗️ 模型架构

```
输入图像 (512×512)
    ↓
InternViT-300M 视觉编码器
    ↓
┌───────────────────────────────┐
│       FPN 特征金字塔          │
│  ┌─────────┬─────────┬───────┐│
│  │ Layer3  │ Layer4  │Layer5 ││
│  │ (浅层)  │ (中层)  │(深层) ││
│  └────┬────┴────┬────┴───┬───┘│
│       ↓         ↓        ↓     │
│   骨折检测头           出血检测头│
└───────────────────────────────┘
    ↓                    ↓
  骨折定位            出血定位
```

## 📝 引用

如果这个项目对您有帮助，请引用：

```bibtex
@software{sonodetect2026,
  title = {SonoDetect: Ultrasound Fracture and Hemorrhage Detection System},
  year = {2026},
  description = {Medical MLLM-based ultrasound video analysis system}
}
```

## 📄 许可证

MIT License

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

---

**注意**：本系统仅供研究和辅助诊断参考，不能替代专业医生的诊断。临床使用时请务必结合患者实际情况和其他检查结果。