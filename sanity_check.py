"""
数据完整性检查脚本
验证数据集格式和模型代码可运行性

用法：
    python sanity_check.py --data_dir data/sample --skip_model
    python sanity_check.py --quick  # 快速检查，不创建数据
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional
import traceback

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))


def check_python_version() -> bool:
    """检查Python版本"""
    import sys
    version = sys.version_info
    
    print(f"✓ Python版本: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("✗ Python版本过低，需要 >= 3.8")
        return False
    
    return True


def check_dependencies() -> Dict[str, bool]:
    """检查依赖包"""
    dependencies = {
        'torch': 'PyTorch',
        'torchvision': 'TorchVision',
        'cv2': 'OpenCV',
        'numpy': 'NumPy',
        'yaml': 'PyYAML',
        'tqdm': 'TQDM',
        'tensorboard': 'TensorBoard'
    }
    
    optional_deps = {
        'transformers': 'Transformers',
        'sentence_transformers': 'Sentence-Transformers',
        'faiss': 'FAISS'
    }
    
    results = {}
    
    print("\n核心依赖检查:")
    for module, name in dependencies.items():
        try:
            __import__(module)
            print(f"  ✓ {name}")
            results[name] = True
        except ImportError:
            print(f"  ✗ {name} - 未安装")
            results[name] = False
    
    print("\n可选依赖检查:")
    for module, name in optional_deps.items():
        try:
            __import__(module)
            print(f"  ✓ {name}")
            results[name] = True
        except ImportError:
            print(f"  ○ {name} - 未安装（可选）")
            results[name] = False
    
    return results


def check_directory_structure() -> bool:
    """检查目录结构"""
    required_dirs = [
        'configs',
        'models',
        'scripts',
        'utils'
    ]
    
    print("\n目录结构检查:")
    all_exist = True
    
    for dir_name in required_dirs:
        path = Path(dir_name)
        if path.exists():
            files = list(path.glob("*.py")) + list(path.glob("*.yaml"))
            print(f"  ✓ {dir_name}/ ({len(files)} 文件)")
        else:
            print(f"  ✗ {dir_name}/ - 不存在")
            all_exist = False
    
    return all_exist


def check_config_files() -> bool:
    """检查配置文件"""
    config_dir = Path("configs")
    
    print("\n配置文件检查:")
    
    if not config_dir.exists():
        print("  ✗ configs/ 目录不存在")
        return False
    
    yaml_files = list(config_dir.glob("*.yaml"))
    
    if not yaml_files:
        print("  ✗ 未找到配置文件")
        return False
    
    all_valid = True
    for yaml_file in yaml_files:
        try:
            import yaml
            with open(yaml_file, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            
            # 检查必要字段
            required_fields = ['model', 'training', 'data']
            missing = [f for f in required_fields if f not in config]
            
            if missing:
                print(f"  ○ {yaml_file.name} - 缺少字段: {missing}")
            else:
                print(f"  ✓ {yaml_file.name}")
        except Exception as e:
            print(f"  ✗ {yaml_file.name} - 解析错误: {e}")
            all_valid = False
    
    return all_valid


def check_model_imports() -> bool:
    """检查模型模块导入"""
    print("\n模型模块检查:")
    
    modules = [
        ('models.detection_head', 'DualTaskFPNHead'),
        ('models.temporal_aggregation', 'TemporalFrameAggregator'),
        ('models.internvl_wrapper', 'InternVLWithDetection'),
        ('models.rag_retriever', 'RAGRetriever'),
    ]
    
    all_success = True
    for module_name, class_name in modules:
        try:
            module = __import__(module_name, fromlist=[class_name])
            cls = getattr(module, class_name)
            print(f"  ✓ {module_name}.{class_name}")
        except Exception as e:
            print(f"  ✗ {module_name}.{class_name} - {e}")
            all_success = False
    
    return all_success


def check_model_forward() -> bool:
    """检查模型前向传播"""
    print("\n模型前向传播检查:")
    
    try:
        import torch
        from models.internvl_wrapper import create_model, ModelConfig, InternVLWithDetection
        
        # 创建配置
        config = ModelConfig(
            mode='detection',
            detection_head='mlp',  # 使用简单MLP头测试
            num_frames=1
        )
        
        # 创建模型
        model = InternVLWithDetection(config)
        model.eval()
        print("  ✓ 模型创建成功")
        
        # 测试前向传播
        batch_size = 2
        image = torch.randn(batch_size, 3, 512, 512)
        input_ids = torch.randint(0, 32000, (batch_size, 128))
        attention_mask = torch.ones(batch_size, 128)
        
        with torch.no_grad():
            outputs = model(
                images=image,
                input_ids=input_ids,
                attention_mask=attention_mask
            )
        
        print(f"  ✓ 前向传播成功")
        print(f"    - logits shape: {outputs['logits'].shape}")
        if 'detection' in outputs:
            print(f"    - detection keys: {list(outputs['detection'].keys())}")
        
        return True
        
    except Exception as e:
        print(f"  ✗ 模型测试失败: {e}")
        traceback.print_exc()
        return False


def check_data_format(data_dir: str) -> bool:
    """检查数据格式"""
    print(f"\n数据格式检查: {data_dir}")
    
    data_path = Path(data_dir)
    
    if not data_path.exists():
        print(f"  ✗ 数据目录不存在: {data_dir}")
        return False
    
    # 检查必要目录
    images_dir = data_path / "images"
    annotations_dir = data_path / "annotations"
    
    if not images_dir.exists():
        print(f"  ✗ 图像目录不存在: images/")
        return False
    
    if not annotations_dir.exists():
        print(f"  ✗ 标注目录不存在: annotations/")
        return False
    
    # 统计文件
    image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
    annotation_files = list(annotations_dir.glob("*.json"))
    
    print(f"  ✓ 图像数量: {len(image_files)}")
    print(f"  ✓ 标注数量: {len(annotation_files)}")
    
    if len(image_files) != len(annotation_files):
        print(f"  ○ 图像与标注数量不匹配")
    
    # 抽查标注格式
    if annotation_files:
        try:
            with open(annotation_files[0], 'r', encoding='utf-8') as f:
                ann = json.load(f)
            
            required_fields = ['image_id', 'annotations']
            missing = [f for f in required_fields if f not in ann]
            
            if missing:
                print(f"  ○ 标注缺少字段: {missing}")
            else:
                print(f"  ✓ 标注格式正确")
                
                # 检查病灶类型
                if 'annotations' in ann:
                    lesion_types = list(ann['annotations'].keys())
                    print(f"  ✓ 病灶类型: {lesion_types}")
        
        except Exception as e:
            print(f"  ✗ 标注读取失败: {e}")
            return False
    
    return True


def create_test_data(output_dir: str, num_samples: int = 5) -> bool:
    """创建测试数据"""
    print(f"\n创建测试数据: {output_dir}")
    
    try:
        from utils.data_utils import create_sample_data
        create_sample_data(output_dir, num_samples)
        return True
    except Exception as e:
        print(f"  ✗ 创建失败: {e}")
        traceback.print_exc()
        return False


def run_quick_training_test() -> bool:
    """运行快速训练测试"""
    print("\n快速训练测试:")
    
    try:
        import torch
        from scripts.train import load_config, create_dataloaders, Trainer
        from models.internvl_wrapper import create_model, setup_training_stage
        
        # 加载debug配置
        config_path = Path("configs/debug.yaml")
        if not config_path.exists():
            print("  ○ 跳过（缺少debug.yaml）")
            return True
        
        config = load_config(str(config_path))
        
        # 创建模型
        model = create_model(config)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        
        # 创建数据加载器
        train_loader, eval_loader = create_dataloaders(config)
        
        # 只运行一步
        model.train()
        batch = next(iter(train_loader))
        
        images = batch['image'].to(device)
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        outputs = model(images=images, input_ids=input_ids, attention_mask=attention_mask)
        
        print(f"  ✓ 单步前向传播成功")
        print(f"    - 输入形状: {images.shape}")
        print(f"    - 输出形状: {outputs['logits'].shape}")
        
        return True
        
    except Exception as e:
        print(f"  ✗ 训练测试失败: {e}")
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(description='SonoDetect 数据和代码完整性检查')
    parser.add_argument('--data_dir', type=str, default='data/sample', help='数据目录')
    parser.add_argument('--create_sample', action='store_true', help='创建示例数据')
    parser.add_argument('--skip_model', action='store_true', help='跳过模型测试')
    parser.add_argument('--quick', action='store_true', help='快速检查')
    parser.add_argument('--num_samples', type=int, default=5, help='示例数据数量')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("SonoDetect 系统检查")
    print("=" * 60)
    
    results = {}
    
    # 1. Python版本检查
    results['python_version'] = check_python_version()
    
    # 2. 依赖检查
    dep_results = check_dependencies()
    results['dependencies'] = all(dep_results.get(name, False) for name in ['PyTorch', 'OpenCV', 'NumPy', 'PyYAML'])
    
    # 3. 目录结构检查
    results['directory_structure'] = check_directory_structure()
    
    # 4. 配置文件检查
    results['config_files'] = check_config_files()
    
    # 5. 模型导入检查
    if not args.skip_model:
        results['model_imports'] = check_model_imports()
        results['model_forward'] = check_model_forward()
    
    # 6. 数据检查
    data_path = Path(args.data_dir)
    if args.create_sample or not data_path.exists():
        results['create_data'] = create_test_data(args.data_dir, args.num_samples)
    
    if data_path.exists():
        results['data_format'] = check_data_format(args.data_dir)
    
    # 7. 快速训练测试
    if not args.skip_model and not args.quick:
        results['training_test'] = run_quick_training_test()
    
    # 汇总结果
    print("\n" + "=" * 60)
    print("检查结果汇总")
    print("=" * 60)
    
    passed = 0
    failed = 0
    for check_name, result in results.items():
        status = "✓ 通过" if result else "✗ 失败"
        print(f"  {check_name}: {status}")
        if result:
            passed += 1
        else:
            failed += 1
    
    print(f"\n总计: {passed} 通过, {failed} 失败")
    
    if failed == 0:
        print("\n🎉 所有检查通过！系统准备就绪。")
        return 0
    else:
        print("\n⚠️ 部分检查失败，请查看上述详细信息。")
        return 1


if __name__ == '__main__':
    exit(main())