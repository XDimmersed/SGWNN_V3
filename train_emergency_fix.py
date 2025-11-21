#!/usr/bin/env python3
"""
使用紧急修复配置训练SGWCN模型
解决模型总是预测同一类别的问题
"""

import os
import sys
import argparse
import torch
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def check_dependencies():
    """检查必要的依赖包"""
    missing_deps = []
    
    try:
        import h5py
    except ImportError:
        missing_deps.append('h5py')
    
    try:
        import matplotlib
    except ImportError:
        missing_deps.append('matplotlib')
    
    try:
        from sklearn import metrics
    except ImportError:
        missing_deps.append('scikit-learn')
    
    if missing_deps:
        print("❌ 缺少必要的依赖包:")
        for dep in missing_deps:
            print(f"   - {dep}")
        print("\n💡 请运行以下命令安装依赖:")
        print("   pip install h5py matplotlib scikit-learn")
        return False
    
    return True

def main():
    """Main entry point"""
    print("🔍 检查依赖包...")
    
    if not check_dependencies():
        print("\n❌ 依赖检查失败，请先安装必要的包")
        return
    
    print("✅ 依赖检查通过")
    
    # 现在导入其他模块
    try:
        from src.models import SGWCNClassifier
        from src.data.dataset import create_dataloaders
        from src.train.trainer import SGWCNTrainer
        from configs.sgwcn_config import SGWCNConfig
        from emergency_fix_config import get_emergency_fix_config, get_minimal_working_config, get_memory_optimized_config, get_ultra_memory_save_config
    except ImportError as e:
        print(f"❌ 导入模块失败: {e}")
        print("请确保所有源文件都在正确的位置")
        return
    
    parser = argparse.ArgumentParser(description="Train SGWCN model with emergency fix config")
    parser.add_argument('--config', type=str, default='memory', choices=['emergency', 'minimal', 'memory', 'ultra_memory'], 
                       help='Configuration type')
    parser.add_argument('--batch_size', type=int, help='Override batch size')
    parser.add_argument('--learning_rate', type=float, help='Override learning rate')
    parser.add_argument('--num_epochs', type=int, help='Override number of epochs')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--resume', type=str, help='Path to checkpoint to resume from')
    parser.add_argument('--test_model', action='store_true', help='Test model before training')
    
    args = parser.parse_args()
    
    # 选择配置
    if args.config == 'emergency':
        config = get_emergency_fix_config()
        config_name = "紧急修复配置"
    elif args.config == 'minimal':
        config = get_minimal_working_config()
        config_name = "最小可工作配置"
    elif args.config == 'memory':
        config = get_memory_optimized_config()
        config_name = "内存优化配置"
    else:  # ultra_memory
        config = get_ultra_memory_save_config()
        config_name = "超内存节省配置"
    
    # Override with command line arguments
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.learning_rate:
        config.learning_rate = args.learning_rate
    if args.num_epochs:
        config.num_epochs = args.num_epochs
    if args.device:
        config.device = args.device
    
    print("=" * 60)
    print(f"🚨 {config_name}")
    print("=" * 60)
    print(f"📊 配置详情:")
    print(f"   - 隐藏层维度: {config.hidden_dims}")
    print(f"   - 时间步数: {config.num_time_steps}")
    print(f"   - 邻居数: {config.k_neighbors}")
    print(f"   - 批次大小: {config.batch_size}")
    print(f"   - 学习率: {config.learning_rate}")
    print(f"   - 权重衰减: {config.weight_decay}")
    print(f"   - Dropout: {config.dropout}")
    print(f"   - 标签平滑: {config.label_smoothing}")
    print(f"   - 阈值: ±{config.theta_pos}")
    print(f"   - 早停: {'关闭' if not config.early_stopping else '开启'}")
    print(f"   - 训练轮数: {config.num_epochs}")
    print(f"   - 梯度裁剪: {config.gradient_clip}")
    print(f"   - 设备: {config.device}")
    print("=" * 60)
    
    # 检查数据目录
    if not os.path.exists(config.data_root):
        print(f"❌ 数据目录不存在: {config.data_root}")
        print("请确保ModelNet40数据在正确的位置")
        return
    
    print("✅ 数据目录检查通过")
    
    # 测试模型（如果请求）
    if args.test_model:
        print("🧪 测试模型...")
        try:
            from debug_validation import debug_model_outputs
            debug_model_outputs()
        except Exception as e:
            print(f"模型测试失败: {e}")
    
    # 开始训练
    try:
        from train_anti_overfitting import train_sgwcn
        train_sgwcn(config, resume_path=args.resume)
    except Exception as e:
        print(f"❌ 训练过程中出现错误: {e}")
        print("请检查错误信息并重试")

if __name__ == "__main__":
    main()
