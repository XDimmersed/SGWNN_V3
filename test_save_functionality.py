#!/usr/bin/env python3
"""
测试train_improved.py的日志和检查点保存功能
"""

import os
import sys
import torch
import tempfile
import shutil
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from improved_config import get_improved_config
from train_improved import setup_logging, create_model
from src.data.dataset import create_dataloaders
from src.train.trainer import SGWCNTrainer


def test_logging_functionality():
    """测试日志保存功能"""
    print("🧪 测试日志保存功能...")
    
    # 创建临时配置
    config = get_improved_config()
    config.num_epochs = 1  # 只训练1轮用于测试
    config.batch_size = 2  # 小批次
    config.num_points = 256  # 少点数
    
    # 测试日志设置
    logger = setup_logging(config)
    
    # 检查日志文件是否创建
    log_files = list(Path(config.log_dir).glob("improved_training_*.log"))
    if log_files:
        latest_log = max(log_files, key=os.path.getctime)
        print(f"✅ 日志文件已创建: {latest_log}")
        
        # 测试日志写入
        logger.info("测试日志消息")
        logger.warning("测试警告消息")
        logger.error("测试错误消息")
        
        # 检查日志内容
        with open(latest_log, 'r') as f:
            content = f.read()
            if "测试日志消息" in content:
                print("✅ 日志写入功能正常")
            else:
                print("❌ 日志写入功能异常")
    else:
        print("❌ 日志文件未创建")


def test_checkpoint_functionality():
    """测试检查点保存功能"""
    print("\n🧪 测试检查点保存功能...")
    
    # 创建临时目录用于测试
    test_dir = "test_checkpoints"
    os.makedirs(test_dir, exist_ok=True)
    
    try:
        # 创建配置
        config = get_improved_config()
        config.save_dir = test_dir
        config.num_epochs = 1
        config.batch_size = 2
        config.num_points = 256
        
        # 检查数据目录
        if not os.path.exists(config.data_root):
            print("⚠️ 数据目录不存在，跳过检查点测试")
            return
        
        # 创建数据加载器
        train_loader, test_loader = create_dataloaders(
            data_root=config.data_root,
            batch_size=config.batch_size,
            num_points=config.num_points,
            num_workers=0,  # 避免多进程问题
            normalize=config.normalize,
            augmentation=False,  # 测试时禁用增强
            cache_data=False
        )
        
        # 创建模型
        model = create_model(config)
        model = model.to(config.device)
        
        # 创建训练器
        trainer = SGWCNTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=test_loader,
            config=config.to_dict(),
            device=config.device
        )
        
        # 测试检查点保存
        print("💾 测试检查点保存...")
        trainer.save_checkpoint()
        
        # 检查文件是否创建
        latest_path = os.path.join(test_dir, 'latest.pth')
        if os.path.exists(latest_path):
            print("✅ latest.pth 检查点已保存")
            
            # 检查检查点内容
            checkpoint = torch.load(latest_path, map_location='cpu')
            required_keys = ['epoch', 'model_state_dict', 'optimizer_state_dict', 'config']
            
            missing_keys = [key for key in required_keys if key not in checkpoint]
            if not missing_keys:
                print("✅ 检查点内容完整")
            else:
                print(f"❌ 检查点缺少键: {missing_keys}")
        else:
            print("❌ latest.pth 检查点未保存")
        
        # 测试最佳检查点保存
        print("💾 测试最佳检查点保存...")
        trainer.save_checkpoint(is_best=True)
        
        best_path = os.path.join(test_dir, 'best.pth')
        if os.path.exists(best_path):
            print("✅ best.pth 检查点已保存")
        else:
            print("❌ best.pth 检查点未保存")
        
        # 测试检查点加载
        print("🔄 测试检查点加载...")
        try:
            trainer.load_checkpoint(latest_path)
            print("✅ 检查点加载成功")
        except Exception as e:
            print(f"❌ 检查点加载失败: {e}")
        
    except Exception as e:
        print(f"❌ 检查点测试过程中出错: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # 清理测试目录
        if os.path.exists(test_dir):
            shutil.rmtree(test_dir)
            print("🧹 测试目录已清理")


def test_directory_creation():
    """测试目录创建功能"""
    print("\n🧪 测试目录创建功能...")
    
    # 测试配置目录创建
    config = get_improved_config()
    
    # 检查目录是否存在
    if os.path.exists(config.save_dir):
        print(f"✅ 检查点目录存在: {config.save_dir}")
    else:
        print(f"❌ 检查点目录不存在: {config.save_dir}")
    
    if os.path.exists(config.log_dir):
        print(f"✅ 日志目录存在: {config.log_dir}")
    else:
        print(f"❌ 日志目录不存在: {config.log_dir}")


def test_file_permissions():
    """测试文件权限"""
    print("\n🧪 测试文件权限...")
    
    config = get_improved_config()
    
    # 测试日志目录权限
    try:
        test_log_file = os.path.join(config.log_dir, "test_permissions.log")
        with open(test_log_file, 'w') as f:
            f.write("test")
        os.remove(test_log_file)
        print("✅ 日志目录写入权限正常")
    except Exception as e:
        print(f"❌ 日志目录写入权限异常: {e}")
    
    # 测试检查点目录权限
    try:
        test_checkpoint_file = os.path.join(config.save_dir, "test_permissions.pth")
        torch.save({"test": "data"}, test_checkpoint_file)
        os.remove(test_checkpoint_file)
        print("✅ 检查点目录写入权限正常")
    except Exception as e:
        print(f"❌ 检查点目录写入权限异常: {e}")


def main():
    """主测试函数"""
    print("🚀 开始测试train_improved.py的保存功能...")
    print("=" * 60)
    
    # 运行所有测试
    test_directory_creation()
    test_file_permissions()
    test_logging_functionality()
    test_checkpoint_functionality()
    
    print("\n" + "=" * 60)
    print("🎯 保存功能测试完成")
    
    # 显示当前文件状态
    print("\n📁 当前文件状态:")
    print("检查点文件:")
    for file in Path("checkpoints").glob("*.pth"):
        size = file.stat().st_size / 1024 / 1024  # MB
        print(f"  - {file.name}: {size:.2f} MB")
    
    print("日志文件:")
    for file in Path("logs").glob("*.log"):
        size = file.stat().st_size / 1024  # KB
        print(f"  - {file.name}: {size:.2f} KB")


if __name__ == "__main__":
    main()




















