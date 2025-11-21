#!/usr/bin/env python3
"""
多GPU训练脚本 - 支持DataParallel和DistributedDataParallel
解决显存不足问题，充分利用双RTX 4090
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DataParallel, DistributedDataParallel
import numpy as np
import signal
import atexit
import gc
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.models import SGWCNClassifier
from src.data.dataset import create_dataloaders
from src.train.trainer import SGWCNTrainer
from configs.sgwcn_config import SGWCNConfig
from improved_config import (
    get_improved_config, get_high_accuracy_config, get_balanced_config, get_memory_safe_config, 
    get_multi_gpu_config, get_multi_gpu_safe_config, get_nan_fixed_multi_gpu_config,
    get_anti_overfitting_config, get_strong_regularization_config,
    get_high_accuracy_65_based_config, get_ultra_high_accuracy_config, get_multi_gpu_high_accuracy_config,
    get_memory_optimized_65_based_config, get_ultra_memory_safe_65_based_config,
    get_nan_fixed_70_based_config, get_ultra_stable_70_based_config,
    get_dual_4090_optimized_config, get_dual_4090_high_accuracy_config,
    get_dual_4090_optimized_dynamic_lr_config, get_dual_4090_high_accuracy_dynamic_lr_config,
    get_dual_4090_memory_safe_dynamic_lr_config, get_dual_4090_1024_points_dynamic_lr_config
)


# Global variables for cleanup
trainer_instance = None
model_instance = None


def cleanup_resources():
    """全局资源清理函数"""
    global trainer_instance, model_instance
    
    print("\n🧹 执行全局资源清理...")
    
    # 清理trainer
    if trainer_instance is not None:
        try:
            trainer_instance.cleanup()
            print("✅ Trainer资源已清理")
        except Exception as e:
            print(f"⚠️ Trainer清理时出错: {e}")
    
    # 清理模型
    if model_instance is not None:
        try:
            del model_instance
            model_instance = None
            print("✅ 模型资源已清理")
        except Exception as e:
            print(f"⚠️ 模型清理时出错: {e}")
    
    # 清理所有GPU缓存
    if torch.cuda.is_available():
        try:
            for i in range(torch.cuda.device_count()):
                torch.cuda.set_device(i)
                torch.cuda.empty_cache()
                # 强制重置CUDA上下文
                torch.cuda.reset_peak_memory_stats(i)
            torch.cuda.synchronize()
            print(f"✅ 所有{torch.cuda.device_count()}个GPU缓存已清理")
        except Exception as e:
            print(f"⚠️ GPU缓存清理时出错: {e}")
    
    # 强制垃圾回收
    try:
        gc.collect()
        print("✅ 内存垃圾回收完成")
    except Exception as e:
        print(f"⚠️ 垃圾回收时出错: {e}")
    
    print("🎉 资源清理完成")


def signal_handler(signum, frame):
    """信号处理器"""
    print(f"\n🛑 收到信号 {signum}，开始优雅退出...")
    cleanup_resources()
    print("👋 程序已安全退出")
    sys.exit(0)


def monitor_gpu_memory():
    """监控GPU显存使用情况"""
    if not torch.cuda.is_available():
        return
    
    print("\n📊 GPU显存使用情况:")
    for i in range(torch.cuda.device_count()):
        allocated = torch.cuda.memory_allocated(i) / 1024**3
        reserved = torch.cuda.memory_reserved(i) / 1024**3
        total = torch.cuda.get_device_properties(i).total_memory / 1024**3
        print(f"   GPU {i}: {allocated:.2f}GB / {reserved:.2f}GB / {total:.2f}GB (已用/保留/总计)")


def clear_gpu_memory():
    """清理GPU显存"""
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.set_device(i)
            torch.cuda.empty_cache()
        torch.cuda.synchronize()
        print("🧹 GPU显存已清理")


def setup_logging(config, rank=0):
    """Setup logging"""
    import logging
    from datetime import datetime
    
    # Create logs directory
    os.makedirs(config.log_dir, exist_ok=True)
    
    # Setup logger
    logger_name = f'SGWCN_MultiGPU_{rank}' if rank > 0 else 'SGWCN_MultiGPU'
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    
    # Clear existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Create file handler
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(config.log_dir, f'multi_gpu_training_{timestamp}.log')
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    
    # Create console handler (only for rank 0)
    if rank == 0:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
    
    # Create formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    if rank == 0:
        console_handler.setFormatter(formatter)
    
    # Add handlers to logger
    logger.addHandler(file_handler)
    if rank == 0:
        logger.addHandler(console_handler)
    
    return logger


def create_model(config, device_ids=None):
    """Create SGWCN model with multi-GPU support"""
    global model_instance
    
    if device_ids is None:
        device_ids = list(range(torch.cuda.device_count()))
    
    print(f"🚀 Creating multi-GPU SGWCN model:")
    print(f"   - Hidden dims: {config.hidden_dims}")
    print(f"   - Time steps: {config.num_time_steps}")
    print(f"   - K neighbors: {config.k_neighbors}")
    print(f"   - Chebyshev order: {config.chebyshev_order}")
    print(f"   - Thresholds: ±{config.theta_pos}")
    print(f"   - Dropout: {config.dropout}")
    print(f"   - GPU devices: {device_ids}")
    
    model = SGWCNClassifier(
        num_classes=config.num_classes,
        num_points=config.num_points,
        hidden_dims=config.hidden_dims,
        num_time_steps=config.num_time_steps,
        k_neighbors=config.k_neighbors,
        chebyshev_order=config.chebyshev_order,
        beta=config.beta,
        lambda_param=config.lambda_param,
        epsilon=config.epsilon,
        tau_mem=config.tau_mem,
        theta_pos=config.theta_pos,
        theta_neg=config.theta_neg,
        dropout=config.dropout,
        use_faiss=config.use_faiss,
        readout_mode=config.readout_mode
    )
    
    # 保存全局引用用于清理
    model_instance = model
    
    # Print model statistics
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"✅ Model created successfully:")
    print(f"   - Total parameters: {total_params:,}")
    print(f"   - Trainable parameters: {trainable_params:,}")
    print(f"   - Model size: {total_params * 4 / 1024 / 1024:.2f} MB")
    
    return model


def train_with_dataparallel(config, resume_path=None):
    """使用DataParallel进行多GPU训练"""
    global trainer_instance
    
    print("🔥 使用DataParallel进行多GPU训练")
    
    # 检查可用GPU
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA不可用")
    
    device_count = torch.cuda.device_count()
    if device_count < 2:
        print(f"⚠️ 只有{device_count}个GPU，建议使用单GPU训练")
    
    print(f"🎯 使用{device_count}个GPU: {list(range(device_count))}")
    
    # 监控初始显存状态
    monitor_gpu_memory()
    
    # Setup logging
    logger = setup_logging(config)
    logger.info(f"Starting multi-GPU training with DataParallel")
    logger.info(f"Config: {config}")
    
    # Set random seeds
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    torch.cuda.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    
    try:
        # Create data loaders
        print("📊 Creating data loaders...")
        train_loader, test_loader = create_dataloaders(
            data_root=config.data_root,
            batch_size=config.batch_size,
            num_points=config.num_points,
            num_workers=config.num_workers,
            normalize=config.normalize,
            augmentation=config.augmentation,
            cache_data=config.cache_data
        )
        
        print(f"✅ Data loaders created:")
        print(f"   - Train batches: {len(train_loader)}")
        print(f"   - Test batches: {len(test_loader)}")
        
        # Create model
        model = create_model(config)
        
        # 使用DataParallel包装模型
        if device_count > 1:
            model = DataParallel(model, device_ids=list(range(device_count)))
            print(f"✅ 模型已包装为DataParallel，使用{device_count}个GPU")
        
        # 移动到主GPU
        model = model.to('cuda:0')
        
        # Create trainer
        trainer = SGWCNTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=test_loader,
            config=config.to_dict(),
            device='cuda:0'
        )
        
        # 保存全局引用用于清理
        trainer_instance = trainer
        
        # Resume from checkpoint if specified
        if resume_path and os.path.exists(resume_path):
            print(f"🔄 Resuming from checkpoint: {resume_path}")
            trainer.load_checkpoint(resume_path)
        
        # Start training
        print("🎯 Starting multi-GPU training...")
        print("💡 按 Ctrl+C 可以优雅退出并保存检查点")
        trainer.train()
        
        print("🎉 Multi-GPU training completed!")
        
        # Print final statistics
        print(f"📈 Final Results:")
        print(f"   - Best validation accuracy: {trainer.best_val_acc:.2f}%")
        print(f"   - Final training accuracy: {trainer.train_accs[-1]:.2f}%")
        print(f"   - Final validation accuracy: {trainer.val_accs[-1]:.2f}%")
        
    except KeyboardInterrupt:
        print("\n🛑 收到键盘中断信号，开始优雅退出...")
        if trainer_instance is not None:
            print("💾 保存检查点...")
            try:
                trainer_instance.save_checkpoint()
                print("✅ 检查点已保存")
            except Exception as e:
                print(f"⚠️ 保存检查点时出错: {e}")
        raise
    
    except Exception as e:
        print(f"\n❌ 训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        raise
    
    finally:
        # 清理资源
        cleanup_resources()


def train_with_distributed(rank, world_size, config, resume_path=None):
    """使用DistributedDataParallel进行多GPU训练"""
    global trainer_instance
    
    # 初始化分布式环境
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    
    print(f"🔥 使用DistributedDataParallel进行多GPU训练 (Rank {rank}/{world_size})")
    
    # Setup logging
    logger = setup_logging(config, rank)
    if rank == 0:
        logger.info(f"Starting distributed training with {world_size} GPUs")
        logger.info(f"Config: {config}")
    
    # Set random seeds
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    torch.cuda.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    
    try:
        # Create data loaders with distributed sampler
        if rank == 0:
            print("📊 Creating distributed data loaders...")
        
        train_loader, test_loader = create_dataloaders(
            data_root=config.data_root,
            batch_size=config.batch_size,
            num_points=config.num_points,
            num_workers=config.num_workers,
            normalize=config.normalize,
            augmentation=config.augmentation,
            cache_data=config.cache_data
        )
        
        if rank == 0:
            print(f"✅ Data loaders created:")
            print(f"   - Train batches: {len(train_loader)}")
            print(f"   - Test batches: {len(test_loader)}")
        
        # Create model
        model = create_model(config)
        model = model.to(f'cuda:{rank}')
        
        # 使用DistributedDataParallel包装模型
        model = DistributedDataParallel(model, device_ids=[rank])
        
        if rank == 0:
            print(f"✅ 模型已包装为DistributedDataParallel，使用{world_size}个GPU")
        
        # Create trainer
        trainer = SGWCNTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=test_loader,
            config=config.to_dict(),
            device=f'cuda:{rank}'
        )
        
        # 保存全局引用用于清理
        trainer_instance = trainer
        
        # Resume from checkpoint if specified
        if resume_path and os.path.exists(resume_path):
            if rank == 0:
                print(f"🔄 Resuming from checkpoint: {resume_path}")
            trainer.load_checkpoint(resume_path)
        
        # Start training
        if rank == 0:
            print("🎯 Starting distributed training...")
            print("💡 按 Ctrl+C 可以优雅退出并保存检查点")
        
        trainer.train()
        
        if rank == 0:
            print("🎉 Distributed training completed!")
            print(f"📈 Final Results:")
            print(f"   - Best validation accuracy: {trainer.best_val_acc:.2f}%")
            print(f"   - Final training accuracy: {trainer.train_accs[-1]:.2f}%")
            print(f"   - Final validation accuracy: {trainer.val_accs[-1]:.2f}%")
        
    except KeyboardInterrupt:
        if rank == 0:
            print("\n🛑 收到键盘中断信号，开始优雅退出...")
        if trainer_instance is not None:
            if rank == 0:
                print("💾 保存检查点...")
            try:
                trainer_instance.save_checkpoint()
                if rank == 0:
                    print("✅ 检查点已保存")
            except Exception as e:
                if rank == 0:
                    print(f"⚠️ 保存检查点时出错: {e}")
        raise
    
    except Exception as e:
        if rank == 0:
            print(f"\n❌ 训练过程中出现错误: {e}")
            import traceback
            traceback.print_exc()
        raise
    
    finally:
        # 清理资源
        cleanup_resources()
        dist.destroy_process_group()


def main():
    """Main entry point"""
    # 注册信号处理器和退出清理函数
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    atexit.register(cleanup_resources)
    
    parser = argparse.ArgumentParser(description="Train SGWCN model with multi-GPU support")
    parser.add_argument('--config', type=str, default='nan_fixed_multi_gpu', 
                       choices=['improved', 'high_accuracy', 'balanced', 'memory_safe', 'multi_gpu', 'multi_gpu_safe', 'nan_fixed_multi_gpu', 'anti_overfitting', 'strong_regularization',
                               'high_accuracy_65_based', 'ultra_high_accuracy', 'multi_gpu_high_accuracy',
                               'memory_optimized_65_based', 'ultra_memory_safe_65_based',
                               'nan_fixed_70_based', 'ultra_stable_70_based',
                               'dual_4090_optimized', 'dual_4090_high_accuracy',
                               'dual_4090_optimized_dynamic_lr', 'dual_4090_high_accuracy_dynamic_lr',
                               'dual_4090_memory_safe_dynamic_lr', 'dual_4090_1024_points_dynamic_lr'],
                       help='Configuration type')
    parser.add_argument('--batch_size', type=int, help='Override batch size')
    parser.add_argument('--learning_rate', type=float, help='Override learning rate')
    parser.add_argument('--num_epochs', type=int, help='Override number of epochs')
    parser.add_argument('--resume', type=str, help='Path to checkpoint to resume from')
    parser.add_argument('--multi_gpu_mode', type=str, default='dataparallel',
                       choices=['dataparallel', 'distributed'],
                       help='Multi-GPU training mode')
    parser.add_argument('--scheduler', type=str, default=None,
                       choices=['cosine', 'step', 'exponential', 'plateau', 'none'],
                       help='Override learning rate scheduler')
    parser.add_argument('--step_size', type=int, default=None,
                       help='Step size for step scheduler')
    parser.add_argument('--gamma', type=float, default=None,
                       help='Gamma for step/exponential scheduler')
    parser.add_argument('--test_model', action='store_true', help='Test model before training')
    
    args = parser.parse_args()
    
    # Select configuration
    if args.config == 'improved':
        config = get_improved_config()
        config_name = "改进配置"
    elif args.config == 'high_accuracy':
        config = get_high_accuracy_config()
        config_name = "高精度配置"
    elif args.config == 'balanced':
        config = get_balanced_config()
        config_name = "平衡配置"
    elif args.config == 'memory_safe':
        config = get_memory_safe_config()
        config_name = "内存安全配置"
    elif args.config == 'multi_gpu':
        config = get_multi_gpu_config()
        config_name = "多GPU配置"
    elif args.config == 'multi_gpu_safe':
        config = get_multi_gpu_safe_config()
        config_name = "多GPU安全配置"
    elif args.config == 'nan_fixed_multi_gpu':
        config = get_nan_fixed_multi_gpu_config()
        config_name = "NaN修复多GPU配置"
    elif args.config == 'anti_overfitting':
        config = get_anti_overfitting_config()
        config_name = "抗过拟合配置"
    elif args.config == 'strong_regularization':
        config = get_strong_regularization_config()
        config_name = "强正则化配置"
    elif args.config == 'high_accuracy_65_based':
        config = get_high_accuracy_65_based_config()
        config_name = "基于65%高精度配置"
    elif args.config == 'ultra_high_accuracy':
        config = get_ultra_high_accuracy_config()
        config_name = "超高精度配置"
    elif args.config == 'multi_gpu_high_accuracy':
        config = get_multi_gpu_high_accuracy_config()
        config_name = "多GPU高精度配置"
    elif args.config == 'memory_optimized_65_based':
        config = get_memory_optimized_65_based_config()
        config_name = "内存优化65%配置"
    elif args.config == 'ultra_memory_safe_65_based':
        config = get_ultra_memory_safe_65_based_config()
        config_name = "超内存安全65%配置"
    elif args.config == 'nan_fixed_70_based':
        config = get_nan_fixed_70_based_config()
        config_name = "NaN修复70%配置"
    elif args.config == 'ultra_stable_70_based':
        config = get_ultra_stable_70_based_config()
        config_name = "超稳定70%配置"
    elif args.config == 'dual_4090_optimized':
        config = get_dual_4090_optimized_config()
        config_name = "双RTX4090优化配置"
    elif args.config == 'dual_4090_high_accuracy':
        config = get_dual_4090_high_accuracy_config()
        config_name = "双RTX4090高精度配置"
    elif args.config == 'dual_4090_optimized_dynamic_lr':
        config = get_dual_4090_optimized_dynamic_lr_config()
        config_name = "双RTX4090优化配置+动态学习率"
    elif args.config == 'dual_4090_high_accuracy_dynamic_lr':
        config = get_dual_4090_high_accuracy_dynamic_lr_config()
        config_name = "双RTX4090高精度配置+动态学习率"
    elif args.config == 'dual_4090_memory_safe_dynamic_lr':
        config = get_dual_4090_memory_safe_dynamic_lr_config()
        config_name = "双RTX4090内存安全配置+动态学习率"
    elif args.config == 'dual_4090_1024_points_dynamic_lr':
        config = get_dual_4090_1024_points_dynamic_lr_config()
        config_name = "双RTX4090配置+1024点+动态学习率"
    else:
        print(f"❌ 未知配置: {args.config}")
        print("可用配置: improved, high_accuracy, balanced, memory_safe, multi_gpu, multi_gpu_safe, nan_fixed_multi_gpu, anti_overfitting, strong_regularization, high_accuracy_65_based, ultra_high_accuracy, multi_gpu_high_accuracy, memory_optimized_65_based, ultra_memory_safe_65_based, nan_fixed_70_based, ultra_stable_70_based, dual_4090_optimized, dual_4090_high_accuracy, dual_4090_optimized_dynamic_lr, dual_4090_high_accuracy_dynamic_lr, dual_4090_memory_safe_dynamic_lr, dual_4090_1024_points_dynamic_lr")
        return
    
    # Override with command line arguments
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.learning_rate:
        config.learning_rate = args.learning_rate
    if args.num_epochs:
        config.num_epochs = args.num_epochs
    if args.scheduler:
        config.scheduler = args.scheduler
    if args.step_size:
        config.step_size = args.step_size
    if args.gamma:
        config.gamma = args.gamma
    
    # 多GPU优化：增加批次大小
    if torch.cuda.device_count() > 1:
        original_batch_size = config.batch_size
        config.batch_size = config.batch_size * torch.cuda.device_count()
        print(f"🔄 多GPU优化: 批次大小从 {original_batch_size} 增加到 {config.batch_size}")
    
    print("=" * 70)
    print(f"🎯 {config_name} - 多GPU训练")
    print("=" * 70)
    print(f"📊 配置详情:")
    print(f"   - 隐藏层维度: {config.hidden_dims}")
    print(f"   - 时间步数: {config.num_time_steps}")
    print(f"   - 邻居数: {config.k_neighbors}")
    print(f"   - Chebyshev阶数: {config.chebyshev_order}")
    print(f"   - 批次大小: {config.batch_size}")
    print(f"   - 学习率: {config.learning_rate}")
    print(f"   - 权重衰减: {config.weight_decay}")
    print(f"   - Dropout: {config.dropout}")
    print(f"   - 标签平滑: {config.label_smoothing}")
    print(f"   - 阈值: ±{config.theta_pos}")
    print(f"   - 梯度裁剪: {config.gradient_clip}")
    print(f"   - 早停: {'开启' if config.early_stopping else '关闭'}")
    print(f"   - 训练轮数: {config.num_epochs}")
    print(f"   - 多GPU模式: {args.multi_gpu_mode}")
    print(f"   - GPU数量: {torch.cuda.device_count()}")
    print(f"   - 混合精度: {'开启' if config.use_amp else '关闭'}")
    print("=" * 70)
    
    # Check data directory
    if not os.path.exists(config.data_root):
        print(f"❌ 数据目录不存在: {config.data_root}")
        print("请确保ModelNet40数据在正确的位置")
        return
    
    print("✅ 数据目录检查通过")
    
    # Test model (if requested)
    if args.test_model:
        print("🧪 测试模型...")
        try:
            from quick_start import test_model_creation
            test_model_creation()
        except Exception as e:
            print(f"模型测试失败: {e}")
    
    # Start training
    try:
        if args.multi_gpu_mode == 'distributed' and torch.cuda.device_count() > 1:
            # 使用DistributedDataParallel
            world_size = torch.cuda.device_count()
            mp.spawn(train_with_distributed, 
                    args=(world_size, config, args.resume), 
                    nprocs=world_size, 
                    join=True)
        else:
            # 使用DataParallel
            train_with_dataparallel(config, resume_path=args.resume)
    except KeyboardInterrupt:
        print("\n🛑 训练被用户中断")
        print("✅ 资源已清理，程序安全退出")
    except Exception as e:
        print(f"❌ 训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        print("请检查错误信息并重试")
    finally:
        print("🎯 程序执行完毕")


if __name__ == "__main__":
    main()
