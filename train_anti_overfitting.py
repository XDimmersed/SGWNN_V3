#!/usr/bin/env python3
"""
使用反过拟合配置训练SGWCN模型
独立版本，不依赖configs/sgwcn_config.py中的anti_overfitting方法
"""

import os
import sys
import argparse
import torch
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.models import SGWCNClassifier
from src.data.dataset import create_dataloaders
from src.train.trainer import SGWCNTrainer
from configs.sgwcn_config import SGWCNConfig
from anti_overfitting_config import get_anti_overfitting_config


def setup_logging(config):
    """Setup logging"""
    import logging
    
    # Create logs directory
    os.makedirs(config.log_dir, exist_ok=True)
    
    # Setup logger
    logger = logging.getLogger('SGWCN')
    logger.setLevel(logging.INFO)
    
    # Create file handler
    log_file = os.path.join(config.log_dir, 'training.log')
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    
    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # Create formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # Add handlers to logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


def create_model(config):
    """Create SGWCN model"""
    print(f"Creating SGWCN model with config:")
    print(f"  Hidden dims: {config.hidden_dims}")
    print(f"  Time steps: {config.num_time_steps}")
    print(f"  K neighbors: {config.k_neighbors}")
    print(f"  Dropout: {config.dropout}")
    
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
    
    # Print model statistics
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Model created successfully:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Model size: {total_params * 4 / 1024 / 1024:.2f} MB")
    
    # Try to compile model if requested
    if config.compile_model and hasattr(torch, 'compile'):
        try:
            print("Compiling model...")
            model = torch.compile(model)
            print("Model compiled successfully")
        except Exception as e:
            print(f"Model compilation failed: {e}")
    
    return model


def train_sgwcn(config: SGWCNConfig, resume_path: str = None):
    """Main training function"""
    
    # Setup logging
    logger = setup_logging(config)
    logger.info(f"Starting SGWCN training with anti-overfitting config")
    
    # Set random seeds
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    
    # Create data loaders
    print("Creating data loaders...")
    train_loader, test_loader = create_dataloaders(
        data_root=config.data_root,
        batch_size=config.batch_size,
        num_points=config.num_points,
        num_workers=config.num_workers,
        normalize=config.normalize,
        augmentation=config.augmentation,
        cache_data=config.cache_data
    )
    
    print(f"Data loaders created:")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Test batches: {len(test_loader)}")
    
    # Create model
    model = create_model(config)
    
    # Create trainer
    trainer = SGWCNTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=test_loader,
        config=config.to_dict(),
        device=config.device
    )
    
    # Resume from checkpoint if specified
    if resume_path and os.path.exists(resume_path):
        print(f"Resuming from checkpoint: {resume_path}")
        trainer.load_checkpoint(resume_path)
    
    # Start training
    print("Starting training...")
    trainer.train()
    
    print("Training completed!")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Train SGWCN model with anti-overfitting config")
    parser.add_argument('--batch_size', type=int, help='Override batch size')
    parser.add_argument('--learning_rate', type=float, help='Override learning rate')
    parser.add_argument('--num_epochs', type=int, help='Override number of epochs')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--resume', type=str, help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    
    # Load anti-overfitting configuration
    config = get_anti_overfitting_config()
    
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
    print("🎯 反过拟合训练配置")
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
    print(f"   - 早停: {'关闭' if not config.early_stopping else '开启'}")
    print(f"   - 训练轮数: {config.num_epochs}")
    print(f"   - 梯度裁剪: {config.gradient_clip}")
    print(f"   - 设备: {config.device}")
    print("=" * 60)
    
    # Start training
    train_sgwcn(config, resume_path=args.resume)


if __name__ == "__main__":
    main()
