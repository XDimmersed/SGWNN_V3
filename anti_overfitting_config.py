#!/usr/bin/env python3
"""
反过拟合配置 - 独立文件
如果服务器上的configs/sgwcn_config.py没有anti_overfitting方法，可以使用这个文件
"""

import sys
import os
from pathlib import Path

# 添加当前目录到路径
sys.path.append(str(Path(__file__).parent))

from configs.sgwcn_config import SGWCNConfig

def get_anti_overfitting_config():
    """获取反过拟合配置"""
    return SGWCNConfig(
        # Model architecture - 大幅减小模型复杂度
        hidden_dims=[12, 24, 48],   # 极小的隐藏层维度
        num_time_steps=3,           # 最少时间步数
        k_neighbors=6,              # 最少邻居数
        chebyshev_order=1,          # 最低Chebyshev阶数
        
        # Graph construction parameters - 极保守设置
        beta=0.05,                  # 极小的beta
        lambda_param=0.05,          # 极小的lambda
        epsilon=1e-2,               # 很大的epsilon
        use_faiss=False,            # 禁用FAISS
        
        # Spiking neuron parameters - 极稳定设置
        tau_mem=3.0,                # 极快的膜时间常数
        theta_pos=0.05,             # 极低的阈值
        theta_neg=-0.05,            # 极低的阈值
        surrogate_grad_beta=0.05,   # 极尖锐的代理梯度
        
        # Training参数 - 极保守设置
        batch_size=64,              # 极大的批次大小
        learning_rate=0.00001,      # 极低的学习率
        weight_decay=1e-2,          # 极强的权重衰减
        num_epochs=50,              # 减少训练轮数
        warmup_epochs=10,           # 适中的预热
        
        # Data parameters - 增强数据增强
        num_points=1024,
        normalize=True,
        augmentation=True,          # 启用数据增强
        cache_data=False,
        num_workers=4,
        
        # Optimization - 极保守优化
        optimizer='adamw',          # 使用AdamW
        scheduler='cosine',         # 余弦退火
        gradient_clip=0.001,        # 极严格的梯度裁剪
        
        # Regularization - 极强正则化
        dropout=0.8,                # 极高的dropout
        label_smoothing=0.3,        # 极强的标签平滑
        use_class_weights=True,     # 启用类别权重
        
        # Mixed precision - 禁用以提高稳定性
        use_amp=False,
        compile_model=False,
        
        # Early stopping - 极严格的早停
        early_stopping=False,
        patience=20,                 # 极少的耐心
        min_delta=1e-4,             # 极大的最小改进
        
        # SNN specific
        readout_mode='rate'
    )

def test_anti_overfitting_config():
    """测试反过拟合配置"""
    print("🔧 测试反过拟合配置...")
    
    config = get_anti_overfitting_config()
    
    print(f"📊 配置详情:")
    print(f"   - 隐藏层维度: {config.hidden_dims}")
    print(f"   - 时间步数: {config.num_time_steps}")
    print(f"   - 邻居数: {config.k_neighbors}")
    print(f"   - 批次大小: {config.batch_size}")
    print(f"   - 学习率: {config.learning_rate}")
    print(f"   - 权重衰减: {config.weight_decay}")
    print(f"   - Dropout: {config.dropout}")
    print(f"   - 标签平滑: {config.label_smoothing}")
    print(f"   - 早停耐心: {config.patience}")
    print(f"   - 梯度裁剪: {config.gradient_clip}")
    
    return config

if __name__ == "__main__":
    test_anti_overfitting_config()
