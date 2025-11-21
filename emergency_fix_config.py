#!/usr/bin/env python3
"""
紧急修复配置 - 解决模型无法学习的问题
基于调试结果，模型总是预测类别33，说明参数过于极端
"""

import sys
import os
from pathlib import Path

# 添加当前目录到路径
sys.path.append(str(Path(__file__).parent))

from configs.sgwcn_config import SGWCNConfig

def get_emergency_fix_config():
    """获取紧急修复配置 - 确保模型能够学习"""
    return SGWCNConfig(
        # Model architecture - 使用合理的参数确保学习能力
        hidden_dims=[64, 128, 256],  # 恢复到合理的维度
        num_time_steps=10,           # 恢复到合理的时间步数
        k_neighbors=20,              # 恢复到合理的邻居数
        chebyshev_order=3,           # 恢复到合理的阶数
        
        # Graph construction parameters - 使用默认值
        beta=1.0,                    # 使用默认值
        lambda_param=1.0,            # 使用默认值
        epsilon=1e-6,                # 使用默认值
        use_faiss=True,              # 启用FAISS加速
        
        # Spiking neuron parameters - 使用合理的阈值
        tau_mem=20.0,                # 使用默认值
        theta_pos=1.0,               # 使用合理的阈值
        theta_neg=-1.0,              # 使用合理的阈值
        surrogate_grad_beta=1.0,     # 使用默认值
        
        # Training参数 - 使用合理的设置
        batch_size=32,               # 使用合理的批次大小
        learning_rate=0.001,         # 使用合理的学习率
        weight_decay=1e-4,           # 使用合理的权重衰减
        num_epochs=100,              # 适中的训练轮数
        warmup_epochs=10,            # 适中的预热
        
        # Data parameters
        num_points=1024,
        normalize=True,
        augmentation=True,           # 启用数据增强
        cache_data=False,
        num_workers=4,
        
        # Optimization
        optimizer='adamw',           # 使用AdamW
        scheduler='cosine',          # 使用余弦退火
        gradient_clip=1.0,           # 使用合理的梯度裁剪
        
        # Regularization - 适度的正则化
        dropout=0.1,                 # 使用适度的dropout
        label_smoothing=0.1,         # 使用适度的标签平滑
        use_class_weights=True,      # 启用类别权重
        
        # Mixed precision
        use_amp=True,                # 启用混合精度
        compile_model=False,         # 禁用模型编译
        
        # Early stopping - 关闭早停，让模型充分学习
        early_stopping=False,
        patience=20,
        min_delta=1e-4,
        
        # SNN specific
        readout_mode='rate'
    )

def get_minimal_working_config():
    """最小可工作配置 - 如果紧急修复仍有问题"""
    return SGWCNConfig(
        # Model architecture - 最小但确保可学习
        hidden_dims=[32, 64],        # 最小但可学习的维度
        num_time_steps=8,            # 最小但足够的时间步数
        k_neighbors=16,              # 最小但足够的邻居数
        chebyshev_order=2,           # 最小但足够的阶数
        
        # Graph construction parameters
        beta=0.5,                    # 适中的beta
        lambda_param=0.5,            # 适中的lambda
        epsilon=1e-4,                # 适中的epsilon
        use_faiss=False,             # 禁用FAISS避免问题
        
        # Spiking neuron parameters
        tau_mem=15.0,                # 适中的膜时间常数
        theta_pos=0.5,               # 适中的阈值
        theta_neg=-0.5,              # 适中的阈值
        surrogate_grad_beta=0.8,     # 适中的代理梯度
        
        # Training参数
        batch_size=16,               # 较小的批次大小
        learning_rate=0.0005,        # 适中的学习率
        weight_decay=5e-4,           # 适中的权重衰减
        num_epochs=150,              # 更多训练轮数
        warmup_epochs=20,            # 更长的预热
        
        # Data parameters
        num_points=1024,
        normalize=True,
        augmentation=True,
        cache_data=False,
        num_workers=2,
        
        # Optimization
        optimizer='adamw',
        scheduler='cosine',
        gradient_clip=0.5,           # 更宽松的梯度裁剪
        
        # Regularization - 较少正则化
        dropout=0.05,                # 很少的dropout
        label_smoothing=0.05,        # 很少的标签平滑
        use_class_weights=True,
        
        # Mixed precision
        use_amp=False,               # 禁用混合精度避免问题
        compile_model=False,
        
        # Early stopping
        early_stopping=False,
        patience=20,
        min_delta=1e-4,
        
        # SNN specific
        readout_mode='rate'
    )

def get_memory_optimized_config():
    """内存优化配置 - 解决CUDA内存不足问题"""
    return SGWCNConfig(
        # Model architecture - 大幅减少内存使用
        hidden_dims=[32, 64],        # 更小的隐藏层
        num_time_steps=6,            # 减少时间步数
        k_neighbors=12,              # 减少邻居数
        chebyshev_order=2,           # 减少阶数
        
        # Graph construction parameters
        beta=0.8,                    # 适中的beta
        lambda_param=0.8,            # 适中的lambda
        epsilon=1e-4,                # 适中的epsilon
        use_faiss=False,             # 禁用FAISS避免内存问题
        
        # Spiking neuron parameters
        tau_mem=15.0,                # 适中的膜时间常数
        theta_pos=0.8,               # 适中的阈值
        theta_neg=-0.8,              # 适中的阈值
        surrogate_grad_beta=0.8,     # 适中的代理梯度
        
        # Training参数 - 大幅减少内存使用
        batch_size=8,                # 很小的批次大小
        learning_rate=0.001,         # 合理的学习率
        weight_decay=1e-4,           # 合理的权重衰减
        num_epochs=200,              # 更多训练轮数补偿小批次
        warmup_epochs=20,            # 更长的预热
        
        # Data parameters
        num_points=512,              # 减少点数
        normalize=True,
        augmentation=True,
        cache_data=False,            # 禁用缓存
        num_workers=2,               # 减少工作进程
        
        # Optimization
        optimizer='adamw',
        scheduler='cosine',
        gradient_clip=0.5,           # 更宽松的梯度裁剪
        
        # Regularization - 较少正则化
        dropout=0.1,                 # 适度的dropout
        label_smoothing=0.1,         # 适度的标签平滑
        use_class_weights=True,
        
        # Mixed precision
        use_amp=True,                # 启用混合精度节省内存
        compile_model=False,         # 禁用模型编译
        
        # Early stopping
        early_stopping=False,
        patience=20,
        min_delta=1e-4,
        
        # SNN specific
        readout_mode='rate'
    )

def get_ultra_memory_save_config():
    """超内存节省配置 - 极端内存优化"""
    return SGWCNConfig(
        # Model architecture - 最小内存使用
        hidden_dims=[16, 32],        # 最小隐藏层
        num_time_steps=4,            # 最小时间步数
        k_neighbors=8,               # 最小邻居数
        chebyshev_order=1,           # 最小阶数
        
        # Graph construction parameters
        beta=0.5,                    # 较小的beta
        lambda_param=0.5,            # 较小的lambda
        epsilon=1e-3,                # 较大的epsilon
        use_faiss=False,             # 禁用FAISS
        
        # Spiking neuron parameters
        tau_mem=10.0,                # 较小的膜时间常数
        theta_pos=0.5,               # 较小的阈值
        theta_neg=-0.5,              # 较小的阈值
        surrogate_grad_beta=0.5,     # 较小的代理梯度
        
        # Training参数 - 最小内存使用
        batch_size=4,                # 最小批次大小
        learning_rate=0.002,         # 稍高的学习率补偿小批次
        weight_decay=5e-4,           # 适中的权重衰减
        num_epochs=300,              # 更多训练轮数
        warmup_epochs=30,            # 更长的预热
        
        # Data parameters
        num_points=256,              # 最小点数
        normalize=True,
        augmentation=False,          # 禁用数据增强节省内存
        cache_data=False,            # 禁用缓存
        num_workers=1,               # 最小工作进程
        
        # Optimization
        optimizer='adam',            # 使用Adam而不是AdamW
        scheduler='step',            # 使用简单调度器
        gradient_clip=0.3,           # 更宽松的梯度裁剪
        
        # Regularization - 最少正则化
        dropout=0.05,                # 很少的dropout
        label_smoothing=0.05,        # 很少的标签平滑
        use_class_weights=False,     # 禁用类别权重节省内存
        
        # Mixed precision
        use_amp=True,                # 启用混合精度
        compile_model=False,         # 禁用模型编译
        
        # Early stopping
        early_stopping=False,
        patience=20,
        min_delta=1e-4,
        
        # SNN specific
        readout_mode='rate'
    )

def test_configs():
    """测试配置"""
    print("🔧 紧急修复配置测试...")
    
    configs = {
        "紧急修复": get_emergency_fix_config(),
        "最小可工作": get_minimal_working_config(),
        "内存优化": get_memory_optimized_config(),
        "超内存节省": get_ultra_memory_save_config()
    }
    
    for name, config in configs.items():
        print(f"\n{name}配置:")
        print(f"   - 隐藏层维度: {config.hidden_dims}")
        print(f"   - 时间步数: {config.num_time_steps}")
        print(f"   - 批次大小: {config.batch_size}")
        print(f"   - 点数: {config.num_points}")
        print(f"   - 学习率: {config.learning_rate}")
        print(f"   - Dropout: {config.dropout}")
        print(f"   - 阈值: ±{config.theta_pos}")
        print(f"   - 早停: {'关闭' if not config.early_stopping else '开启'}")
        print(f"   - 混合精度: {'开启' if config.use_amp else '关闭'}")

if __name__ == "__main__":
    test_configs()
