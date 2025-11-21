#!/usr/bin/env python3
"""
改进的训练配置 - 解决NaN和显存问题
"""

from configs.sgwcn_config import SGWCNConfig


def get_improved_config():
    """改进配置 - 解决NaN和显存问题"""
    return SGWCNConfig(
        # Model architecture
        hidden_dims=[64, 128, 256],    # 中等模型
        num_time_steps=8,              # 减少时间步数
        k_neighbors=16,                # 减少邻居数
        chebyshev_order=3,             # 降低阶数
        
        # Graph construction parameters
        beta=1.0,                      # 标准beta
        lambda_param=1.0,              # 标准lambda
        epsilon=1e-6,                  # 标准epsilon
        use_faiss=False,               # 禁用FAISS，减少显存使用
        
        # Spiking neuron parameters - NaN修复参数
        tau_mem=10.0,                  # 更快的膜时间常数，提高稳定性
        theta_pos=0.4,                 # 更低的阈值，避免NaN
        theta_neg=-0.4,                # 更低的阈值，避免NaN
        surrogate_grad_beta=1.0,       # 标准代理梯度
        
        # Training参数
        batch_size=8,                  # 适中的批次大小
        learning_rate=0.0003,          # 更低的学习率，避免NaN
        weight_decay=1e-4,             # 标准权重衰减
        num_epochs=200,                # 适中的训练轮数
        warmup_epochs=15,              # 减少预热轮数
        
        # Data parameters
        num_points=512,                # 减少点数，避免显存不足
        normalize=True,
        augmentation=True,             # 启用数据增强
        cache_data=False,              # 禁用缓存，减少显存使用
        num_workers=4,                 # 减少工作进程
        
        # Optimization
        optimizer='adamw',             # 使用AdamW
        scheduler='cosine',            # 使用余弦退火
        gradient_clip=0.1,             # 更严格的梯度裁剪，避免NaN
        
        # Regularization
        dropout=0.2,                   # 增加dropout
        label_smoothing=0.1,           # 增加标签平滑
        use_class_weights=True,        # 启用类别权重
        
        # Mixed precision
        use_amp=False,                 # 禁用混合精度，提高数值稳定性
        compile_model=False,           # 禁用模型编译避免多GPU问题
        
        # Early stopping
        early_stopping=True,
        patience=25,
        min_delta=1e-4,
        
        # SNN specific
        readout_mode='rate'
    )


def get_high_accuracy_config():
    """高精度配置 - 追求最高准确率"""
    return SGWCNConfig(
        # Model architecture - 大模型
        hidden_dims=[128, 256, 512],   # 大模型
        num_time_steps=12,             # 更多时间步数
        k_neighbors=24,                # 更多邻居
        chebyshev_order=4,             # 更高阶数
        
        # Graph construction parameters
        beta=1.0,                      # 标准beta
        lambda_param=1.0,              # 标准lambda
        epsilon=1e-6,                  # 标准epsilon
        use_faiss=True,                # 启用FAISS加速
        
        # Spiking neuron parameters
        tau_mem=15.0,                  # 适中的膜时间常数
        theta_pos=0.5,                 # 适中的阈值
        theta_neg=-0.5,                # 适中的阈值
        surrogate_grad_beta=1.0,       # 标准代理梯度
        
        # Training参数
        batch_size=12,                 # 较大批次
        learning_rate=0.0002,          # 较低学习率
        weight_decay=1e-4,             # 标准权重衰减
        num_epochs=300,                # 更多训练轮数
        warmup_epochs=25,              # 更多预热轮数
        
        # Data parameters
        num_points=1024,               # 完整点数
        normalize=True,
        augmentation=True,             # 启用数据增强
        cache_data=True,               # 启用缓存
        num_workers=6,                 # 更多工作进程
        
        # Optimization
        optimizer='adamw',             # 使用AdamW
        scheduler='cosine',            # 使用余弦退火
        gradient_clip=0.5,             # 适中的梯度裁剪
        
        # Regularization
        dropout=0.1,                   # 较低dropout
        label_smoothing=0.05,          # 较低标签平滑
        use_class_weights=True,        # 启用类别权重
        
        # Mixed precision
        use_amp=True,                  # 启用混合精度
        compile_model=False,           # 禁用模型编译
        
        # Early stopping
        early_stopping=True,
        patience=30,
        min_delta=1e-4,
        
        # SNN specific
        readout_mode='rate'
    )


def get_balanced_config():
    """平衡配置 - 性能与效率平衡"""
    return SGWCNConfig(
        # Model architecture - 平衡配置
        hidden_dims=[64, 128, 256],    # 中等模型
        num_time_steps=8,              # 适中时间步数
        k_neighbors=16,                # 适中邻居数
        chebyshev_order=3,             # 适中阶数
        
        # Graph construction parameters
        beta=1.0,                      # 标准beta
        lambda_param=1.0,              # 标准lambda
        epsilon=1e-6,                  # 标准epsilon
        use_faiss=False,               # 禁用FAISS
        
        # Spiking neuron parameters
        tau_mem=12.0,                  # 适中膜时间常数
        theta_pos=0.4,                 # 适中阈值
        theta_neg=-0.4,                # 适中阈值
        surrogate_grad_beta=1.0,       # 标准代理梯度
        
        # Training参数
        batch_size=8,                  # 适中批次
        learning_rate=0.0003,          # 适中学习率
        weight_decay=1e-4,             # 标准权重衰减
        num_epochs=200,                # 适中训练轮数
        warmup_epochs=15,              # 适中预热轮数
        
        # Data parameters
        num_points=512,                # 适中点数
        normalize=True,
        augmentation=True,             # 启用数据增强
        cache_data=False,              # 禁用缓存
        num_workers=4,                 # 适中工作进程
        
        # Optimization
        optimizer='adamw',             # 使用AdamW
        scheduler='cosine',            # 使用余弦退火
        gradient_clip=0.2,             # 适中梯度裁剪
        
        # Regularization
        dropout=0.15,                  # 适中dropout
        label_smoothing=0.08,          # 适中标签平滑
        use_class_weights=True,        # 启用类别权重
        
        # Mixed precision
        use_amp=True,                  # 启用混合精度
        compile_model=False,           # 禁用模型编译
        
        # Early stopping
        early_stopping=True,
        patience=25,
        min_delta=1e-4,
        
        # SNN specific
        readout_mode='rate'
    )


def get_memory_safe_config():
    """内存安全配置 - 解决CUDA OOM问题"""
    return SGWCNConfig(
        # Model architecture - 小模型
        hidden_dims=[32, 64, 128],     # 小模型
        num_time_steps=6,              # 减少时间步数
        k_neighbors=12,                # 减少邻居数
        chebyshev_order=2,             # 降低阶数
        
        # Graph construction parameters
        beta=1.0,                      # 标准beta
        lambda_param=1.0,              # 标准lambda
        epsilon=1e-6,                  # 标准epsilon
        use_faiss=False,               # 禁用FAISS
        
        # Spiking neuron parameters
        tau_mem=10.0,                  # 标准膜时间常数
        theta_pos=0.3,                 # 适中的阈值
        theta_neg=-0.3,                # 适中的阈值
        surrogate_grad_beta=1.0,       # 标准代理梯度
        
        # Training参数 - 小批次
        batch_size=4,                  # 小批次大小
        learning_rate=0.0005,          # 稍高的学习率
        weight_decay=1e-4,             # 标准权重衰减
        num_epochs=150,                # 减少训练轮数
        warmup_epochs=10,              # 减少预热轮数
        
        # Data parameters
        num_points=256,                # 减少点数
        normalize=True,
        augmentation=False,            # 禁用数据增强
        cache_data=False,              # 禁用缓存
        num_workers=2,                 # 减少工作进程
        
        # Optimization
        optimizer='adamw',             # 使用AdamW
        scheduler='cosine',            # 使用余弦退火
        gradient_clip=1.0,             # 适中的梯度裁剪
        
        # Regularization
        dropout=0.3,                   # 高dropout
        label_smoothing=0.1,           # 标签平滑
        use_class_weights=True,        # 启用类别权重
        
        # Mixed precision
        use_amp=True,                  # 启用混合精度
        compile_model=False,           # 禁用模型编译
        
        # Early stopping
        early_stopping=True,
        patience=20,
        min_delta=1e-4,
        
        # SNN specific
        readout_mode='rate'
    )


def get_multi_gpu_config():
    """多GPU配置 - 保守配置，避免显存不足"""
    return SGWCNConfig(
        # Model architecture - 保守配置，避免显存不足
        hidden_dims=[64, 128, 256],    # 中等模型，避免显存不足
        num_time_steps=8,              # 减少时间步数
        k_neighbors=16,                # 减少邻居数
        chebyshev_order=3,             # 降低阶数
        
        # Graph construction parameters
        beta=1.0,                      # 标准beta
        lambda_param=1.0,              # 标准lambda
        epsilon=1e-6,                  # 标准epsilon
        use_faiss=False,               # 禁用FAISS，减少显存使用
        
        # Spiking neuron parameters - NaN修复参数
        tau_mem=10.0,                  # 更快的膜时间常数，提高稳定性
        theta_pos=0.4,                 # 更低的阈值，避免NaN
        theta_neg=-0.4,                # 更低的阈值，避免NaN
        surrogate_grad_beta=1.0,       # 标准代理梯度
        
        # Training参数 - 保守批次大小
        batch_size=4,                  # 小批次大小，多GPU时翻倍为8
        learning_rate=0.0003,          # 更低的学习率，避免NaN
        weight_decay=1e-4,             # 标准权重衰减
        num_epochs=200,                # 适中的训练轮数
        warmup_epochs=15,              # 减少预热轮数
        
        # Data parameters
        num_points=512,                # 减少点数，避免显存不足
        normalize=True,
        augmentation=True,             # 启用数据增强
        cache_data=False,              # 禁用缓存，减少显存使用
        num_workers=4,                 # 减少工作进程
        
        # Optimization
        optimizer='adamw',             # 使用AdamW
        scheduler='cosine',            # 使用余弦退火
        gradient_clip=0.1,             # 更严格的梯度裁剪，避免NaN
        
        # Regularization
        dropout=0.2,                   # 增加dropout
        label_smoothing=0.1,           # 增加标签平滑
        use_class_weights=True,        # 启用类别权重
        
        # Mixed precision
        use_amp=False,                 # 禁用混合精度，提高数值稳定性
        compile_model=False,           # 禁用模型编译避免多GPU问题
        
        # Early stopping
        early_stopping=True,
        patience=25,
        min_delta=1e-4,
        
        # SNN specific
        readout_mode='rate'
    )


def get_multi_gpu_safe_config():
    """多GPU安全配置 - 极保守配置，确保不出现显存不足"""
    return SGWCNConfig(
        # Model architecture - 极保守配置
        hidden_dims=[32, 64, 128],     # 小模型
        num_time_steps=6,              # 最少时间步数
        k_neighbors=12,                # 最少邻居数
        chebyshev_order=2,             # 最低阶数
        
        # Graph construction parameters
        beta=1.0,                      # 标准beta
        lambda_param=1.0,              # 标准lambda
        epsilon=1e-6,                  # 标准epsilon
        use_faiss=False,               # 禁用FAISS
        
        # Spiking neuron parameters - NaN修复参数
        tau_mem=10.0,                  # 更快的膜时间常数，提高稳定性
        theta_pos=0.3,                 # 更低的阈值，避免NaN
        theta_neg=-0.3,                # 更低的阈值，避免NaN
        surrogate_grad_beta=1.0,       # 标准代理梯度
        
        # Training参数 - 极小批次
        batch_size=2,                  # 极小批次，多GPU时翻倍为4
        learning_rate=0.0003,          # 更低的学习率，避免NaN
        weight_decay=1e-4,             # 标准权重衰减
        num_epochs=150,                # 减少训练轮数
        warmup_epochs=10,              # 最少预热轮数
        
        # Data parameters
        num_points=256,                # 最少点数
        normalize=True,
        augmentation=False,            # 禁用数据增强
        cache_data=False,              # 禁用缓存
        num_workers=2,                 # 最少工作进程
        
        # Optimization
        optimizer='adamw',             # 使用AdamW
        scheduler='cosine',            # 使用余弦退火
        gradient_clip=0.1,             # 更严格的梯度裁剪，避免NaN
        
        # Regularization
        dropout=0.3,                   # 高dropout
        label_smoothing=0.1,           # 标签平滑
        use_class_weights=True,        # 启用类别权重
        
        # Mixed precision
        use_amp=False,                 # 禁用混合精度，提高数值稳定性
        compile_model=False,           # 禁用模型编译
        
        # Early stopping
        early_stopping=True,
        patience=20,
        min_delta=1e-4,
        
        # SNN specific
        readout_mode='rate'
    )


def get_nan_fixed_multi_gpu_config():
    """NaN修复的多GPU配置 - 专门解决NaN问题"""
    return SGWCNConfig(
        # Model architecture - 最小配置，避免NaN
        hidden_dims=[16, 32, 64],      # 最小模型
        num_time_steps=4,              # 最少时间步数
        k_neighbors=8,                 # 最少邻居数
        chebyshev_order=2,             # 最低阶数
        
        # Graph construction parameters
        beta=1.0,                      # 标准beta
        lambda_param=1.0,              # 标准lambda
        epsilon=1e-6,                  # 标准epsilon
        use_faiss=False,               # 禁用FAISS
        
        # Spiking neuron parameters - 极保守NaN修复参数
        tau_mem=5.0,                   # 极快的膜时间常数
        theta_pos=0.2,                 # 极低的阈值
        theta_neg=-0.2,                # 极低的阈值
        surrogate_grad_beta=0.5,       # 更小的代理梯度
        
        # Training参数 - 极保守设置
        batch_size=1,                  # 最小批次，多GPU时翻倍为2
        learning_rate=0.0001,          # 极低学习率
        weight_decay=1e-5,             # 更小权重衰减
        num_epochs=100,                # 减少训练轮数
        warmup_epochs=5,               # 最少预热轮数
        
        # Data parameters
        num_points=128,                # 最少点数
        normalize=True,
        augmentation=False,            # 禁用数据增强
        cache_data=False,              # 禁用缓存
        num_workers=1,                 # 最少工作进程
        
        # Optimization
        optimizer='adamw',             # 使用AdamW
        scheduler='cosine',            # 使用余弦退火
        gradient_clip=0.01,            # 极严格的梯度裁剪
        
        # Regularization
        dropout=0.5,                   # 极高dropout
        label_smoothing=0.2,           # 高标签平滑
        use_class_weights=False,       # 禁用类别权重
        
        # Mixed precision
        use_amp=False,                 # 禁用混合精度
        compile_model=False,           # 禁用模型编译
        
        # Early stopping
        early_stopping=True,
        patience=15,
        min_delta=1e-3,
        
        # SNN specific
        readout_mode='rate'
    )


def get_anti_overfitting_config():
    """抗过拟合配置 - 解决训练准确率27%但验证准确率23%的问题"""
    return SGWCNConfig(
        # Model architecture - 减小模型复杂度
        hidden_dims=[32, 64, 128],        # 更小的模型，减少过拟合
        num_time_steps=6,                 # 减少时间步数
        k_neighbors=12,                   # 减少邻居数
        chebyshev_order=2,                # 降低阶数
        
        # Graph construction parameters
        beta=0.8,                         # 降低beta，减少图连接强度
        lambda_param=0.8,                 # 降低lambda
        epsilon=1e-5,                     # 稍微增加epsilon
        use_faiss=False,                  # 禁用FAISS
        
        # Spiking neuron parameters - 更保守的参数
        tau_mem=15.0,                     # 更慢的膜时间常数，增加稳定性
        theta_pos=0.3,                    # 更低的阈值
        theta_neg=-0.3,                   # 更低的阈值
        surrogate_grad_beta=0.8,          # 降低代理梯度强度
        
        # Training参数 - 更保守的训练策略
        batch_size=6,                     # 更小的批次大小
        learning_rate=0.0001,             # 更低的学习率
        weight_decay=5e-4,                # 增加权重衰减
        num_epochs=300,                   # 增加训练轮数
        warmup_epochs=20,                 # 增加预热轮数
        
        # Data parameters
        num_points=256,                   # 减少点数
        normalize=True,
        augmentation=True,                # 保持数据增强
        cache_data=False,                 # 禁用缓存
        num_workers=2,                    # 减少工作进程
        
        # Optimization
        optimizer='adamw',                # 使用AdamW
        scheduler='cosine',               # 使用余弦退火
        gradient_clip=0.05,               # 更严格的梯度裁剪
        
        # Regularization - 强化正则化
        dropout=0.4,                      # 增加dropout
        label_smoothing=0.3,              # 增加标签平滑
        use_class_weights=True,           # 启用类别权重
        
        # Mixed precision
        use_amp=False,                    # 禁用混合精度
        compile_model=False,              # 禁用模型编译
        
        # Early stopping - 关闭早停，让模型训练更长时间
        early_stopping=False,             # 关闭早停
        patience=50,                      # 即使开启也设置更大的patience
        min_delta=1e-4,                   # 更小的最小改善
        
        # SNN specific
        readout_mode='rate'
    )


def get_strong_regularization_config():
    """强正则化配置 - 极强正则化防止过拟合"""
    return SGWCNConfig(
        # Model architecture - 最小模型
        hidden_dims=[16, 32, 64],         # 最小模型
        num_time_steps=4,                 # 最少时间步数
        k_neighbors=8,                    # 最少邻居数
        chebyshev_order=2,                # 最低阶数
        
        # Graph construction parameters
        beta=0.5,                         # 很低的beta
        lambda_param=0.5,                 # 很低的lambda
        epsilon=1e-4,                     # 更大的epsilon
        use_faiss=False,                  # 禁用FAISS
        
        # Spiking neuron parameters
        tau_mem=20.0,                     # 很慢的膜时间常数
        theta_pos=0.2,                    # 很低的阈值
        theta_neg=-0.2,                   # 很低的阈值
        surrogate_grad_beta=0.5,          # 很低的代理梯度
        
        # Training参数
        batch_size=4,                     # 很小批次
        learning_rate=0.00005,            # 很低学习率
        weight_decay=1e-3,                # 很高权重衰减
        num_epochs=400,                   # 更多训练轮数
        warmup_epochs=30,                 # 更多预热轮数
        
        # Data parameters
        num_points=128,                   # 很少点数
        normalize=True,
        augmentation=True,                # 保持数据增强
        cache_data=False,                 # 禁用缓存
        num_workers=1,                    # 最少工作进程
        
        # Optimization
        optimizer='adamw',                # 使用AdamW
        scheduler='cosine',               # 使用余弦退火
        gradient_clip=0.01,               # 极严格梯度裁剪
        
        # Regularization - 极强正则化
        dropout=0.6,                      # 极高dropout
        label_smoothing=0.4,              # 极高标签平滑
        use_class_weights=True,           # 启用类别权重
        
        # Mixed precision
        use_amp=False,                    # 禁用混合精度
        compile_model=False,              # 禁用模型编译
        
        # Early stopping - 关闭早停
        early_stopping=False,             # 关闭早停
        patience=100,                     # 极大patience
        min_delta=1e-5,                   # 极小最小改善
        
        # SNN specific
        readout_mode='rate'
    )

def get_high_accuracy_65_based_config():
    """基于65%精度配置的高精度版本 - 参考emergency_fix成功配置"""
    return SGWCNConfig(
        # Model architecture - 基于65%成功配置，适度增强
        hidden_dims=[64, 128, 256],       # 保持65%配置的维度
        num_time_steps=12,                # 增加时间步数提高表达能力
        k_neighbors=24,                   # 增加邻居数提高图连接
        chebyshev_order=3,                # 保持65%配置的阶数
        
        # Graph construction parameters - 基于65%配置
        beta=1.0,                         # 保持65%配置的beta
        lambda_param=1.0,                 # 保持65%配置的lambda
        epsilon=1e-6,                     # 保持65%配置的epsilon
        use_faiss=True,                   # 保持65%配置的FAISS
        
        # Spiking neuron parameters - 基于65%配置，适度优化
        tau_mem=20.0,                     # 保持65%配置的膜时间常数
        theta_pos=0.8,                    # 稍微降低阈值提高敏感性
        theta_neg=-0.8,                   # 稍微降低阈值提高敏感性
        surrogate_grad_beta=1.2,          # 稍微增加代理梯度强度
        
        # Training参数 - 基于65%配置，适度优化
        batch_size=24,                    # 稍微减小批次大小提高梯度更新频率
        learning_rate=0.0008,             # 稍微降低学习率提高稳定性
        weight_decay=8e-5,                # 稍微增加权重衰减
        num_epochs=300,                   # 增加训练轮数
        warmup_epochs=15,                 # 稍微增加预热轮数
        
        # Data parameters - 基于65%配置
        num_points=1024,                  # 保持65%配置的点数
        normalize=True,
        augmentation=True,                # 保持65%配置的数据增强
        cache_data=False,                 # 禁用缓存避免内存问题
        num_workers=4,                    # 保持65%配置的工作进程
        
        # Optimization - 基于65%配置
        optimizer='adamw',                # 保持65%配置的优化器
        scheduler='cosine',               # 保持65%配置的调度器
        gradient_clip=0.8,                # 稍微降低梯度裁剪提高学习能力
        
        # Regularization - 基于65%配置，适度调整
        dropout=0.15,                     # 稍微增加dropout
        label_smoothing=0.15,             # 稍微增加标签平滑
        use_class_weights=True,           # 保持65%配置的类别权重
        
        # Mixed precision - 基于65%配置
        use_amp=True,                     # 保持65%配置的混合精度
        compile_model=False,              # 保持65%配置的编译设置
        
        # Early stopping - 基于65%配置
        early_stopping=False,             # 保持65%配置的早停设置
        patience=30,                      # 即使开启也设置合理的patience
        min_delta=1e-4,                   # 保持65%配置的最小改善
        
        # SNN specific
        readout_mode='rate'
    )

def get_ultra_high_accuracy_config():
    """超高精度配置 - 在65%基础上进一步优化"""
    return SGWCNConfig(
        # Model architecture - 在65%基础上进一步增大
        hidden_dims=[96, 192, 384],       # 进一步增大隐藏层
        num_time_steps=15,                # 进一步增加时间步数
        k_neighbors=32,                   # 进一步增加邻居数
        chebyshev_order=4,                # 增加Chebyshev阶数
        
        # Graph construction parameters - 保持稳定
        beta=1.0,                         # 保持65%配置的beta
        lambda_param=1.0,                 # 保持65%配置的lambda
        epsilon=1e-6,                     # 保持65%配置的epsilon
        use_faiss=True,                   # 保持65%配置的FAISS
        
        # Spiking neuron parameters - 进一步优化
        tau_mem=18.0,                     # 稍微调整膜时间常数
        theta_pos=0.6,                    # 进一步降低阈值
        theta_neg=-0.6,                   # 进一步降低阈值
        surrogate_grad_beta=1.5,          # 增加代理梯度强度
        
        # Training参数 - 进一步优化
        batch_size=20,                    # 适中的批次大小
        learning_rate=0.0005,             # 进一步降低学习率
        weight_decay=1e-4,                # 适中的权重衰减
        num_epochs=400,                   # 更多训练轮数
        warmup_epochs=20,                 # 更长的预热
        
        # Data parameters - 保持稳定
        num_points=1024,                  # 保持65%配置的点数
        normalize=True,
        augmentation=True,                # 保持65%配置的数据增强
        cache_data=False,                 # 禁用缓存
        num_workers=4,                    # 保持65%配置的工作进程
        
        # Optimization - 进一步优化
        optimizer='adamw',                # 保持65%配置的优化器
        scheduler='cosine',               # 保持65%配置的调度器
        gradient_clip=0.6,                # 进一步降低梯度裁剪
        
        # Regularization - 进一步优化
        dropout=0.2,                      # 适中的dropout
        label_smoothing=0.2,              # 适中的标签平滑
        use_class_weights=True,           # 保持65%配置的类别权重
        
        # Mixed precision - 保持稳定
        use_amp=True,                     # 保持65%配置的混合精度
        compile_model=False,              # 保持65%配置的编译设置
        
        # Early stopping - 保持65%配置
        early_stopping=False,             # 保持65%配置的早停设置
        patience=40,                      # 即使开启也设置合理的patience
        min_delta=1e-4,                   # 保持65%配置的最小改善
        
        # SNN specific
        readout_mode='rate'
    )

def get_multi_gpu_high_accuracy_config():
    """多GPU高精度配置 - 专门为多GPU训练优化"""
    return SGWCNConfig(
        # Model architecture - 基于65%配置，适合多GPU
        hidden_dims=[64, 128, 256],       # 保持65%配置的维度
        num_time_steps=12,                # 增加时间步数
        k_neighbors=24,                   # 增加邻居数
        chebyshev_order=3,                # 保持65%配置的阶数
        
        # Graph construction parameters - 基于65%配置
        beta=1.0,                         # 保持65%配置的beta
        lambda_param=1.0,                 # 保持65%配置的lambda
        epsilon=1e-6,                     # 保持65%配置的epsilon
        use_faiss=True,                   # 保持65%配置的FAISS
        
        # Spiking neuron parameters - 基于65%配置
        tau_mem=20.0,                     # 保持65%配置的膜时间常数
        theta_pos=0.8,                    # 稍微降低阈值
        theta_neg=-0.8,                   # 稍微降低阈值
        surrogate_grad_beta=1.2,          # 稍微增加代理梯度强度
        
        # Training参数 - 多GPU优化
        batch_size=12,                    # 单GPU批次大小，双GPU时变成24
        learning_rate=0.0012,             # 稍微提高学习率补偿多GPU
        weight_decay=8e-5,                # 保持权重衰减
        num_epochs=300,                   # 增加训练轮数
        warmup_epochs=20,                 # 增加预热轮数
        
        # Data parameters - 基于65%配置
        num_points=1024,                  # 保持65%配置的点数
        normalize=True,
        augmentation=True,                # 保持65%配置的数据增强
        cache_data=False,                 # 禁用缓存避免内存问题
        num_workers=4,                    # 保持65%配置的工作进程
        
        # Optimization - 多GPU优化
        optimizer='adamw',                # 保持65%配置的优化器
        scheduler='cosine',               # 保持65%配置的调度器
        gradient_clip=0.6,                # 稍微降低梯度裁剪
        
        # Regularization - 多GPU优化
        dropout=0.12,                     # 稍微降低dropout
        label_smoothing=0.12,             # 稍微降低标签平滑
        use_class_weights=True,           # 保持65%配置的类别权重
        
        # Mixed precision - 多GPU优化
        use_amp=True,                     # 保持65%配置的混合精度
        compile_model=False,              # 保持65%配置的编译设置
        
        # Early stopping - 基于65%配置
        early_stopping=False,             # 保持65%配置的早停设置
        patience=30,                      # 即使开启也设置合理的patience
        min_delta=1e-4,                   # 保持65%配置的最小改善
        
        # SNN specific
        readout_mode='rate'
    )

def get_memory_optimized_65_based_config():
    """基于65%配置的内存优化版本 - 在保持精度的同时减少显存使用"""
    return SGWCNConfig(
        # Model architecture - 基于65%配置，适度减小
        hidden_dims=[48, 96, 192],       # 稍微减小隐藏层维度
        num_time_steps=10,                # 保持65%配置的时间步数
        k_neighbors=20,                   # 保持65%配置的邻居数
        chebyshev_order=2,                # 稍微降低Chebyshev阶数
        
        # Graph construction parameters - 基于65%配置
        beta=1.0,                         # 保持65%配置的beta
        lambda_param=1.0,                 # 保持65%配置的lambda
        epsilon=1e-6,                     # 保持65%配置的epsilon
        use_faiss=True,                   # 保持65%配置的FAISS
        
        # Spiking neuron parameters - 基于65%配置
        tau_mem=20.0,                     # 保持65%配置的膜时间常数
        theta_pos=0.8,                    # 保持65%配置的阈值
        theta_neg=-0.8,                   # 保持65%配置的阈值
        surrogate_grad_beta=1.2,          # 保持65%配置的代理梯度强度
        
        # Training参数 - 内存优化
        batch_size=8,                     # 减小批次大小，双GPU时变成16
        learning_rate=0.001,              # 稍微提高学习率补偿小批次
        weight_decay=8e-5,                # 保持权重衰减
        num_epochs=350,                   # 增加训练轮数补偿小批次
        warmup_epochs=20,                 # 保持预热轮数
        
        # Data parameters - 内存优化
        num_points=512,                   # 减少点数，从1024降到512
        normalize=True,
        augmentation=True,                # 保持数据增强
        cache_data=False,                 # 禁用缓存
        num_workers=4,                    # 保持工作进程
        
        # Optimization - 基于65%配置
        optimizer='adamw',                # 保持65%配置的优化器
        scheduler='cosine',               # 保持65%配置的调度器
        gradient_clip=0.8,                # 保持65%配置的梯度裁剪
        
        # Regularization - 基于65%配置
        dropout=0.15,                     # 保持65%配置的dropout
        label_smoothing=0.15,             # 保持65%配置的标签平滑
        use_class_weights=True,           # 保持65%配置的类别权重
        
        # Mixed precision - 基于65%配置
        use_amp=True,                     # 保持65%配置的混合精度
        compile_model=False,              # 保持65%配置的编译设置
        
        # Early stopping - 基于65%配置
        early_stopping=False,             # 保持65%配置的早停设置
        patience=30,                      # 保持65%配置的patience
        min_delta=1e-4,                   # 保持65%配置的最小改善
        
        # SNN specific
        readout_mode='rate'
    )

def get_ultra_memory_safe_65_based_config():
    """基于65%配置的超内存安全版本 - 最小显存使用"""
    return SGWCNConfig(
        # Model architecture - 基于65%配置，大幅减小
        hidden_dims=[32, 64, 128],        # 进一步减小隐藏层维度
        num_time_steps=8,                 # 减少时间步数
        k_neighbors=16,                   # 减少邻居数
        chebyshev_order=2,                # 保持Chebyshev阶数
        
        # Graph construction parameters - 基于65%配置
        beta=1.0,                         # 保持65%配置的beta
        lambda_param=1.0,                 # 保持65%配置的lambda
        epsilon=1e-6,                     # 保持65%配置的epsilon
        use_faiss=False,                  # 禁用FAISS节省内存
        
        # Spiking neuron parameters - 基于65%配置
        tau_mem=20.0,                     # 保持65%配置的膜时间常数
        theta_pos=0.8,                    # 保持65%配置的阈值
        theta_neg=-0.8,                   # 保持65%配置的阈值
        surrogate_grad_beta=1.2,          # 保持65%配置的代理梯度强度
        
        # Training参数 - 超内存优化
        batch_size=4,                     # 极小批次大小，双GPU时变成8
        learning_rate=0.0015,             # 进一步提高学习率
        weight_decay=8e-5,                # 保持权重衰减
        num_epochs=400,                   # 更多训练轮数
        warmup_epochs=25,                 # 增加预热轮数
        
        # Data parameters - 超内存优化
        num_points=256,                   # 大幅减少点数
        normalize=True,
        augmentation=True,                # 保持数据增强
        cache_data=False,                 # 禁用缓存
        num_workers=2,                    # 减少工作进程
        
        # Optimization - 基于65%配置
        optimizer='adamw',                # 保持65%配置的优化器
        scheduler='cosine',               # 保持65%配置的调度器
        gradient_clip=0.8,                # 保持65%配置的梯度裁剪
        
        # Regularization - 基于65%配置
        dropout=0.15,                     # 保持65%配置的dropout
        label_smoothing=0.15,             # 保持65%配置的标签平滑
        use_class_weights=True,           # 保持65%配置的类别权重
        
        # Mixed precision - 基于65%配置
        use_amp=True,                     # 保持65%配置的混合精度
        compile_model=False,              # 保持65%配置的编译设置
        
        # Early stopping - 基于65%配置
        early_stopping=False,             # 保持65%配置的早停设置
        patience=30,                      # 保持65%配置的patience
        min_delta=1e-4,                   # 保持65%配置的最小改善
        
        # SNN specific
        readout_mode='rate'
    )

def get_nan_fixed_70_based_config():
    """基于70%成功配置的NaN修复版本 - 保持高精度同时解决NaN问题"""
    return SGWCNConfig(
        # Model architecture - 基于70%成功配置
        hidden_dims=[48, 96, 192],       # 保持70%配置的隐藏层维度
        num_time_steps=10,                # 保持70%配置的时间步数
        k_neighbors=20,                   # 保持70%配置的邻居数
        chebyshev_order=2,                # 保持70%配置的Chebyshev阶数
        
        # Graph construction parameters - 基于70%配置
        beta=1.0,                         # 保持70%配置的beta
        lambda_param=1.0,                 # 保持70%配置的lambda
        epsilon=1e-6,                     # 保持70%配置的epsilon
        use_faiss=True,                   # 保持70%配置的FAISS
        
        # Spiking neuron parameters - NaN修复优化
        tau_mem=15.0,                     # 稍微降低膜时间常数，提高稳定性
        theta_pos=0.6,                    # 降低阈值，减少极端值
        theta_neg=-0.6,                   # 降低阈值，减少极端值
        surrogate_grad_beta=1.0,          # 降低代理梯度强度，提高稳定性
        
        # Training参数 - 基于70%配置，NaN优化
        batch_size=6,                     # 稍微减小批次大小，双GPU时变成16
        learning_rate=0.00008,             # 稍微降低学习率，提高稳定性
        weight_decay=1e-4,                # 稍微增加权重衰减
        num_epochs=400,                   # 增加训练轮数
        warmup_epochs=25,                 # 增加预热轮数
        
        # Data parameters - 基于70%配置
        num_points=512,                   # 保持70%配置的点数
        normalize=True,
        augmentation=True,                # 保持数据增强
        cache_data=False,                 # 保持禁用缓存
        num_workers=4,                    # 保持工作进程
        
        # Optimization - NaN修复优化
        optimizer='adamw',                # 保持70%配置的优化器
        scheduler='cosine',               # 保持70%配置的调度器
        gradient_clip=0.3,                # 大幅降低梯度裁剪，防止梯度爆炸
        
        # Regularization - 基于70%配置，增强稳定性
        dropout=0.2,                      # 稍微增加dropout
        label_smoothing=0.2,              # 稍微增加标签平滑
        use_class_weights=True,           # 保持类别权重
        
        # Mixed precision - NaN修复
        use_amp=False,                    # 禁用混合精度，提高数值稳定性
        compile_model=False,              # 保持编译设置
        
        # Early stopping - 基于70%配置
        early_stopping=False,             # 保持70%配置的早停设置
        patience=30,                      # 保持patience
        min_delta=1e-4,                   # 保持最小改善
        
        # SNN specific
        readout_mode='rate'
    )

def get_ultra_stable_70_based_config():
    """基于70%配置的超稳定版本 - 最大化稳定性，最小化NaN风险"""
    return SGWCNConfig(
        # Model architecture - 基于70%配置，进一步稳定化
        hidden_dims=[32, 64, 128],        # 进一步减小隐藏层维度
        num_time_steps=8,                 # 减少时间步数
        k_neighbors=16,                   # 减少邻居数
        chebyshev_order=2,                # 保持Chebyshev阶数
        
        # Graph construction parameters - 基于70%配置
        beta=1.0,                         # 保持70%配置的beta
        lambda_param=1.0,                 # 保持70%配置的lambda
        epsilon=1e-5,                     # 稍微增加epsilon，提高数值稳定性
        use_faiss=False,                  # 禁用FAISS，使用更稳定的k-NN
        
        # Spiking neuron parameters - 超稳定设置
        tau_mem=12.0,                     # 进一步降低膜时间常数
        theta_pos=0.4,                    # 大幅降低阈值
        theta_neg=-0.4,                   # 大幅降低阈值
        surrogate_grad_beta=0.8,          # 进一步降低代理梯度强度
        
        # Training参数 - 超稳定设置
        batch_size=6,                     # 进一步减小批次大小，双GPU时变成12
        learning_rate=0.0005,             # 进一步降低学习率
        weight_decay=2e-4,                # 增加权重衰减
        num_epochs=500,                   # 更多训练轮数
        warmup_epochs=30,                 # 更多预热轮数
        
        # Data parameters - 基于70%配置
        num_points=256,                   # 减少点数，降低计算复杂度
        normalize=True,
        augmentation=True,                # 保持数据增强
        cache_data=False,                 # 保持禁用缓存
        num_workers=2,                    # 减少工作进程
        
        # Optimization - 超稳定设置
        optimizer='adamw',                # 保持优化器
        scheduler='cosine',               # 保持调度器
        gradient_clip=0.1,                # 极低的梯度裁剪
        
        # Regularization - 超稳定设置
        dropout=0.25,                     # 增加dropout
        label_smoothing=0.25,             # 增加标签平滑
        use_class_weights=True,           # 保持类别权重
        
        # Mixed precision - 超稳定设置
        use_amp=False,                    # 禁用混合精度
        compile_model=False,              # 保持编译设置
        
        # Early stopping - 基于70%配置
        early_stopping=False,             # 保持早停设置
        patience=30,                      # 保持patience
        min_delta=1e-4,                   # 保持最小改善
        
        # SNN specific
        readout_mode='rate'
    )


def get_dual_4090_optimized_config():
    """双RTX 4090优化配置 - 充分利用显存，避免NaN，提升精度"""
    return SGWCNConfig(
        # Model architecture - 基于当前57.5%配置，适度增强
        hidden_dims=[64, 128, 256],       # 增加隐藏层维度，提升模型容量
        num_time_steps=12,                # 增加时间步数，提升表达能力
        k_neighbors=24,                   # 增加邻居数，提升图连接
        chebyshev_order=3,                # 增加Chebyshev阶数
        
        # Graph construction parameters - 保持稳定
        beta=1.0,                         # 保持标准beta
        lambda_param=1.0,                 # 保持标准lambda
        epsilon=1e-6,                     # 保持标准epsilon
        use_faiss=True,                   # 启用FAISS加速
        
        # Spiking neuron parameters - NaN防护优化
        tau_mem=18.0,                     # 适中的膜时间常数，平衡稳定性和表达能力
        theta_pos=0.5,                    # 适中的阈值，避免极端值
        theta_neg=-0.5,                   # 适中的阈值，避免极端值
        surrogate_grad_beta=1.0,          # 标准代理梯度强度
        
        # Training参数 - 精度优化
        batch_size=16,                    # 增加批次大小，双GPU时变成32，充分利用显存
        learning_rate=0.0002,             # 提高学习率，加速收敛
        weight_decay=8e-5,                # 适中的权重衰减
        num_epochs=400,                   # 保持训练轮数
        warmup_epochs=25,                 # 保持预热轮数
        
        # Data parameters - 充分利用显存
        num_points=1024,                  # 增加点数，提升数据质量
        normalize=True,
        augmentation=True,                # 保持数据增强
        cache_data=True,                  # 启用缓存，加速训练
        num_workers=6,                    # 增加工作进程
        
        # Optimization - 精度优化
        optimizer='adamw',                # 保持AdamW
        scheduler='cosine',               # 保持余弦退火
        gradient_clip=0.5,                # 适中的梯度裁剪，防止NaN
        
        # Regularization - 平衡正则化
        dropout=0.15,                     # 适中的dropout
        label_smoothing=0.1,              # 适中的标签平滑
        use_class_weights=True,           # 保持类别权重
        
        # Mixed precision - 稳定性优先
        use_amp=False,                    # 禁用混合精度，避免NaN
        compile_model=False,              # 保持编译设置
        
        # Early stopping - 关闭早停
        early_stopping=False,             # 关闭早停，让模型充分训练
        patience=30,                      # 即使开启也设置合理patience
        min_delta=1e-4,                   # 保持最小改善
        
        # SNN specific
        readout_mode='rate'
    )


def get_dual_4090_high_accuracy_config():
    """双RTX 4090高精度配置 - 追求最高精度，充分利用显存"""
    return SGWCNConfig(
        # Model architecture - 大模型，充分利用显存
        hidden_dims=[96, 192, 384],       # 大隐藏层维度
        num_time_steps=15,                # 更多时间步数
        k_neighbors=32,                   # 更多邻居数
        chebyshev_order=4,                # 更高Chebyshev阶数
        
        # Graph construction parameters - 保持稳定
        beta=1.0,                         # 保持标准beta
        lambda_param=1.0,                 # 保持标准lambda
        epsilon=1e-6,                     # 保持标准epsilon
        use_faiss=True,                   # 启用FAISS加速
        
        # Spiking neuron parameters - 高精度优化
        tau_mem=20.0,                     # 较慢的膜时间常数，提升表达能力
        theta_pos=0.6,                    # 适中的阈值
        theta_neg=-0.6,                   # 适中的阈值
        surrogate_grad_beta=1.2,          # 稍微增加代理梯度强度
        
        # Training参数 - 高精度优化
        batch_size=20,                    # 大批次大小，双GPU时变成40
        learning_rate=0.00015,            # 较低学习率，精细调优
        weight_decay=1e-4,                # 标准权重衰减
        num_epochs=500,                   # 更多训练轮数
        warmup_epochs=30,                 # 更多预热轮数
        
        # Data parameters - 充分利用显存
        num_points=1024,                  # 完整点数
        normalize=True,
        augmentation=True,                # 保持数据增强
        cache_data=True,                  # 启用缓存
        num_workers=8,                    # 更多工作进程
        
        # Optimization - 高精度优化
        optimizer='adamw',                # 保持AdamW
        scheduler='cosine',               # 保持余弦退火
        gradient_clip=0.3,                # 较严格的梯度裁剪，防止NaN
        
        # Regularization - 精细正则化
        dropout=0.1,                      # 较低dropout，保持模型容量
        label_smoothing=0.05,             # 较低标签平滑
        use_class_weights=True,           # 保持类别权重
        
        # Mixed precision - 稳定性优先
        use_amp=False,                    # 禁用混合精度，避免NaN
        compile_model=False,              # 保持编译设置
        
        # Early stopping - 关闭早停
        early_stopping=False,             # 关闭早停
        patience=40,                      # 即使开启也设置合理patience
        min_delta=1e-4,                   # 保持最小改善
        
        # SNN specific
        readout_mode='rate'
    )


def get_dual_4090_optimized_dynamic_lr_config():
    """双RTX 4090优化配置 + 动态学习率 - 支持多种学习率调度策略"""
    return SGWCNConfig(
        # Model architecture - 基于当前57.5%配置，适度增强
        hidden_dims=[64, 128, 256],       # 增加隐藏层维度，提升模型容量
        num_time_steps=12,                # 增加时间步数，提升表达能力
        k_neighbors=24,                   # 增加邻居数，提升图连接
        chebyshev_order=3,                # 增加Chebyshev阶数
        
        # Graph construction parameters - 保持稳定
        beta=1.0,                         # 保持标准beta
        lambda_param=1.0,                 # 保持标准lambda
        epsilon=1e-6,                     # 保持标准epsilon
        use_faiss=True,                   # 启用FAISS加速
        
        # Spiking neuron parameters - NaN防护优化
        tau_mem=18.0,                     # 适中的膜时间常数，平衡稳定性和表达能力
        theta_pos=0.5,                    # 适中的阈值，避免极端值
        theta_neg=-0.5,                   # 适中的阈值，避免极端值
        surrogate_grad_beta=1.0,          # 标准代理梯度强度
        
        # Training参数 - 精度优化 + 动态学习率
        batch_size=16,                    # 增加批次大小，双GPU时变成32，充分利用显存
        learning_rate=0.0003,             # 初始学习率，动态调整
        weight_decay=8e-5,                # 适中的权重衰减
        num_epochs=400,                   # 保持训练轮数
        warmup_epochs=25,                 # 保持预热轮数
        
        # Data parameters - 充分利用显存
        num_points=1024,                  # 增加点数，提升数据质量
        normalize=True,
        augmentation=True,                # 保持数据增强
        cache_data=True,                  # 启用缓存，加速训练
        num_workers=6,                    # 增加工作进程
        
        # Optimization - 精度优化 + 动态学习率
        optimizer='adamw',                # 保持AdamW
        scheduler='cosine',               # 余弦退火调度器
        gradient_clip=0.5,                # 适中的梯度裁剪，防止NaN
        
        # Regularization - 平衡正则化
        dropout=0.15,                     # 适中的dropout
        label_smoothing=0.1,              # 适中的标签平滑
        use_class_weights=True,           # 保持类别权重
        
        # Mixed precision - 稳定性优先
        use_amp=False,                    # 禁用混合精度，避免NaN
        compile_model=False,              # 保持编译设置
        
        # Early stopping - 关闭早停
        early_stopping=False,             # 关闭早停，让模型充分训练
        patience=30,                      # 即使开启也设置合理patience
        min_delta=1e-4,                   # 保持最小改善
        
        # SNN specific
        readout_mode='rate'
    )


def get_dual_4090_high_accuracy_dynamic_lr_config():
    """双RTX 4090高精度配置 + 动态学习率 - 追求最高精度，支持多种学习率策略"""
    return SGWCNConfig(
        # Model architecture - 大模型，充分利用显存
        hidden_dims=[96, 192, 384],       # 大隐藏层维度
        num_time_steps=15,                # 更多时间步数
        k_neighbors=32,                   # 更多邻居数
        chebyshev_order=4,                # 更高Chebyshev阶数
        
        # Graph construction parameters - 保持稳定
        beta=1.0,                         # 保持标准beta
        lambda_param=1.0,                 # 保持标准lambda
        epsilon=1e-6,                     # 保持标准epsilon
        use_faiss=True,                   # 启用FAISS加速
        
        # Spiking neuron parameters - 高精度优化
        tau_mem=20.0,                     # 较慢的膜时间常数，提升表达能力
        theta_pos=0.6,                    # 适中的阈值
        theta_neg=-0.6,                   # 适中的阈值
        surrogate_grad_beta=1.2,          # 稍微增加代理梯度强度
        
        # Training参数 - 高精度优化 + 动态学习率
        batch_size=20,                    # 大批次大小，双GPU时变成40
        learning_rate=0.0002,             # 初始学习率，动态调整
        weight_decay=1e-4,                # 标准权重衰减
        num_epochs=500,                   # 更多训练轮数
        warmup_epochs=30,                 # 更多预热轮数
        
        # Data parameters - 充分利用显存
        num_points=1024,                  # 完整点数
        normalize=True,
        augmentation=True,                # 保持数据增强
        cache_data=True,                  # 启用缓存
        num_workers=8,                    # 更多工作进程
        
        # Optimization - 高精度优化 + 动态学习率
        optimizer='adamw',                # 保持AdamW
        scheduler='cosine',               # 余弦退火调度器
        gradient_clip=0.3,                # 较严格的梯度裁剪，防止NaN
        
        # Regularization - 精细正则化
        dropout=0.1,                      # 较低dropout，保持模型容量
        label_smoothing=0.05,             # 较低标签平滑
        use_class_weights=True,           # 保持类别权重
        
        # Mixed precision - 稳定性优先
        use_amp=False,                    # 禁用混合精度，避免NaN
        compile_model=False,              # 保持编译设置
        
        # Early stopping - 关闭早停
        early_stopping=False,             # 关闭早停
        patience=40,                      # 即使开启也设置合理patience
        min_delta=1e-4,                   # 保持最小改善
        
        # SNN specific
        readout_mode='rate'
    )


def get_dual_4090_memory_safe_dynamic_lr_config():
    """双RTX 4090内存安全配置 + 动态学习率 - 避免OOM，保持高精度"""
    return SGWCNConfig(
        # Model architecture - 内存安全的大模型
        hidden_dims=[80, 160, 320],       # 适中的隐藏层维度，避免OOM
        num_time_steps=12,                # 适中的时间步数
        k_neighbors=24,                   # 适中的邻居数
        chebyshev_order=3,                # 适中的Chebyshev阶数
        
        # Graph construction parameters - 保持稳定
        beta=1.0,                         # 保持标准beta
        lambda_param=1.0,                 # 保持标准lambda
        epsilon=1e-6,                     # 保持标准epsilon
        use_faiss=True,                   # 启用FAISS加速
        
        # Spiking neuron parameters - 高精度优化
        tau_mem=18.0,                     # 适中的膜时间常数
        theta_pos=0.5,                    # 适中的阈值
        theta_neg=-0.5,                   # 适中的阈值
        surrogate_grad_beta=1.1,          # 适中的代理梯度强度
        
        # Training参数 - 内存安全 + 动态学习率
        batch_size=12,                    # 适中的批次大小，双GPU时变成24
        learning_rate=0.00025,            # 适中的初始学习率
        weight_decay=8e-5,                # 适中的权重衰减
        num_epochs=400,                   # 适中的训练轮数
        warmup_epochs=25,                 # 适中的预热轮数
        
        # Data parameters - 内存安全
        num_points=512,                   # 适中的点数，避免OOM
        normalize=True,
        augmentation=True,                # 保持数据增强
        cache_data=False,                 # 禁用缓存，节省显存
        num_workers=6,                    # 适中的工作进程
        
        # Optimization - 内存安全 + 动态学习率
        optimizer='adamw',                # 保持AdamW
        scheduler='cosine',               # 余弦退火调度器
        gradient_clip=0.4,                # 适中的梯度裁剪
        
        # Regularization - 平衡正则化
        dropout=0.12,                     # 适中的dropout
        label_smoothing=0.08,             # 适中的标签平滑
        use_class_weights=True,           # 保持类别权重
        
        # Mixed precision - 稳定性优先
        use_amp=False,                    # 禁用混合精度，避免NaN
        compile_model=False,              # 保持编译设置
        
        # Early stopping - 关闭早停
        early_stopping=False,             # 关闭早停
        patience=35,                      # 适中的patience
        min_delta=1e-4,                   # 保持最小改善
        
        # SNN specific
        readout_mode='rate'
    )


def get_dual_4090_1024_points_dynamic_lr_config():
    """双RTX 4090配置 + 1024点 + 动态学习率 - 使用1024点但大幅降低其他配置"""
    return SGWCNConfig(
        # Model architecture - 大幅降低模型复杂度
        hidden_dims=[48, 96, 192],        # 大幅降低隐藏层维度
        num_time_steps=8,                 # 减少时间步数
        k_neighbors=16,                   # 减少邻居数
        chebyshev_order=2,                # 降低Chebyshev阶数
        
        # Graph construction parameters - 保持稳定
        beta=1.0,                         # 保持标准beta
        lambda_param=1.0,                 # 保持标准lambda
        epsilon=1e-6,                     # 保持标准epsilon
        use_faiss=True,                   # 启用FAISS加速
        
        # Spiking neuron parameters - 平衡设置
        tau_mem=15.0,                     # 适中的膜时间常数
        theta_pos=0.5,                    # 适中的阈值
        theta_neg=-0.5,                   # 适中的阈值
        surrogate_grad_beta=1.0,          # 标准代理梯度强度
        
        # Training参数 - 大幅降低批次大小
        batch_size=4,                     # 大幅降低批次大小，双GPU时变成8
        learning_rate=0.0003,             # 提高学习率补偿小批次
        weight_decay=1e-4,                # 标准权重衰减
        num_epochs=500,                   # 增加训练轮数补偿小批次
        warmup_epochs=20,                 # 适中的预热轮数
        
        # Data parameters - 使用1024点
        num_points=1024,                  # 使用1024点
        normalize=True,
        augmentation=True,                # 保持数据增强
        cache_data=False,                 # 禁用缓存，节省显存
        num_workers=4,                    # 减少工作进程
        
        # Optimization - 动态学习率
        optimizer='adamw',                # 保持AdamW
        scheduler='cosine',               # 余弦退火调度器
        gradient_clip=0.5,                # 适中的梯度裁剪
        
        # Regularization - 平衡正则化
        dropout=0.15,                     # 适中的dropout
        label_smoothing=0.1,              # 适中的标签平滑
        use_class_weights=True,           # 保持类别权重
        
        # Mixed precision - 稳定性优先
        use_amp=False,                    # 禁用混合精度，避免NaN
        compile_model=False,              # 保持编译设置
        
        # Early stopping - 关闭早停
        early_stopping=False,             # 关闭早停
        patience=30,                      # 适中的patience
        min_delta=1e-4,                   # 保持最小改善
        
        # SNN specific
        readout_mode='rate'
    )


def test_configs():
    """测试配置"""
    print("🔧 改进配置测试...")
    
    configs = {
        "改进配置": get_improved_config(),
        "高精度配置": get_high_accuracy_config(),
        "平衡配置": get_balanced_config(),
        "内存安全配置": get_memory_safe_config(),
        "多GPU配置": get_multi_gpu_config(),
        "多GPU安全配置": get_multi_gpu_safe_config(),
        "NaN修复多GPU配置": get_nan_fixed_multi_gpu_config(),
        "抗过拟合配置": get_anti_overfitting_config(),
        "强正则化配置": get_strong_regularization_config(),
        "基于65%高精度配置": get_high_accuracy_65_based_config(),
        "超高精度配置": get_ultra_high_accuracy_config(),
        "多GPU高精度配置": get_multi_gpu_high_accuracy_config(),
        "内存优化65%配置": get_memory_optimized_65_based_config(),
        "超内存安全65%配置": get_ultra_memory_safe_65_based_config(),
        "NaN修复70%配置": get_nan_fixed_70_based_config(),
        "超稳定70%配置": get_ultra_stable_70_based_config(),
        "双RTX4090优化配置": get_dual_4090_optimized_config(),
        "双RTX4090高精度配置": get_dual_4090_high_accuracy_config(),
        "双RTX4090优化配置+动态学习率": get_dual_4090_optimized_dynamic_lr_config(),
        "双RTX4090高精度配置+动态学习率": get_dual_4090_high_accuracy_dynamic_lr_config(),
        "双RTX4090内存安全配置+动态学习率": get_dual_4090_memory_safe_dynamic_lr_config(),
        "双RTX4090配置+1024点+动态学习率": get_dual_4090_1024_points_dynamic_lr_config()
    }
    
    for name, config in configs.items():
        print(f"\n{name}:")
        print(f"   - 隐藏层维度: {config.hidden_dims}")
        print(f"   - 时间步数: {config.num_time_steps}")
        print(f"   - 邻居数: {config.k_neighbors}")
        print(f"   - 批次大小: {config.batch_size}")
        print(f"   - 学习率: {config.learning_rate}")
        print(f"   - 阈值: ±{config.theta_pos}")
        print(f"   - 梯度裁剪: {config.gradient_clip}")
        print(f"   - Dropout: {config.dropout}")
        print(f"   - 早停: {'开启' if config.early_stopping else '关闭'}")


if __name__ == "__main__":
    test_configs()
