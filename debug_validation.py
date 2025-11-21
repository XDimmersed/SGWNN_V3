#!/usr/bin/env python3
"""
调试验证机制 - 检查为什么验证准确率停滞
"""

import sys
import os
import torch
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

def debug_model_outputs():
    """调试模型输出"""
    print("🔍 调试模型输出...")
    
    try:
        from src.models.sgwcn import SGWCNClassifier
        from src.data.dataset import create_dataloaders
        from anti_overfitting_config import get_anti_overfitting_config
    except ImportError as e:
        print(f"❌ 导入失败: {e}")
        return
    
    # 获取配置
    config = get_anti_overfitting_config()
    print(f"📊 使用配置: {config.hidden_dims}, 时间步数: {config.num_time_steps}")
    
    # 创建模型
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
    
    # 创建数据加载器
    try:
        train_loader, val_loader = create_dataloaders(
            data_root=config.data_root,
            batch_size=4,  # 小批次用于调试
            num_points=config.num_points,
            num_workers=0,  # 避免多进程问题
            normalize=config.normalize,
            augmentation=False,  # 关闭数据增强
            cache_data=False
        )
        print("✅ 数据加载器创建成功")
    except Exception as e:
        print(f"❌ 数据加载器创建失败: {e}")
        return
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    
    print(f"🖥️ 使用设备: {device}")
    
    # 测试几个批次
    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(val_loader):
            if batch_idx >= 3:  # 只测试前3个批次
                break
                
            data, target = data.to(device), target.to(device)
            print(f"\n📦 批次 {batch_idx + 1}:")
            print(f"   输入形状: {data.shape}")
            print(f"   标签形状: {target.shape}")
            print(f"   标签值: {target.cpu().numpy()}")
            
            try:
                # 前向传播
                output = model(data)
                print(f"   输出形状: {output.shape}")
                print(f"   输出范围: [{output.min().item():.4f}, {output.max().item():.4f}]")
                print(f"   输出均值: {output.mean().item():.4f}")
                print(f"   输出标准差: {output.std().item():.4f}")
                
                # 检查输出是否包含NaN或Inf
                if torch.isnan(output).any():
                    print("   ⚠️ 输出包含NaN!")
                if torch.isinf(output).any():
                    print("   ⚠️ 输出包含Inf!")
                
                # 计算预测
                pred = output.argmax(dim=1)
                print(f"   预测值: {pred.cpu().numpy()}")
                
                # 计算准确率
                correct = pred.eq(target).sum().item()
                total = target.size(0)
                accuracy = 100.0 * correct / total
                print(f"   正确预测: {correct}/{total}")
                print(f"   准确率: {accuracy:.2f}%")
                
            # 检查预测分布
            unique_preds, pred_counts = torch.unique(pred, return_counts=True)
            print(f"   预测分布: {dict(zip(unique_preds.cpu().detach().numpy(), pred_counts.cpu().detach().numpy()))}")
            
            # 检查标签分布
            unique_targets, target_counts = torch.unique(target, return_counts=True)
            print(f"   标签分布: {dict(zip(unique_targets.cpu().detach().numpy(), target_counts.cpu().detach().numpy()))}")
            
            # 检查logits的分布
            logits_softmax = torch.softmax(output, dim=1)
            max_probs = logits_softmax.max(dim=1)[0]
            print(f"   最大概率: {max_probs.cpu().detach().numpy()}")
            print(f"   平均最大概率: {max_probs.mean().item():.4f}")
                
            except Exception as e:
                print(f"   ❌ 前向传播失败: {e}")
                import traceback
                traceback.print_exc()

def debug_spike_encoding():
    """调试脉冲编码"""
    print("\n🔍 调试脉冲编码...")
    
    try:
        from src.utils.spike_utils import poisson_encoding
    except ImportError as e:
        print(f"❌ 导入spike_utils失败: {e}")
        return
    
    # 创建测试数据
    B, N, F = 2, 1024, 64
    T = 3  # 使用反过拟合配置的时间步数
    
    # 测试不同的输入范围
    test_inputs = [
        torch.randn(B, N, F),  # 标准正态分布
        torch.randn(B, N, F) * 0.1,  # 小值
        torch.randn(B, N, F) * 10,   # 大值
        torch.ones(B, N, F),   # 全1
        torch.zeros(B, N, F),  # 全0
    ]
    
    for i, x in enumerate(test_inputs):
        print(f"\n测试输入 {i+1}:")
        print(f"   输入形状: {x.shape}")
        print(f"   输入范围: [{x.min().item():.4f}, {x.max().item():.4f}]")
        print(f"   输入均值: {x.mean().item():.4f}")
        
        try:
            spike_trains = poisson_encoding(x, T)
            print(f"   脉冲形状: {spike_trains.shape}")
            print(f"   脉冲范围: [{spike_trains.min().item():.4f}, {spike_trains.max().item():.4f}]")
            print(f"   脉冲均值: {spike_trains.mean().item():.4f}")
            print(f"   脉冲总数: {spike_trains.sum().item()}")
            print(f"   脉冲率: {spike_trains.mean().item():.4f}")
        except Exception as e:
            print(f"   ❌ 脉冲编码失败: {e}")

def debug_readout():
    """调试读取层"""
    print("\n🔍 调试读取层...")
    
    try:
        from src.models.spiking_neurons import SpikingReadout
    except ImportError as e:
        print(f"❌ 导入SpikingReadout失败: {e}")
        return
    
    # 创建测试数据
    B, T, N, F = 2, 3, 1024, 96  # 使用反过拟合配置的维度
    num_classes = 40
    
    # 测试不同的脉冲模式
    test_spikes = [
        torch.zeros(B, T, N, F),  # 无脉冲
        torch.ones(B, T, N, F),   # 全脉冲
        torch.rand(B, T, N, F) < 0.1,  # 10%脉冲率
        torch.rand(B, T, N, F) < 0.5,  # 50%脉冲率
    ]
    
    for i, spike_trains in enumerate(test_spikes):
        spike_trains = spike_trains.float()
        print(f"\n测试脉冲模式 {i+1}:")
        print(f"   脉冲形状: {spike_trains.shape}")
        print(f"   脉冲率: {spike_trains.mean().item():.4f}")
        
        try:
            readout = SpikingReadout(
                input_dim=F,
                output_dim=num_classes,
                readout_mode='rate',
                dropout=0.8
            )
            
            output = readout(spike_trains)
            print(f"   输出形状: {output.shape}")
            print(f"   输出范围: [{output.min().item():.4f}, {output.max().item():.4f}]")
            print(f"   输出均值: {output.mean().item():.4f}")
            print(f"   输出标准差: {output.std().item():.4f}")
            
            # 检查softmax概率
            probs = torch.softmax(output, dim=1)
            max_probs = probs.max(dim=1)[0]
            print(f"   最大概率: {max_probs.cpu().detach().numpy()}")
            print(f"   平均最大概率: {max_probs.mean().item():.4f}")
            
        except Exception as e:
            print(f"   ❌ 读取层失败: {e}")

def main():
    """主函数"""
    print("🔧 验证机制调试工具")
    print("=" * 50)
    
    # 调试脉冲编码
    debug_spike_encoding()
    
    # 调试读取层
    debug_readout()
    
    # 调试完整模型
    debug_model_outputs()
    
    print("\n" + "=" * 50)
    print("🎯 调试完成")

if __name__ == "__main__":
    main()
