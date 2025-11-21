#!/usr/bin/env python3
"""
测试回退后的dataset.py与修改后的代码的兼容性
"""

import sys
import os
from pathlib import Path

# 添加当前目录到路径
sys.path.append(str(Path(__file__).parent))

def test_imports():
    """测试所有必要的导入"""
    print("🔍 测试导入兼容性...")
    
    try:
        from configs.sgwcn_config import ConfigPresets
        print("✅ ConfigPresets 导入成功")
    except Exception as e:
        print(f"❌ ConfigPresets 导入失败: {e}")
        return False
    
    try:
        from src.data.dataset import create_dataloaders, ModelNet40Dataset
        print("✅ dataset 模块导入成功")
    except Exception as e:
        print(f"❌ dataset 模块导入失败: {e}")
        return False
    
    try:
        from src.models.sgwcn import SGWCNClassifier
        print("✅ SGWCNClassifier 导入成功")
    except Exception as e:
        print(f"❌ SGWCNClassifier 导入失败: {e}")
        return False
    
    try:
        from src.train.trainer import SGWCNTrainer
        print("✅ SGWCNTrainer 导入成功")
    except Exception as e:
        print(f"❌ SGWCNTrainer 导入失败: {e}")
        return False
    
    return True

def test_configs():
    """测试配置兼容性"""
    print("\n🔧 测试配置兼容性...")
    
    try:
        from configs.sgwcn_config import ConfigPresets
        
        # 测试所有配置
        configs_to_test = [
            'default',
            'fast_debug', 
            'high_performance',
            'energy_efficient',
            'rtx4090_optimized',
            'rtx4090_safe',
            'nan_fixed',
            'anti_overfitting'
        ]
        
        for config_name in configs_to_test:
            if config_name == 'default':
                config = ConfigPresets.default()
            elif config_name == 'fast_debug':
                config = ConfigPresets.fast_debug()
            elif config_name == 'high_performance':
                config = ConfigPresets.high_performance()
            elif config_name == 'energy_efficient':
                config = ConfigPresets.energy_efficient()
            elif config_name == 'rtx4090_optimized':
                config = ConfigPresets.rtx4090_optimized()
            elif config_name == 'rtx4090_safe':
                config = ConfigPresets.rtx4090_safe()
            elif config_name == 'nan_fixed':
                config = ConfigPresets.nan_fixed()
            elif config_name == 'anti_overfitting':
                config = ConfigPresets.anti_overfitting()
            
            print(f"✅ {config_name} 配置创建成功")
            print(f"   - 隐藏层: {config.hidden_dims}")
            print(f"   - 学习率: {config.learning_rate}")
            print(f"   - Dropout: {config.dropout}")
        
        return True
        
    except Exception as e:
        print(f"❌ 配置测试失败: {e}")
        return False

def test_model_creation():
    """测试模型创建"""
    print("\n🧠 测试模型创建...")
    
    try:
        from configs.sgwcn_config import ConfigPresets
        from src.models.sgwcn import SGWCNClassifier
        
        # 使用反过拟合配置创建模型
        config = ConfigPresets.anti_overfitting()
        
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
        
        # 计算参数数量
        total_params = sum(p.numel() for p in model.parameters())
        print(f"✅ 模型创建成功")
        print(f"   - 总参数: {total_params:,}")
        print(f"   - 模型大小: {total_params * 4 / 1024 / 1024:.2f} MB")
        
        return True
        
    except Exception as e:
        print(f"❌ 模型创建失败: {e}")
        return False

def test_trainer_creation():
    """测试训练器创建（不实际训练）"""
    print("\n🏋️ 测试训练器创建...")
    
    try:
        from configs.sgwcn_config import ConfigPresets
        from src.models.sgwcn import SGWCNClassifier
        from src.train.trainer import SGWCNTrainer
        
        # 使用反过拟合配置
        config = ConfigPresets.anti_overfitting()
        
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
        
        # 创建虚拟的数据加载器（不实际加载数据）
        class DummyDataLoader:
            def __init__(self):
                pass
            def __len__(self):
                return 10
        
        train_loader = DummyDataLoader()
        val_loader = DummyDataLoader()
        
        # 创建训练器
        trainer = SGWCNTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=config.to_dict(),
            device='cpu'  # 使用CPU避免GPU问题
        )
        
        print("✅ 训练器创建成功")
        print(f"   - 早停耐心: {trainer.early_stopping_patience}")
        print(f"   - 最小改进: {trainer.early_stopping_min_delta}")
        
        return True
        
    except Exception as e:
        print(f"❌ 训练器创建失败: {e}")
        return False

def main():
    """主测试函数"""
    print("🧪 兼容性测试开始")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_configs,
        test_model_creation,
        test_trainer_creation
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        print()
    
    print("=" * 50)
    print(f"📊 测试结果: {passed}/{total} 通过")
    
    if passed == total:
        print("🎉 所有测试通过！代码兼容性良好。")
        print("\n💡 现在您可以使用以下命令:")
        print("   python train_sgwcn.py --config anti_overfitting")
        print("   python test_anti_overfitting.py")
    else:
        print("❌ 部分测试失败，请检查错误信息。")
    
    return passed == total

if __name__ == "__main__":
    main()
