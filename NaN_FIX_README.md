# SGWCN NaN Loss Fix

## 问题分析

您的训练在第3个epoch开始出现NaN损失，这是典型的梯度爆炸和数值不稳定问题。主要原因包括：

1. **阈值设置过高**: `theta_pos=1.0, theta_neg=-1.0` 对于点云数据来说太高
2. **梯度裁剪不够严格**: `gradient_clip=1.0` 可能不够
3. **膜时间常数不合适**: `tau_mem=20.0` 可能导致数值不稳定
4. **学习率过高**: `learning_rate=0.001` 对于SNN可能太高

## 修复方案

### 1. 新增配置预设 (`configs/sgwcn_config.py`)

在原始的 `ConfigPresets` 类中新增了 `nan_fixed()` 配置：

- **更低的阈值**: `theta_pos=0.3, theta_neg=-0.3`
- **更严格梯度裁剪**: `gradient_clip=0.1`
- **更快的膜时间常数**: `tau_mem=10.0`
- **更低的学习率**: `learning_rate=0.0003`
- **更小的模型**: `hidden_dims=[32, 64, 128]`
- **禁用混合精度**: `use_amp=False` (提高稳定性)

### 2. 数值稳定性修复

#### `src/utils/spike_utils.py`
- 添加NaN检测和处理
- 限制膜电位范围: `[-20.0, 20.0]`
- 限制梯度范围: `[-1.0, 1.0]`
- 改进代理梯度计算

#### `src/models/spiking_neurons.py`
- 限制输入电流范围: `[-5.0, 5.0]`
- 限制膜电位范围: `[-20.0, 20.0]`

### 3. 增强的训练脚本 (`train_sgwcn_fixed.py`)

- 实时NaN检测和报告
- 梯度范数监控
- 详细的错误日志
- 自动NaN处理

## 使用方法

### 1. 测试修复是否有效

```bash
cd SGWNN_V2
python test_nan_fix.py
```

### 2. 使用修复后的配置训练

#### 使用统一入口点 (推荐)
```bash
# 使用NaN修复配置
python run_sgwcn.py train --config nan_fixed

# 调试模式 (快速测试)
python run_sgwcn.py train --config fast_debug

# 自定义参数
python run_sgwcn.py train --config nan_fixed --batch_size 4 --learning_rate 0.0001 --num_epochs 50
```

#### 直接使用训练脚本
```bash
# 使用NaN修复配置
python train_sgwcn.py --config nan_fixed

# 调试模式 (快速测试)
python train_sgwcn.py --config fast_debug
```

### 3. 监控训练过程

#### 简洁版本输出示例
```
🚀 Starting SGWCN training
📊 Config: 200 epochs, batch_size=8, lr=0.0003
🎯 Device: cuda
🔧 Model: [32, 64, 128] hidden dims, 8 time steps
------------------------------------------------------------
📈 Model parameters: 1,234,567
📦 Train batches: 1230, Test batches: 309
------------------------------------------------------------
Epoch   1/200 | Train: 3.2564 (14.1%) | Val: 3.1640 (13.7%) | LR: 0.000300
🎉 New best validation accuracy: 13.70%
Epoch   2/200 | Train: 2.9587 (22.2%) | Val: 3.1636 (13.7%) | LR: 0.000299
Epoch   3/200 | Train: 2.8456 (28.5%) | Val: 2.9876 (18.3%) | LR: 0.000298
🎉 New best validation accuracy: 18.30%
```

#### 详细版本输出
- 每个batch的损失和准确率
- 梯度范数
- NaN检测计数
- 学习率变化

## 关键修复参数对比

| 参数 | 原始值 | 修复值 | 说明 |
|------|--------|--------|------|
| `theta_pos` | 1.0 | 0.3 | 降低正阈值 |
| `theta_neg` | -1.0 | -0.3 | 降低负阈值 |
| `tau_mem` | 20.0 | 10.0 | 更快的膜时间常数 |
| `learning_rate` | 0.001 | 0.0003 | 降低学习率 |
| `gradient_clip` | 1.0 | 0.1 | 更严格梯度裁剪 |
| `batch_size` | 32 | 8 | 减小批次大小 |
| `hidden_dims` | [64,128,256] | [32,64,128] | 减小模型尺寸 |

## 预期结果

修复后，您应该看到：
1. 训练损失正常下降，不再出现NaN
2. 验证准确率逐步提升
3. 梯度范数保持在合理范围内
4. 没有NaN检测警告

## 如果仍有问题

如果修复后仍有NaN问题，请尝试：

1. **进一步降低学习率**: `--learning_rate 0.0001`
2. **使用更小的批次**: `--batch_size 4`
3. **使用调试配置**: `--config debug`
4. **检查数据**: 确保输入数据没有异常值

## 文件说明

- `configs/sgwcn_config.py`: 原始配置文件，新增了 `nan_fixed` 配置预设
- `train_sgwcn.py`: 原始训练脚本，支持 `nan_fixed` 配置
- `run_sgwcn.py`: 统一入口点，支持所有配置预设
- `test_nan_fix.py`: 修复验证测试脚本
- `src/utils/spike_utils.py`: 修复后的spike工具函数
- `src/models/spiking_neurons.py`: 修复后的神经元模型

## 推荐使用方式

**使用统一入口点 (推荐)：**
```bash
python run_sgwcn.py train --config nan_fixed
```

**直接使用训练脚本：**
```bash
python train_sgwcn.py --config nan_fixed
```

**检查环境：**
```bash
python run_sgwcn.py check
```

**快速测试：**
```bash
python run_sgwcn.py test
```
