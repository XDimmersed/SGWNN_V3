# 动态学习率使用指南

## 🎯 功能概述

在维持当前结构的基础上，新增了动态学习率选择功能，支持多种学习率调度策略，可以灵活调整训练过程中的学习率变化。

## 📋 新增配置

### 1. 双RTX4090优化配置+动态学习率
- **配置名称**: `dual_4090_optimized_dynamic_lr`
- **特点**: 基于57.5%配置优化，支持动态学习率调整
- **适用场景**: 追求65%+精度，需要灵活学习率控制

### 2. 双RTX4090高精度配置+动态学习率
- **配置名称**: `dual_4090_high_accuracy_dynamic_lr`
- **特点**: 大模型配置，支持动态学习率调整
- **适用场景**: 追求70%+精度，需要精细学习率控制

### 3. 双RTX4090内存安全配置+动态学习率
- **配置名称**: `dual_4090_memory_safe_dynamic_lr`
- **特点**: 内存安全的大模型配置，避免OOM，支持动态学习率调整
- **适用场景**: 避免显存不足，同时追求高精度

### 4. 双RTX4090配置+1024点+动态学习率
- **配置名称**: `dual_4090_1024_points_dynamic_lr`
- **特点**: 使用1024点但大幅降低其他配置，支持动态学习率调整
- **适用场景**: 需要1024点数据质量，同时避免显存不足

## 🚀 使用方法

### 基本使用
```bash
# 多GPU训练 - 使用动态学习率配置
python train_multi_gpu.py --config dual_4090_optimized_dynamic_lr

# 单GPU训练 - 使用动态学习率配置
python train_improved.py --config dual_4090_optimized_dynamic_lr
```

### 动态学习率参数覆盖

#### 1. 调度器选择
```bash
# 使用余弦退火调度器（默认）
python train_multi_gpu.py --config dual_4090_optimized_dynamic_lr --scheduler cosine

# 使用步长调度器
python train_multi_gpu.py --config dual_4090_optimized_dynamic_lr --scheduler step --step_size 50 --gamma 0.1

# 使用指数衰减调度器
python train_multi_gpu.py --config dual_4090_optimized_dynamic_lr --scheduler exponential --gamma 0.95

# 使用平台调度器
python train_multi_gpu.py --config dual_4090_optimized_dynamic_lr --scheduler plateau

# 禁用学习率调度
python train_multi_gpu.py --config dual_4090_optimized_dynamic_lr --scheduler none
```

#### 2. 学习率调整
```bash
# 调整初始学习率
python train_multi_gpu.py --config dual_4090_optimized_dynamic_lr --learning_rate 0.0005

# 组合调整
python train_multi_gpu.py --config dual_4090_optimized_dynamic_lr \
    --learning_rate 0.0005 \
    --scheduler step \
    --step_size 30 \
    --gamma 0.8
```

## 📊 配置对比

| 配置 | 隐藏层维度 | 时间步数 | 批次大小 | 学习率 | 调度器 | 点数 | 缓存 |
|------|-----------|---------|---------|--------|--------|------|------|
| **双RTX4090优化配置** | [64,128,256] | 12 | 16→32 | 0.0002 | cosine | 1024 | True |
| **双RTX4090优化配置+动态学习率** | [64,128,256] | 12 | 16→32 | 0.0003 | cosine | 1024 | True |
| **双RTX4090高精度配置** | [96,192,384] | 15 | 20→40 | 0.00015 | cosine | 1024 | True |
| **双RTX4090高精度配置+动态学习率** | [96,192,384] | 15 | 20→40 | 0.0002 | cosine | 1024 | True |
| **双RTX4090内存安全配置+动态学习率** | [80,160,320] | 12 | 12→24 | 0.00025 | cosine | 512 | False |
| **双RTX4090配置+1024点+动态学习率** | [48,96,192] | 8 | 4→8 | 0.0003 | cosine | 1024 | False |

## 🎛️ 支持的调度器

### 1. Cosine (余弦退火) - 推荐
- **特点**: 平滑的学习率衰减，适合长期训练
- **适用**: 大多数场景，特别是追求高精度时
- **参数**: 无需额外参数

### 2. Step (步长调度)
- **特点**: 在指定步长后按比例降低学习率
- **适用**: 需要阶段性调整学习率的场景
- **参数**: `--step_size` (步长), `--gamma` (衰减因子)

### 3. Exponential (指数衰减)
- **特点**: 每个epoch按指数衰减学习率
- **适用**: 需要快速收敛的场景
- **参数**: `--gamma` (衰减因子)

### 4. Plateau (平台调度)
- **特点**: 当验证指标不再改善时降低学习率
- **适用**: 验证指标波动较大的场景
- **参数**: 自动调整

### 5. None (无调度)
- **特点**: 保持固定学习率
- **适用**: 调试或特殊训练策略
- **参数**: 无需参数

## 💡 使用建议

### 1. 精度提升策略
```bash
# 从57.5%提升到65%+
python train_multi_gpu.py --config dual_4090_optimized_dynamic_lr \
    --learning_rate 0.0004 \
    --scheduler cosine
```

### 2. 高精度追求
```bash
# 追求70%+精度
python train_multi_gpu.py --config dual_4090_high_accuracy_dynamic_lr \
    --learning_rate 0.0003 \
    --scheduler step \
    --step_size 40 \
    --gamma 0.9
```

### 3. 快速收敛
```bash
# 快速收敛策略
python train_multi_gpu.py --config dual_4090_optimized_dynamic_lr \
    --learning_rate 0.0005 \
    --scheduler exponential \
    --gamma 0.95
```

### 4. 稳定训练
```bash
# 稳定训练策略
python train_multi_gpu.py --config dual_4090_optimized_dynamic_lr \
    --learning_rate 0.0002 \
    --scheduler plateau
```

### 5. 避免显存不足
```bash
# 内存安全配置，避免OOM
python train_multi_gpu.py --config dual_4090_memory_safe_dynamic_lr \
    --learning_rate 0.0003 \
    --scheduler cosine
```

### 6. 使用1024点但避免显存不足
```bash
# 1024点配置，大幅降低其他参数
python train_multi_gpu.py --config dual_4090_1024_points_dynamic_lr \
    --learning_rate 0.0004 \
    --scheduler cosine
```

## 🔧 技术特点

1. **向后兼容**: 完全兼容现有配置和训练流程
2. **灵活覆盖**: 支持命令行参数动态覆盖配置
3. **多调度器**: 支持5种不同的学习率调度策略
4. **显存优化**: 充分利用双RTX 4090显存
5. **NaN防护**: 禁用混合精度，适中梯度裁剪
6. **精度提升**: 基于57.5%配置优化，预期达到65-70%

## 📈 预期效果

- **显存利用**: 双卡满载，充分利用48GB显存
- **NaN风险**: 大幅降低，通过禁用混合精度和适中梯度裁剪
- **精度提升**: 预期从57.5%提升到65-70%
- **训练灵活性**: 支持多种学习率调度策略，适应不同训练需求
