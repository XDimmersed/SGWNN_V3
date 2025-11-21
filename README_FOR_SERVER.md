# SGWNN_V3 服务器部署说明

## 📦 文件说明

本文件夹包含SGWNN_V3项目的所有代码和配置文件，已排除：
- `data/` 目录（数据集，需要在服务器上单独准备）
- `try.tar.gz` 文件（环境打包文件）

## 📁 目录结构

```
SGWNN_V3_for_server/
├── src/                    # 源代码
│   ├── models/            # 模型定义
│   ├── train/             # 训练器
│   ├── data/              # 数据处理
│   └── utils/             # 工具函数
├── configs/               # 配置文件
├── checkpoints/           # 模型检查点（可选）
├── logs/                  # 训练日志（可选）
├── *.py                   # 训练和评估脚本
├── *.md                   # 文档文件
└── *.sh                   # Shell脚本
```

## 🚀 快速开始

### 1. 环境准备

```bash
# 创建conda环境（如果使用environment.yml）
conda env create -f environment.yml

# 或手动安装依赖
pip install torch torch-geometric h5py numpy matplotlib scikit-learn
```

### 2. 数据准备

确保ModelNet40数据集在 `data/modelnet40_ply_hdf5_2048/` 目录下：
- `train_files.txt`
- `test_files.txt`
- `shape_names.txt`
- HDF5数据文件

### 3. 开始训练

```bash
# 使用统一入口
python run_sgwcn.py train --config nan_fixed

# 或使用多GPU训练
python train_multi_gpu.py --config dual_4090_optimized_dynamic_lr

# 或使用改进配置
python train_improved.py --config improved
```

## 📋 主要脚本

- `run_sgwcn.py` - 统一入口脚本（推荐）
- `train_sgwcn.py` - 基础训练脚本
- `train_multi_gpu.py` - 多GPU训练脚本
- `train_improved.py` - 改进训练脚本
- `evaluate_sgwcn.py` - 模型评估脚本
- `quick_start.py` - 快速测试脚本

## ⚙️ 配置说明

详细配置说明请参考：
- `TRAINING_CONFIG_GUIDE.md` - 训练配置指南
- `DYNAMIC_LR_USAGE.md` - 动态学习率使用指南
- `TRAINING_RESULTS_SUMMARY.md` - 训练结果总结

## 📊 当前最佳配置

- **最佳准确率**: 55.19%
- **配置**: `[48,96,192]`, batch=8, lr=0.0003
- **检查点**: `checkpoints/best.pth`

## 💡 推荐配置

1. **稳定训练**: `nan_fixed` 或 `dual_4090_optimized`
2. **高精度**: `dual_4090_high_accuracy_dynamic_lr`
3. **内存安全**: `dual_4090_memory_safe_dynamic_lr`

## 📝 注意事项

1. 确保服务器上有足够的GPU显存（建议24GB+）
2. 数据路径需要正确配置
3. 建议使用screen或tmux管理长时间训练
4. 定期检查checkpoints目录，确保模型已保存

## 🔗 相关文档

- `SGWNN_V3_问题分析与解决方案.md` - 问题分析
- `NaN_FIX_README.md` - NaN修复说明
- `TRAINING_RESULTS_SUMMARY.md` - 训练结果总结

---
生成时间: 2025-11-21
