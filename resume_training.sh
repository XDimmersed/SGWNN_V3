#!/bin/bash

echo "🔄 启动断点续训..."

# 检查检查点文件
if [ ! -f "checkpoints/latest.pth" ]; then
    echo "❌ 未找到检查点文件 checkpoints/latest.pth"
    exit 1
fi

echo "✅ 找到检查点文件: checkpoints/latest.pth"

# 创建新的screen会话
SCREEN_NAME="sgwnn_resume_$(date +%H%M%S)"
echo "📺 创建screen会话: $SCREEN_NAME"

# 在screen中启动断点续训
screen -dmS $SCREEN_NAME bash -c "
    echo '🚀 启动断点续训...'
    echo '配置: nan_fixed_70_based'
    echo '检查点: checkpoints/latest.pth'
    echo '时间: $(date)'
    echo '================================'
    
    # 激活conda环境
    source ~/miniconda3/etc/profile.d/conda.sh
    conda activate dingjl_sgwnn
    
    # 启动训练
    python train_multi_gpu.py --config nan_fixed_70_based --resume checkpoints/latest.pth
    
    echo '训练完成，按任意键退出...'
    read -n 1
"

echo "✅ Screen会话已创建: $SCREEN_NAME"
echo "📋 查看会话: screen -ls"
echo "🔗 连接会话: screen -r $SCREEN_NAME"
echo "📊 监控训练: ./monitor_training.sh"



