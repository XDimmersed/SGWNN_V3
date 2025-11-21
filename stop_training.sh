#!/bin/bash

echo "🛑 正在终止训练进程..."

# 查找训练进程
TRAIN_PID=$(ps aux | grep "train_multi_gpu.py" | grep -v grep | awk '{print $2}')

if [ -z "$TRAIN_PID" ]; then
    echo "❌ 未找到训练进程"
    exit 1
fi

echo "📋 找到训练进程: $TRAIN_PID"

# 优雅终止
echo "🔄 尝试优雅终止..."
kill $TRAIN_PID

# 等待5秒
sleep 5

# 检查是否还在运行
if ps -p $TRAIN_PID > /dev/null; then
    echo "⚠️ 优雅终止失败，强制终止..."
    kill -9 $TRAIN_PID
    sleep 2
fi

# 最终检查
if ps -p $TRAIN_PID > /dev/null; then
    echo "❌ 终止失败"
else
    echo "✅ 训练进程已终止"
fi

# 清理GPU内存
echo "🧹 清理GPU内存..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --gpu-reset
fi

# 清理Python进程
echo "🧹 清理残留Python进程..."
pkill -f "python.*train"

echo "🎉 训练终止完成"



