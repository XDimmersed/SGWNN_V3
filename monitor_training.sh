#!/bin/bash
clear
echo "=========================================="
echo "    SGWCN 训练监控界面"
echo "=========================================="
echo "当前时间: $(date)"
echo ""

# 检查训练进程
if ps -p 3472530 > /dev/null 2>&1; then
    echo "✅ 训练状态: 正在运行"
    echo "🕐 运行时间: $(ps -o etime= -p 3472530)"
    echo "📊 进程ID: 3472530"
else
    echo "❌ 训练状态: 未运行"
fi

echo ""
echo "=== GPU 使用情况 ==="
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits | while IFS=',' read -r idx name util mem_used mem_total temp; do
    mem_percent=$((mem_used * 100 / mem_total))
    echo "GPU $idx: $util% 使用率, ${mem_used}MB/${mem_total}MB (${mem_percent}%), ${temp}°C"
done

echo ""
echo "=== 检查点状态 ==="
if [ -f "checkpoints/best.pth" ]; then
    echo "✅ 最佳模型: $(ls -lh checkpoints/best.pth | awk '{print $5, $6, $7, $8}')"
fi
if [ -f "checkpoints/latest.pth" ]; then
    echo "✅ 最新模型: $(ls -lh checkpoints/latest.pth | awk '{print $5, $6, $7, $8}')"
fi

echo ""
echo "=== 训练曲线 ==="
if [ -f "checkpoints/training_curves.png" ]; then
    echo "✅ 训练曲线: $(ls -lh checkpoints/training_curves.png | awk '{print $5, $6, $7, $8}')"
fi

echo ""
echo "=========================================="
echo "按 Ctrl+C 退出监控"
echo "=========================================="
