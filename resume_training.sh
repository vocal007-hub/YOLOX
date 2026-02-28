#!/bin/bash
# YOLOX COCO Training Resume Script
# 解决OOM问题并继续训练

echo "==================================================="
echo "清理GPU资源并恢复训练"
echo "==================================================="

# 1. 杀死残留进程
echo ""
echo "步骤1: 清理残留进程..."
if ps -p 17078 > /dev/null 2>&1; then
    echo "  发现残留进程 17078 (占用1.74GB)，正在终止..."
    kill -9 17078 2>/dev/null || echo "  进程已不存在"
else
    echo "  ✓ 无残留进程"
fi

# 检查其他YOLOX进程
echo "  检查其他YOLOX相关进程..."
ps aux | grep "tools/train.py" | grep -v grep | awk '{print $2}' | while read pid; do
    if [ ! -z "$pid" ]; then
        echo "  终止进程 $pid"
        kill -9 $pid 2>/dev/null
    fi
done

# 2. 清理GPU缓存
echo ""
echo "步骤2: 清理GPU缓存..."
python3 -c "import torch; torch.cuda.empty_cache(); print('  ✓ GPU缓存已清理')"

# 3. 检查checkpoint
echo ""
echo "步骤3: 检查checkpoint状态..."
if [ -f "YOLOX_outputs/yolox_s/latest_ckpt.pth" ]; then
    echo "  ✓ 找到 latest_ckpt.pth"
    ls -lh YOLOX_outputs/yolox_s/latest_ckpt.pth
else
    echo "  ✗ 未找到 latest_ckpt.pth"
    exit 1
fi

# 4. 显示GPU状态
echo ""
echo "步骤4: 当前GPU状态..."
nvidia-smi --query-gpu=index,name,memory.used,memory.free,memory.total --format=csv

# 5. 恢复训练（优化资源配置）
echo ""
echo "==================================================="
echo "开始恢复训练 - 优化配置"
echo "==================================================="
echo "调整:"
echo "  - Batch size: 64 → 32 (每GPU 16 → 8)"
echo "  - 移除 RAM cache (节省内存)"
echo "  - 从 epoch 6 继续"
echo ""
sleep 2

# 方案1: 降低batch size，移除RAM cache（推荐）
python3 tools/train.py \
    -f exps/default/yolox_s.py \
    -d 4 \
    -b 32 \
    --fp16 \
    -c YOLOX_outputs/yolox_s/latest_ckpt.pth \
    --resume \
    -o

# 如果方案1仍然OOM，使用方案2（取消注释）:
# echo "如果仍OOM，尝试更保守的配置..."
# python3 tools/train.py \
#     -f exps/default/yolox_s.py \
#     -d 4 \
#     -b 24 \
#     --fp16 \
#     -c YOLOX_outputs/yolox_s/latest_ckpt.pth \
#     --resume \
#     -o
