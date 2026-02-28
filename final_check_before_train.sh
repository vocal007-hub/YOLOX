#!/bin/bash
# 训练前最终配置检查

echo "========================================="
echo "YOLOX-KITTI 训练配置最终检查"
echo "========================================="
echo ""

PROJECT_DIR=~/autodl-tmp/apollo-model-yolox
CONFIG_FILE="$PROJECT_DIR/exps/example/yolox_voc/yolox_voc_s.py"
VOC_CLASSES_FILE="$PROJECT_DIR/yolox/data/datasets/voc_classes.py"

# 1. 检查环境变量
echo "=== 1. 环境变量检查 ==="
if [ -z "$YOLOX_DATADIR" ]; then
    echo "❌ YOLOX_DATADIR 未设置"
    echo "   请运行: export YOLOX_DATADIR=~/autodl-tmp/apollo-model-yolox/datasets"
else
    echo "✓ YOLOX_DATADIR = $YOLOX_DATADIR"
    if [ -d "$YOLOX_DATADIR/KITTI" ]; then
        echo "✓ KITTI 目录存在"
    else
        echo "❌ KITTI 目录不存在: $YOLOX_DATADIR/KITTI"
    fi
fi
echo ""

# 2. 检查类别数量配置
echo "=== 2. 类别数量配置 ==="
NUM_CLASSES=$(grep "self.num_classes" $CONFIG_FILE | grep -v "#" | grep -o "[0-9]\+" | head -1)
echo "配置文件 num_classes: $NUM_CLASSES"
if [ "$NUM_CLASSES" = "6" ]; then
    echo "✓ 类别数量正确（6个KITTI类别）"
else
    echo "❌ 类别数量错误，应该是6"
fi
echo ""

# 3. 检查数据目录配置
echo "=== 3. 数据目录配置 ==="
echo "训练集数据目录:"
grep -A 2 "def get_dataset" $CONFIG_FILE | grep "data_dir" | head -1
TRAIN_DIR=$(grep -A 2 "def get_dataset" $CONFIG_FILE | grep "data_dir" | grep -o '"[^"]*"' | tail -1 | tr -d '"')
if [ "$TRAIN_DIR" = "KITTI" ]; then
    echo "✓ 训练集使用KITTI目录"
else
    echo "❌ 训练集目录不是KITTI，当前是: $TRAIN_DIR"
fi
echo ""

echo "评估集数据目录:"
grep -A 2 "def get_eval_dataset" $CONFIG_FILE | grep "data_dir" | head -1
EVAL_DIR=$(grep -A 2 "def get_eval_dataset" $CONFIG_FILE | grep "data_dir" | grep -o '"[^"]*"' | tail -1 | tr -d '"')
if [ "$EVAL_DIR" = "KITTI" ]; then
    echo "✓ 评估集使用KITTI目录"
else
    echo "❌ 评估集目录不是KITTI，当前是: $EVAL_DIR"
fi
echo ""

# 4. 检查评估数据集选择
echo "=== 4. 评估数据集选择 ==="
EVAL_SET=$(grep -A 2 "def get_eval_dataset" $CONFIG_FILE | grep "image_sets" | grep -o "test\|val\|train")
echo "当前使用: $EVAL_SET"
if [ "$EVAL_SET" = "val" ]; then
    echo "✓ 使用val.txt（748张，推荐）"
elif [ "$EVAL_SET" = "test" ]; then
    echo "⚠️  使用test.txt（375张，较少）"
    echo "   建议改为val.txt以获得更可靠的评估"
fi
echo ""

# 5. 检查VOC_CLASSES配置
echo "=== 5. VOC_CLASSES 类别定义 ==="
echo "当前定义的类别:"
grep -A 10 "VOC_CLASSES = (" $VOC_CLASSES_FILE | grep '"' | grep -v "^#" | sed 's/.*"\(.*\)".*/\1/' | nl
CLASSES_COUNT=$(grep -A 10 "VOC_CLASSES = (" $VOC_CLASSES_FILE | grep '"' | grep -v "^#" | wc -l)
echo ""
echo "类别总数: $CLASSES_COUNT"
if [ "$CLASSES_COUNT" = "6" ]; then
    echo "✓ 类别数量正确"
else
    echo "❌ 类别数量错误，应该是6"
fi
echo ""

# 6. 检查数据集实际类别
echo "=== 6. 数据集实际类别对比 ==="
echo "数据集中的实际类别:"
cd $YOLOX_DATADIR/KITTI/annotations
grep -h '<name>' *.xml 2>/dev/null | sed 's/.*<name>\(.*\)<\/name>.*/\1/' | sort -u | nl
echo ""

# 7. 检查GPU状态
echo "=== 7. GPU 状态 ==="
nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv,noheader
echo ""

# 8. 生成训练命令
echo "=== 8. 推荐训练命令 ==="
echo ""
echo "# 单卡训练（推荐）"
echo "python tools/train.py \\"
echo "  -f exps/example/yolox_voc/yolox_voc_s.py \\"
echo "  -d 1 \\"
echo "  -b 16 \\"
echo "  --fp16"
echo ""
echo "# 如果需要从检查点恢复训练"
echo "python tools/train.py \\"
echo "  -f exps/example/yolox_voc/yolox_voc_s.py \\"
echo "  -d 1 \\"
echo "  -b 16 \\"
echo "  --fp16 \\"
echo "  --resume \\"
echo "  -c YOLOX_outputs/yolox_voc_s/latest_ckpt.pth"
echo ""

# 9. 总结
echo "========================================="
echo "配置检查总结"
echo "========================================="
echo ""

ISSUES=0

if [ "$NUM_CLASSES" != "6" ]; then
    echo "❌ 需要修改 num_classes = 6"
    ISSUES=$((ISSUES+1))
fi

if [ "$TRAIN_DIR" != "KITTI" ]; then
    echo "❌ 需要修改训练集data_dir为KITTI"
    ISSUES=$((ISSUES+1))
fi

if [ "$EVAL_DIR" != "KITTI" ]; then
    echo "❌ 需要修改评估集data_dir为KITTI"
    ISSUES=$((ISSUES+1))
fi

if [ "$EVAL_SET" = "test" ]; then
    echo "⚠️  建议修改评估集从test改为val"
fi

if [ "$CLASSES_COUNT" != "6" ]; then
    echo "❌ 需要修改VOC_CLASSES为6个KITTI类别"
    ISSUES=$((ISSUES+1))
fi

if [ -z "$YOLOX_DATADIR" ]; then
    echo "❌ 需要设置环境变量 YOLOX_DATADIR"
    ISSUES=$((ISSUES+1))
fi

echo ""
if [ $ISSUES -eq 0 ]; then
    echo "✅ 所有必需配置都已正确！"
    echo "✅ 可以开始训练了！"
else
    echo "❌ 发现 $ISSUES 个配置问题，请先修复后再开始训练"
fi

echo ""
echo "========================================="