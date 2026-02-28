#!/bin/bash
# 训练配置和数据集检查脚本

echo "========================================="
echo "YOLOX-KITTI 训练配置检查"
echo "========================================="
echo ""

KITTI_DIR=~/autodl-tmp/apollo-model-yolox/datasets/KITTI
PROJECT_DIR=~/autodl-tmp/apollo-model-yolox

# 1. 检查数据集类别
echo "=== 1. 数据集类别统计 ==="
cd $KITTI_DIR/annotations
echo "标注文件总数: $(ls *.xml 2>/dev/null | wc -l)"
echo ""
echo "各类别数量统计:"
grep -h '<name>' *.xml 2>/dev/null | sed 's/.*<name>\(.*\)<\/name>.*/\1/' | sort | uniq -c | sort -nr
echo ""

# 2. 查看一个标注文件示例
echo "=== 2. 标注文件示例 ==="
FIRST_XML=$(ls *.xml 2>/dev/null | head -1)
if [ -n "$FIRST_XML" ]; then
    echo "文件: $FIRST_XML"
    head -30 $FIRST_XML
else
    echo "未找到标注文件"
fi
echo ""

# 3. 检查voc_classes.py配置
echo "=== 3. 类别定义配置 ==="
echo "voc_classes.py 中定义的类别:"
cd $PROJECT_DIR
grep -A 20 "VOC_CLASSES = (" yolox/data/datasets/voc_classes.py | grep -v "^#" | grep '"' | sed 's/.*"\(.*\)".*/\1/'
echo ""

# 4. 检查配置文件
echo "=== 4. 训练配置文件 ==="
CONFIG_FILE="$PROJECT_DIR/exps/example/yolox_voc/yolox_voc_s.py"
echo "配置文件: $CONFIG_FILE"
echo ""
echo "num_classes:"
grep "num_classes" $CONFIG_FILE
echo ""
echo "训练数据集:"
grep -A 2 "def get_dataset" $CONFIG_FILE | grep "image_sets"
echo ""
echo "评估数据集:"
grep -A 2 "def get_eval_dataset" $CONFIG_FILE | grep "image_sets"
echo ""
echo "数据目录:"
grep "data_dir=" $CONFIG_FILE | head -2
echo ""

# 5. 检查当前训练状态
echo "=== 5. 当前训练状态 ==="
OUTPUT_DIR="$PROJECT_DIR/YOLOX_outputs/yolox_voc_s"
if [ -d "$OUTPUT_DIR" ]; then
    echo "输出目录: $OUTPUT_DIR"
    echo "检查点文件:"
    ls -lh $OUTPUT_DIR/*.pth 2>/dev/null | tail -5
    echo ""

    # 检查最新的日志
    if [ -f "$OUTPUT_DIR/train_log.txt" ]; then
        echo "最近5次评估结果:"
        grep -A 10 "Mean AP" $OUTPUT_DIR/train_log.txt 2>/dev/null | tail -50
    fi
else
    echo "未找到输出目录"
fi
echo ""

# 6. 验证数据一致性
echo "=== 6. 数据一致性验证 ==="
echo "数据集划分:"
echo "  训练集: $(wc -l < $KITTI_DIR/ImageSets/train.txt) 张"
echo "  验证集: $(wc -l < $KITTI_DIR/ImageSets/val.txt) 张"
echo "  测试集: $(wc -l < $KITTI_DIR/ImageSets/test.txt) 张"
echo ""

# 统计每个类别在不同数据集中的分布
echo "各类别在训练集中的数量（前500个文件抽样）:"
SAMPLE_FILES=$(head -500 $KITTI_DIR/ImageSets/train.txt)
for file_id in $SAMPLE_FILES; do
    if [ -f "$KITTI_DIR/annotations/${file_id}.xml" ]; then
        grep '<name>' "$KITTI_DIR/annotations/${file_id}.xml" 2>/dev/null
    fi
done | sed 's/.*<name>\(.*\)<\/name>.*/\1/' | sort | uniq -c | sort -nr
echo ""

# 7. 100% AP问题诊断
echo "=== 7. 100% AP 问题诊断 ==="
echo ""
echo "可能的原因分析:"
echo ""

# 检查是否使用了正确的评估集
EVAL_SET=$(grep -A 2 "def get_eval_dataset" $CONFIG_FILE | grep "image_sets" | grep -o "test\|val\|train")
echo "✓ 当前评估使用的数据集: $EVAL_SET"
if [ "$EVAL_SET" = "test" ]; then
    TEST_SIZE=$(wc -l < $KITTI_DIR/ImageSets/test.txt)
    echo "  ⚠️  test.txt 只有 $TEST_SIZE 张图像（5%），建议改用 val.txt"
elif [ "$EVAL_SET" = "val" ]; then
    VAL_SIZE=$(wc -l < $KITTI_DIR/ImageSets/val.txt)
    echo "  ✓ val.txt 有 $VAL_SIZE 张图像（10%），合理"
fi
echo ""

# 检查类别数量配置
NUM_CLASSES=$(grep "num_classes" $CONFIG_FILE | grep -o "[0-9]\+")
ACTUAL_CLASSES=$(grep -h '<name>' $KITTI_DIR/annotations/*.xml 2>/dev/null | sed 's/.*<name>\(.*\)<\/name>.*/\1/' | sort -u | wc -l)
echo "✓ 配置文件 num_classes: $NUM_CLASSES"
echo "✓ 实际数据集类别数: $ACTUAL_CLASSES"
if [ "$NUM_CLASSES" != "$ACTUAL_CLASSES" ]; then
    echo "  ⚠️  类别数量不匹配！这可能导致评估错误"
else
    echo "  ✓ 类别数量匹配"
fi
echo ""

# 8. 建议
echo "=== 8. 建议 ==="
echo ""
if [ "$EVAL_SET" = "test" ]; then
    echo "1. 修改配置文件，将评估集改为 val.txt"
    echo "   修改位置: exps/example/yolox_voc/yolox_voc_s.py"
    echo "   第45行: image_sets=[('test')] → image_sets=[('val')]"
    echo ""
fi

if [ "$NUM_CLASSES" != "$ACTUAL_CLASSES" ]; then
    echo "2. 修改 num_classes 配置，使其匹配实际类别数"
    echo "   修改位置: exps/example/yolox_voc/yolox_voc_s.py"
    echo "   第11行: self.num_classes = $NUM_CLASSES → self.num_classes = $ACTUAL_CLASSES"
    echo ""
fi

echo "3. 建议重新评估模型，使用更大的验证集"
echo "4. 检查可视化结果，确认检测效果是否真的完美"
echo ""

echo "========================================="
echo "检查完成"
echo "========================================="