#!/bin/bash

echo "Transformer训练..."
echo "开始时间: $(date)"

# 设置Python路径
export PYTHONPATH=/root/autodl-tmp/transformer-assignment:$PYTHONPATH

# 创建结果目录
mkdir -p /root/autodl-tmp/transformer-assignment/results
mkdir -p /root/autodl-tmp/transformer-assignment/checkpoints

# 首先检查数据集
echo "=== 检查数据集 ==="
ls -la /root/iwslt2017/ | head -20

# 训练完整Transformer模型
echo "=== 训练完整Transformer模型 (Encoder-Decoder) ==="
python /root/autodl-tmp/transformer-assignment/train.py \
    --data_dir /root/iwslt2017 \
    --epochs 10 \
    --batch_size 16 \
    --learning_rate 1e-4 \
    --seed 42

echo "✅ 训练完成!"
echo "结束时间: $(date)"