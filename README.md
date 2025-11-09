# Transformer模型从零实现

本项目从零开始实现了完整的Transformer模型架构，包括多头自注意力机制、位置前馈网络、残差连接与层归一化、位置编码等核心模块。基于PyTorch框架，在IWSLT2017英德翻译数据集上进行了完整的训练和实验分析。

## 📋 项目特性

###  模型架构
- **完整Encoder-Decoder结构**：实现标准的Transformer编码器-解码器架构
- **多头自注意力机制**：支持可配置的注意力头数
- **位置编码**：正弦余弦位置编码，支持序列位置信息注入
- **残差连接与层归一化**：每个子层后应用，保证训练稳定性
- **位置前馈网络**：两层的全连接网络，使用GELU激活函数

###  训练特性
- **学习率调度**：带warmup的cosine学习率衰减
- **梯度裁剪**：防止梯度爆炸，提升训练稳定性
- **早停机制**：基于验证集性能自动停止训练
- **模型检查点**：自动保存最佳模型和训练状态
- **训练可视化**：实时监控损失曲线和学习率变化

###  实验分析
- **消融实验**：系统分析各组件对模型性能的影响
- **注意力可视化**：深入理解注意力机制的工作方式
- **模型分析**：参数分布和计算复杂度分析
- **性能评估**：多维度评估模型翻译质量

## 📁 项目结构

    transformer-assignment/
    ├── src/ # 源代码目录
    │ ├── model.py # Transformer模型实现
    │ ├── trainer.py # 训练器实现
    │ ├── data_loader.py # 数据加载和预处理
    │ ├── config.py # 配置文件
    │ ├── utils.py # 工具函数
    │ └── ablation_study.py # 消融实验
    ├── scripts/ # 运行脚本
    │ └── run.sh # 训练启动脚本
    ├── checkpoints/ # 模型检查点
    ├── results/ # 实验结果和图表
    ├── requirements.txt # 依赖包列表
    └── README.md # 项目说明


## 🛠️ 环境要求

### 硬件要求
- **GPU**: NVIDIA GPU with ≥ 8GB VRAM (推荐)
- **内存**: ≥ 16GB RAM
- **存储**: ≥ 5GB 可用空间

### 软件要求
- **Python**: 3.8+
- **PyTorch**: 1.13.0+
- **CUDA**: 11.0+ (如使用GPU)

## 📦 安装步骤

### 1. 克隆项目
```bash
git clone <repository-url>
cd transformer-assignment
```

### 2. 创建虚拟环境
```bash
conda create -n transformer python=3.10
conda activate transformer
```

### 2. 安装依赖
```bash
pip install -r requirements.txt
```

### 依赖包详情
```text
torch>=1.13.0
transformers>=4.30.0
datasets>=2.12.0
tokenizers>=0.13.0
tqdm>=4.65.0
matplotlib>=3.7.0
numpy>=1.24.0
seaborn>=0.12.0
```

## 🗂️ 数据准备

IWSLT2017数据集:
项目使用IWSLT2017英德翻译数据集，数据从Hugging Face下载或使用本地数据。

### 数据目录结构

    /root/iwslt2017/
    ├── train.tags.de-en.en    # 英文训练数据
    ├── train.tags.de-en.de    # 德文训练数据
    └── ...                   # 其他数据文件

### 自定义数据集

如需使用其他数据集，修改data_loader.py中的load_iwslt_data函数。

## 🚀 快速开始

### 基本训练
```bash
# 使用默认配置训练完整Transformer模型
python train.py --data_dir /root/iwslt2017
```
### 完整训练
```bash
# 使用完整训练脚本（包含环境设置和检查）
bash scripts/run.sh
```

### 自定义训练参数

    python train.py \
        --data_dir /root/iwslt2017 \
        --epochs 20 \
        --batch_size 32 \
        --learning_rate 1e-4 \
        --seed 42

## 配置说明
模型配置 (config.py)

```python
# 模型架构
d_model = 256           # 模型维度
num_heads = 8           # 注意力头数
d_ff = 1024             # 前馈网络维度
num_layers = 3          # 编码器/解码器层数
max_seq_len = 128       # 序列最大长度

# 训练参数
batch_size = 32         # 批次大小
learning_rate = 1e-4    # 学习率
num_epochs = 20         # 训练轮数
warmup_steps = 1000     # 学习率预热步数
max_grad_norm = 1.0     # 梯度裁剪阈值
```

## 🔬 实验运行
### 1. 基础训练验证
```bash
# 快速验证模型能否正常运行
python train.py --epochs 5 --batch_size 16
```

### 2. 完整实验

运行完整训练流程

    python train.py \
        --data_dir /root/iwslt2017 \
        --epochs 20 \
        --batch_size 32 \
        --learning_rate 1e-4 \
        --seed 42

### 3. 消融实验
```bash
# 运行所有消融实验

python src/ablation_study.py
```

### 5. 模型评估

训练完成后，模型会自动在验证集上评估，并生成：

- **训练/验证损失曲线**
- **学习率变化曲线**
- **注意力权重可视化**
- **模型参数分析图**

## 📊 预期结果

### 输出文件

    results/
    ├── training_curves.png      # 训练曲线
    ├── model_analysis.png       # 模型分析
    ├── training_results.json    # 训练结果
    └── ablation_comparison.png  # 消融实验比较

    checkpoints/
    └── best_model.pth          # 最佳模型权重

## 🧪 消融实验

### 运行消融实验：

```bash
python src/ablation_study.py
```

## 🐛 故障排除

```bash
# 减小批次大小
python train.py --batch_size 16
```

```bash
# 降低学习率，增加梯度裁剪
python train.py --learning_rate 5e-5
```

```bash
# 使用小批量数据快速调试
python train.py --epochs 2 --batch_size 8
```

