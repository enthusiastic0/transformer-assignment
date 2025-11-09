import torch
import argparse
import os
import sys
import json

# 添加src目录到Python路径
sys.path.append('/root/autodl-tmp/transformer-assignment/src')

from model import Transformer
from data_loader import get_iwslt_dataloaders
from trainer import TransformerTrainer
from config import Config
from utils import plot_training_curves, count_parameters, save_training_results, model_size_in_mb, plot_model_analysis

def setup_environment(seed=42):
    """设置训练环境"""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        print(f" 使用GPU: {torch.cuda.get_device_name(0)}")
        print(f" GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("使用CPU训练")

def print_experiment_info(config, model, tokenizer):
    """打印实验信息"""
    print("\n" + "="*60)
    print(" Transformer模型训练实验")
    print("="*60)
    print(f" 实验配置:")
    print(f"  模型维度 (d_model): {config.d_model}")
    print(f"  注意力头数: {config.num_heads}")
    print(f"  前馈网络维度: {config.d_ff}")
    print(f"  编码器层数: {config.num_layers}")
    print(f"  解码器层数: {config.num_layers}")
    print(f"  序列最大长度: {config.max_seq_len}")
    print(f"  丢弃率: {config.dropout}")
    print(f"  批次大小: {config.batch_size}")
    print(f"  学习率: {config.learning_rate}")
    print(f"  训练轮次: {config.num_epochs}")
    print(f"  预热步数: {config.warmup_steps}")
    print(f"\n 数据统计:")
    print(f"  词汇表大小: {tokenizer.get_vocab_size():,}")
    print(f"  模型参数量: {count_parameters(model):,}")
    print(f"  模型大小: {model_size_in_mb(model):.2f} MB")
    print("="*60 + "\n")

def main():
    parser = argparse.ArgumentParser(description='Transformer Training on IWSLT')
    parser.add_argument('--epochs', type=int, default=None, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=None, help='批次大小')
    parser.add_argument('--learning_rate', type=float, default=None, help='学习率')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--data_dir', type=str, default=None, help='数据集路径')
    parser.add_argument('--model_type', type=str, default='transformer',
                       choices=['transformer', 'lm'], help='模型类型')
    args = parser.parse_args()

    # 设置环境
    setup_environment(args.seed)

    # 创建配置
    config = Config()
    if args.epochs:
        config.num_epochs = args.epochs
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.learning_rate:
        config.learning_rate = args.learning_rate
    if args.data_dir:
        config.data_dir = args.data_dir

    # 加载数据
    print(f" 加载IWSLT数据集从 {config.data_dir}...")
    try:
        train_loader, val_loader, tokenizer = get_iwslt_dataloaders(
            batch_size=config.batch_size,
            max_length=config.max_seq_len,
            data_dir=config.data_dir
        )

        print(f"✅ 训练集: {len(train_loader.dataset):,} 个样本")
        print(f"✅ 验证集: {len(val_loader.dataset):,} 个样本")
        print(f"✅ 词汇表大小: {tokenizer.get_vocab_size():,}")

        # 更新配置中的词汇表大小和pad_token_id
        config.vocab_size = tokenizer.get_vocab_size()
        config.pad_token_id = tokenizer.pad_token_id

    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        return

    # 创建模型
    print("\n 创建Transformer模型...")
    if args.model_type == 'transformer':
        model = Transformer(
            src_vocab_size=config.vocab_size,
            tgt_vocab_size=config.vocab_size,
            d_model=config.d_model,
            num_heads=config.num_heads,
            d_ff=config.d_ff,
            num_encoder_layers=config.num_layers,
            num_decoder_layers=config.num_layers,
            max_seq_len=config.max_seq_len,
            dropout=config.dropout
        )
    else:
        from model import TransformerLM
        model = TransformerLM(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            num_heads=config.num_heads,
            d_ff=config.d_ff,
            num_layers=config.num_layers,
            max_seq_len=config.max_seq_len,
            dropout=config.dropout
        )

    # 打印实验信息
    print_experiment_info(config, model, tokenizer)

    # 绘制模型分析图
    plot_model_analysis(model, f'{config.results_dir}/model_analysis.png')

    # 创建训练器并开始训练
    trainer = TransformerTrainer(model, train_loader, val_loader, config)
    trainer.train()

    # 保存训练结果
    save_training_results(
        trainer.train_losses,
        trainer.val_losses,
        trainer.learning_rates,
        config.results_dir
    )

    # 绘制训练曲线
    plot_training_curves(
        trainer.train_losses,
        trainer.val_losses,
        trainer.learning_rates,
        f'{config.results_dir}/training_curves.png'
    )

    # 保存训练配置
    with open(f'{config.results_dir}/config.json', 'w') as f:
        json.dump(config.__dict__, f, indent=2)

    print("\n 训练完成!")
    print(f" 结果保存在: {config.results_dir}")
    print(f" 最佳模型保存在: {config.checkpoint_dir}")
    print(f" 最佳验证损失: {trainer.best_val_loss:.4f}")
    print(f" 最佳困惑度: {math.exp(trainer.best_val_loss):.2f}")

if __name__ == '__main__':
    main()