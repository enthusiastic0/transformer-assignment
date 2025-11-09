import torch
import torch.nn as nn
from model import Transformer
from data_loader import get_iwslt_dataloaders
from trainer import TransformerTrainer
from config import Config
from utils import plot_training_curves, count_parameters, save_training_results
import matplotlib.pyplot as plt
import os
import json


class IdentityPositionalEncoding(nn.Module):
    """空的位置编码，用于消融实验"""

    def forward(self, x):
        return x


class HalfScaleTransformer(Transformer):
    """Transformer，参数量约为11594的一半"""

    def __init__(self, src_vocab_size, tgt_vocab_size, **kwargs):
        # 使用配置
        half_kwargs = {
            'd_model': 128,  # 原256减半
            'num_heads': 4,  # 原8减半
            'd_ff': 512,  # 原1024减半
            'num_encoder_layers': 2,  # 原3减为2
            'num_decoder_layers': 2,  # 原3减为2
            'max_seq_len': 64,  # 序列长度减半
        }
        half_kwargs.update(kwargs)

        super().__init__(src_vocab_size, tgt_vocab_size, **half_kwargs)


class QuickAblationTransformer(HalfScaleTransformer):
    """基于半规模Transformer的消融实验变体"""

    def __init__(self, src_vocab_size, tgt_vocab_size,
                 no_positional_encoding=False,
                 single_head=False,
                 **kwargs):

        super().__init__(src_vocab_size, tgt_vocab_size, **kwargs)

        # 应用消融设置
        if no_positional_encoding:
            # 使用空的位置编码
            self.encoder.pos_encoding = IdentityPositionalEncoding()
            self.decoder.pos_encoding = IdentityPositionalEncoding()

        if single_head:
            # 强制使用单头注意力
            for layer in self.encoder.layers:
                layer.self_attn.num_heads = 1
                layer.self_attn.d_k = kwargs.get('d_model', 128)
            for layer in self.decoder.layers:
                layer.self_attn.num_heads = 1
                layer.self_attn.d_k = kwargs.get('d_model', 128)
                layer.cross_attn.num_heads = 1
                layer.cross_attn.d_k = kwargs.get('d_model', 128)


def quick_ablation_study(experiment_name: str, config: Config, **ablation_kwargs):
    """快速消融实验 - 半规模版本"""
    print(f"\n⚡ 消融实验: {experiment_name}")

    # 使用小批量数据快速验证
    train_loader, val_loader, tokenizer = get_iwslt_dataloaders(
        batch_size=16,  # 适中的批次大小
        max_length=64,  # 减半的序列长度
        data_dir=config.data_dir
    )

    config.vocab_size = tokenizer.get_vocab_size()
    config.pad_token_id = tokenizer.pad_token_id

    # 创建半规模消融模型
    model = QuickAblationTransformer(
        src_vocab_size=config.vocab_size,
        tgt_vocab_size=config.vocab_size,
        dropout=config.dropout,
        **ablation_kwargs
    )

    print(f"模型参数: {count_parameters(model):,}")

    # 创建实验目录
    exp_dir = f"{config.results_dir}/half_scale_{experiment_name}"
    os.makedirs(exp_dir, exist_ok=True)

    # 快速训练配置
    half_config = Config()
    half_config.num_epochs = 5  # 适中的训练轮数
    half_config.batch_size = 16
    half_config.warmup_steps = 200
    half_config.d_model = 128
    half_config.num_heads = 4
    half_config.d_ff = 512
    half_config.num_layers = 2
    half_config.max_seq_len = 64
    half_config.vocab_size = config.vocab_size
    half_config.pad_token_id = config.pad_token_id
    half_config.data_dir = config.data_dir
    half_config.results_dir = config.results_dir
    half_config.checkpoint_dir = config.checkpoint_dir

    trainer = TransformerTrainer(model, train_loader, val_loader, half_config)

    # 训练5个epoch
    print("开始训练（5个epoch）...")
    for epoch in range(5):
        train_loss = trainer.train_epoch(epoch + 1)
        val_loss = trainer.validate()

        trainer.train_losses.append(train_loss)
        trainer.val_losses.append(val_loss)

        print(f'Epoch {epoch + 1}/5 | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}')

        # 记录学习率
        if len(trainer.learning_rates) < 10:  # 限制记录数量
            trainer.learning_rates.append(trainer.scheduler.get_last_lr()[0])

    return {
        'experiment_name': experiment_name,
        'final_train_loss': trainer.train_losses[-1],
        'final_val_loss': trainer.val_losses[-1],
        'best_val_loss': min(trainer.val_losses) if trainer.val_losses else float('inf'),
        'parameters': count_parameters(model),
        **ablation_kwargs
    }


def run_half_scale_ablation_studies():
    """运行半规模消融实验"""
    config = Config()

    # 运行关键实验
    experiments = [
        {
            'name': 'baseline',
            'kwargs': {},
            'description': '完整Transformer架构（半规模）'
        },
        {
            'name': 'no_positional_encoding',
            'kwargs': {'no_positional_encoding': True},
            'description': '无位置编码'
        },
        {
            'name': 'single_head',
            'kwargs': {'single_head': True},
            'description': '单头注意力'
        },
        {
            'name': 'mini_model',
            'kwargs': {'d_model': 64, 'd_ff': 256, 'num_heads': 2},
            'description': '微型模型（1/4规模）'
        }
    ]

    results = []

    print("开始消融实验（每个实验5个epoch）...")

    for exp in experiments:
        try:
            print(f"\n实验: {exp['name']} - {exp['description']}")
            result = quick_ablation_study(exp['name'], config, **exp['kwargs'])
            results.append(result)
            print(f" {exp['name']} 实验完成")
        except Exception as e:
            print(f" {exp['name']} 实验失败: {e}")
            continue

    # 保存结果
    with open(f'{config.results_dir}/half_scale_ablation_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    # 生成比较图
    plot_half_scale_comparison(results, config.results_dir)

    print("\n 半规模消融实验完成！")
    print("结果已保存到:", f'{config.results_dir}/half_scale_ablation_results.json')

    return results


def plot_half_scale_comparison(results: list, results_dir: str):
    """绘制半规模消融实验比较图"""
    if not results:
        print("没有可用的实验结果")
        return

    names = [r['experiment_name'] for r in results]
    train_losses = [r['final_train_loss'] for r in results]
    val_losses = [r['final_val_loss'] for r in results]
    best_val_losses = [r['best_val_loss'] for r in results]

    plt.figure(figsize=(15, 5))

    # 最终损失比较
    plt.subplot(1, 3, 1)
    x = range(len(names))
    width = 0.25

    plt.bar(x, train_losses, width, label='Final Train Loss', color='blue', alpha=0.7)
    plt.bar([i + width for i in x], val_losses, width, label='Final Val Loss', color='red', alpha=0.7)
    plt.bar([i + 2 * width for i in x], best_val_losses, width, label='Best Val Loss', color='green', alpha=0.7)

    plt.title('Half-Scale Ablation: Loss Comparison')
    plt.ylabel('Loss')
    plt.xticks([i + width for i in x], names, rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 在柱状图上添加数值
    for i, (train_loss, val_loss, best_loss) in enumerate(zip(train_losses, val_losses, best_val_losses)):
        plt.text(i, train_loss + 0.1, f'{train_loss:.3f}', ha='center', va='bottom', fontsize=7)
        plt.text(i + width, val_loss + 0.1, f'{val_loss:.3f}', ha='center', va='bottom', fontsize=7)
        plt.text(i + 2 * width, best_loss + 0.1, f'{best_loss:.3f}', ha='center', va='bottom', fontsize=7)

    # 参数数量比较
    plt.subplot(1, 3, 2)
    params = [r['parameters'] for r in results]
    colors = ['blue', 'red', 'green', 'orange']
    bars = plt.bar(names, params, color=colors[:len(names)])
    plt.title('Half-Scale Ablation: Parameter Count')
    plt.ylabel('Parameters')
    plt.xticks(rotation=45)

    # 在柱状图上添加数值
    for bar, param in zip(bars, params):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1000,
                 f'{param:,}', ha='center', va='bottom', fontsize=8)

    # 性能下降百分比
    plt.subplot(1, 3, 3)
    if len(results) > 1:
        baseline = next((r for r in results if r['experiment_name'] == 'baseline'), None)
        if baseline:
            baseline_loss = baseline['best_val_loss']
            performance_drops = []
            labels = []

            for result in results:
                if result['experiment_name'] != 'baseline':
                    drop = ((result['best_val_loss'] - baseline_loss) / baseline_loss) * 100
                    performance_drops.append(drop)
                    labels.append(result['experiment_name'])

            if performance_drops:
                bars = plt.bar(labels, performance_drops, color=['red', 'green', 'orange'][:len(labels)])
                plt.title('Performance Drop vs Baseline (%)')
                plt.ylabel('Performance Drop (%)')
                plt.xticks(rotation=45)

                for bar, drop in zip(bars, performance_drops):
                    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                             f'{drop:.1f}%', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig(f'{results_dir}/half_scale_ablation_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"半规模消融实验比较图已保存: {results_dir}/half_scale_ablation_comparison.png")


def generate_half_scale_report(results: list):
    """生成半规模消融实验报告"""
    if not results:
        return "没有可用的实验结果"

    total_params = sum(r['parameters'] for r in results)
    avg_params = total_params / len(results)

    report = []
    report.append("# Transformer半规模消融实验报告")
    report.append("")
    report.append("## 实验配置")
    report.append("- 每个实验训练5个epoch")
    report.append("- 模型规模：原版的50%（128维度，2层，4头）")
    report.append("- 批次大小：16，序列长度：64")
    report.append(f"- 平均参数量：{avg_params:,.0f}")
    report.append("")
    report.append("## 实验结果")
    report.append("")
    report.append("| 实验名称 | 描述 | 最终训练损失 | 最终验证损失 | 最佳验证损失 | 参数量 | 相对基线下降 |")
    report.append("|---------|------|-------------|-------------|-------------|--------|------------|")

    baseline_result = next((r for r in results if r['experiment_name'] == 'baseline'), None)
    baseline_val = baseline_result['best_val_loss'] if baseline_result else None

    for result in results:
        name = result['experiment_name']
        desc = {
            'baseline': '完整架构（半规模）',
            'no_positional_encoding': '无位置编码',
            'single_head': '单头注意力',
            'mini_model': '微型模型（1/4规模）'
        }.get(name, name)

        train_loss = result['final_train_loss']
        val_loss = result['final_val_loss']
        best_val = result['best_val_loss']
        params = result['parameters']

        # 计算相对性能下降
        relative_drop = ""
        if baseline_val and name != 'baseline':
            relative_drop = f"{((best_val - baseline_val) / baseline_val * 100):.1f}%"

        report.append(
            f"| {name} | {desc} | {train_loss:.3f} | {val_loss:.3f} | {best_val:.3f} | {params:,} | {relative_drop} |")

    report.append("")
    report.append("## 关键发现")
    report.append("")

    # 分析结果
    if baseline_result and len(results) > 1:
        baseline_loss = baseline_result['best_val_loss']
        baseline_params = baseline_result['parameters']

        report.append(f"- **基线模型**: {baseline_loss:.3f} 损失, {baseline_params:,} 参数")
        report.append("")

        for result in results:
            if result['experiment_name'] != 'baseline':
                loss_ratio = result['best_val_loss'] / baseline_loss
                param_ratio = result['parameters'] / baseline_params
                efficiency = (1 - loss_ratio) / param_ratio if param_ratio > 0 else 0

                report.append(f"- **{result['experiment_name']}**: ")
                report.append(f"  - 损失增加: {((loss_ratio - 1) * 100):.1f}%")
                report.append(f"  - 参数变化: {((param_ratio - 1) * 100):.1f}%")
                report.append(f"  - 效率评分: {efficiency:.3f}")

    report.append("")
    report.append("## 结论")
    report.append("半规模实验在保持实验有效性的同时大幅减少了计算开销。")
    report.append("关键趋势应与完整规模实验一致，但具体数值可能有所不同。")

    return "\n".join(report)


if __name__ == '__main__':
    # 运行半规模消融实验
    results = run_half_scale_ablation_studies()

    # 生成报告
    report = generate_half_scale_report(results)
    print("\n" + "=" * 60)
    print("半规模消融实验报告")
    print("=" * 60)
    print(report)

    # 保存报告
    with open('/root/autodl-tmp/transformer-assignment/results/half_scale_ablation_report.md', 'w') as f:
        f.write(report)

    print("\n 详细报告已保存: /root/autodl-tmp/transformer-assignment/results/half_scale_ablation_report.md")

    # 显示总参数统计
    if results:
        total_params = sum(r['parameters'] for r in results)
        print(f"\n 总参数统计:")
        print(f"   实验数量: {len(results)}")
        print(f"   总参数量: {total_params:,}")
        print(f"   平均参数量: {total_params / len(results):,.0f}")