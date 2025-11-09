import matplotlib.pyplot as plt
import numpy as np
import os
import torch
import json
import math
from typing import List, Dict
import seaborn as sns


def plot_training_curves(train_losses: List[float], val_losses: List[float],
                         learning_rates: List[float], save_path: str):
    """绘制完整的训练曲线"""
    plt.figure(figsize=(18, 6))

    # 1. 损失曲线
    plt.subplot(1, 3, 1)
    plt.plot(train_losses, label='Train Loss', color='blue', linewidth=2, marker='o', markersize=3)
    plt.plot(val_losses, label='Val Loss', color='red', linewidth=2, marker='s', markersize=3)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss')
    plt.grid(True, alpha=0.3)

    # 标记最佳验证损失点
    best_epoch = val_losses.index(min(val_losses))
    plt.plot(best_epoch, val_losses[best_epoch], 'ro', markersize=8)
    plt.annotate(f'Best: {val_losses[best_epoch]:.3f}',
                 (best_epoch, val_losses[best_epoch]),
                 xytext=(10, 10), textcoords='offset points')

    # 2. 学习率曲线
    plt.subplot(1, 3, 2)
    plt.plot(learning_rates, color='green', linewidth=2)
    plt.xlabel('Step (x100)')
    plt.ylabel('Learning Rate')
    plt.title('Learning Rate Schedule')
    plt.grid(True, alpha=0.3)

    # 3. 损失对数曲线
    plt.subplot(1, 3, 3)
    plt.semilogy(train_losses, label='Train Loss', color='blue', alpha=0.7, linewidth=2)
    plt.semilogy(val_losses, label='Val Loss', color='red', alpha=0.7, linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss (log scale)')
    plt.legend()
    plt.title('Loss (Log Scale)')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f" 训练曲线已保存: {save_path}")


def plot_attention_weights(attention_weights: torch.Tensor, tokens: List[str],
                           save_path: str, title: str = "Attention Weights"):
    """绘制注意力权重热图"""
    plt.figure(figsize=(12, 10))

    # 取第一个样本的第一个头的注意力权重
    attn = attention_weights[0, 0].detach().cpu().numpy()

    # 使用matshow绘制热图
    cax = plt.matshow(attn, cmap='viridis', interpolation='nearest')
    plt.colorbar(cax)

    # 设置刻度标签
    if tokens is not None:
        plt.xticks(range(attn.shape[1]), tokens[:attn.shape[1]], rotation=45)
        plt.yticks(range(attn.shape[0]), tokens[:attn.shape[0]])

    plt.title(title, fontsize=16)
    plt.xlabel('Key Position', fontsize=12)
    plt.ylabel('Query Position', fontsize=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f" 注意力权重图已保存: {save_path}")

def calculate_perplexity(loss: float) -> float:
    """计算困惑度"""
    return math.exp(loss)


def count_parameters(model: torch.nn.Module) -> int:
    """统计模型参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_training_results(train_losses: List[float], val_losses: List[float],
                          learning_rates: List[float], results_dir: str):
    """保存训练结果"""
    best_epoch = val_losses.index(min(val_losses))

    results = {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'learning_rates': learning_rates,
        'final_train_loss': train_losses[-1] if train_losses else None,
        'final_val_loss': val_losses[-1] if val_losses else None,
        'best_val_loss': min(val_losses) if val_losses else None,
        'best_epoch': best_epoch,
        'final_perplexity': calculate_perplexity(val_losses[-1]) if val_losses else None,
        'best_perplexity': calculate_perplexity(min(val_losses)) if val_losses else None
    }

    # 保存为JSON
    with open(f'{results_dir}/training_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # 保存为文本
    with open(f'{results_dir}/training_results.txt', 'w', encoding='utf-8') as f:
        f.write("训练结果汇总\n")
        f.write("==============\n\n")
        f.write(f"最终训练损失: {train_losses[-1]:.4f}\n")
        f.write(f"最终验证损失: {val_losses[-1]:.4f}\n")
        f.write(f"最佳验证损失: {min(val_losses):.4f} (第 {best_epoch + 1} 轮)\n")
        f.write(f"总训练轮次: {len(train_losses)}\n")
        f.write(f"最终困惑度: {calculate_perplexity(val_losses[-1]):.2f}\n")
        f.write(f"最佳困惑度: {calculate_perplexity(min(val_losses)):.2f}\n")

    print(f" 训练结果已保存到: {results_dir}")


def model_size_in_mb(model: torch.nn.Module) -> float:
    """计算模型大小（MB）"""
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()

    size_all_mb = (param_size + buffer_size) / 1024 ** 2
    return size_all_mb


def analyze_model_components(model: torch.nn.Module) -> Dict[str, int]:
    """分析模型各组件参数数量"""
    component_params = {}

    for name, module in model.named_children():
        if hasattr(module, 'parameters'):
            component_params[name] = sum(p.numel() for p in module.parameters() if p.requires_grad)
        else:
            # 对于有子模块的组件，递归计算
            component_params[name] = count_parameters(module)

    return component_params


def plot_model_analysis(model: torch.nn.Module, save_path: str):
    """绘制模型分析图"""
    component_params = analyze_model_components(model)

    # 参数分布饼图
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    labels = list(component_params.keys())
    sizes = list(component_params.values())

    plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
    plt.axis('equal')
    plt.title('Model Parameters Distribution')

    # 参数数量柱状图
    plt.subplot(1, 2, 2)
    y_pos = np.arange(len(labels))
    plt.barh(y_pos, sizes, color='skyblue')
    plt.yticks(y_pos, labels)
    plt.xlabel('Parameter Count')
    plt.title('Parameters by Component')

    # 在柱状图上添加数值
    for i, v in enumerate(sizes):
        plt.text(v + 1000, i, f'{v:,}', va='center', fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f" 模型分析图已保存: {save_path}")