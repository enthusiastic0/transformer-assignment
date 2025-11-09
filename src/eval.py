import torch
import argparse
import sys
import os
from model import Transformer
from data_loader import get_iwslt_dataloaders, SimpleTokenizer
from config import Config
from utils import calculate_perplexity


def load_model(checkpoint_path, vocab_size, config):
    """加载训练好的模型"""
    model = Transformer(
        src_vocab_size=vocab_size,
        tgt_vocab_size=vocab_size,
        d_model=config.d_model,
        num_heads=config.num_heads,
        d_ff=config.d_ff,
        num_encoder_layers=config.num_layers,
        num_decoder_layers=config.num_layers,
        max_seq_len=config.max_seq_len,
        dropout=config.dropout
    )

    checkpoint = torch.load(checkpoint_path, map_location=config.device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(config.device)
    model.eval()

    return model, checkpoint


def evaluate_model(model, val_loader, criterion, device):
    """评估模型性能"""
    model.eval()
    total_loss = 0
    total_samples = 0

    with torch.no_grad():
        for src, tgt in val_loader:
            src, tgt = src.to(device), tgt.to(device)

            # 创建掩码
            src_mask = (src != 0).unsqueeze(1).unsqueeze(2)
            tgt_mask = (tgt[:, :-1] != 0).unsqueeze(1).unsqueeze(2)
            seq_length = tgt[:, :-1].size(1)
            nopeak_mask = (1 - torch.triu(torch.ones(1, seq_length, seq_length), diagonal=1)).bool().to(device)
            tgt_mask = tgt_mask & nopeak_mask

            output = model(src, tgt[:, :-1], src_mask, tgt_mask)
            logits = output['logits']

            loss = criterion(
                logits.contiguous().view(-1, logits.size(-1)),
                tgt[:, 1:].contiguous().view(-1)
            )

            total_loss += loss.item() * src.size(0)
            total_samples += src.size(0)

    avg_loss = total_loss / total_samples
    perplexity = calculate_perplexity(avg_loss)

    return avg_loss, perplexity


def translate_example(model, tokenizer, src_text, max_length=50, device='cuda'):
    """翻译示例文本"""
    model.eval()

    # 编码源文本
    src_encoding = tokenizer.encode(src_text, max_length=max_length)
    src_tensor = torch.tensor(src_encoding['input_ids']).unsqueeze(0).to(device)

    # 创建目标序列（以[CLS]开始）
    tgt_tensor = torch.tensor([[tokenizer.special_tokens['[CLS]']]]).to(device)

    with torch.no_grad():
        for i in range(max_length - 1):
            # 创建掩码
            src_mask = (src_tensor != 0).unsqueeze(1).unsqueeze(2)
            tgt_mask = (tgt_tensor != 0).unsqueeze(1).unsqueeze(2)
            seq_length = tgt_tensor.size(1)
            nopeak_mask = (1 - torch.triu(torch.ones(1, seq_length, seq_length), diagonal=1)).bool().to(device)
            tgt_mask = tgt_mask & nopeak_mask

            output = model(src_tensor, tgt_tensor, src_mask, tgt_mask)
            logits = output['logits']

            # 获取下一个token
            next_token = logits[:, -1, :].argmax(dim=-1).unsqueeze(0)
            tgt_tensor = torch.cat([tgt_tensor, next_token], dim=1)

            # 如果遇到[SEP] token则停止
            if next_token.item() == tokenizer.special_tokens['[SEP]']:
                break

    # 解码目标文本
    tgt_ids = tgt_tensor.squeeze().cpu().tolist()
    tgt_tokens = [tokenizer.inverse_vocab.get(idx, '[UNK]') for idx in tgt_ids
                  if idx not in [0, tokenizer.special_tokens['[CLS]']]]

    return ' '.join(tgt_tokens)


def main():
    parser = argparse.ArgumentParser(description='Evaluate Transformer Model')
    parser.add_argument('--checkpoint', type=str, required=True, help='模型检查点路径')
    parser.add_argument('--data_dir', type=str, default='/root/iwslt2017', help='数据集路径')
    args = parser.parse_args()

    # 设置
    config = Config()

    # 加载数据
    _, val_loader, tokenizer = get_iwslt_dataloaders(
        batch_size=config.batch_size,
        max_length=config.max_seq_len,
        data_dir=args.data_dir
    )

    # 加载模型
    model, checkpoint = load_model(args.checkpoint, tokenizer.vocab_size, config)

    # 评估模型
    criterion = torch.nn.CrossEntropyLoss(ignore_index=config.pad_token_id)
    val_loss, perplexity = evaluate_model(model, val_loader, criterion, config.device)

    print(f"\n📊 模型评估结果:")
    print(f"验证损失: {val_loss:.4f}")
    print(f"困惑度: {perplexity:.2f}")
    print(f"训练轮次: {checkpoint['epoch'] + 1}")
    print(f"最佳验证损失: {checkpoint['val_loss']:.4f}")

    # 翻译示例
    print(f"\n 翻译示例:")
    examples = [
        "Hello world",
        "How are you",
        "What is your name",
        "I love machine learning"
    ]

    for example in examples:
        translation = translate_example(model, tokenizer, example, device=config.device)
        print(f"源: {example}")
        print(f"目标: {translation}")
        print("-" * 50)


if __name__ == '__main__':
    main()