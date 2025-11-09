import torch
from torch.utils.data import Dataset, DataLoader
import os
import glob
import re
from collections import Counter


class SimpleTokenizer:
    """完全本地的分词器，不依赖任何网络"""

    def __init__(self, vocab_size=30000):
        self.vocab_size = vocab_size
        self.vocab = {}
        self.inverse_vocab = {}
        self.special_tokens = {
            '[PAD]': 0,
            '[UNK]': 1,
            '[CLS]': 2,
            '[SEP]': 3,
            '[MASK]': 4
        }
        self.pad_token_id = self.special_tokens['[PAD]']

    def build_vocab(self, texts):
        """从文本构建词汇表"""
        counter = Counter()
        for text in texts:
            # 使用正则表达式分词，处理标点符号
            tokens = re.findall(r'\b\w+\b|[^\w\s]', text.lower())
            counter.update(tokens)

        # 选择最常见的词
        most_common = counter.most_common(self.vocab_size - len(self.special_tokens))

        # 构建词汇表
        self.vocab = self.special_tokens.copy()
        self.inverse_vocab = {v: k for k, v in self.special_tokens.items()}

        for i, (word, count) in enumerate(most_common):
            idx = i + len(self.special_tokens)
            self.vocab[word] = idx
            self.inverse_vocab[idx] = word

        print(f"词汇表构建完成，词汇量: {len(self.vocab)}")

    def encode(self, text, max_length=None, padding=True, truncation=True):
        """编码文本"""
        tokens = re.findall(r'\b\w+\b|[^\w\s]', text.lower())
        token_ids = [self.vocab.get(token, self.special_tokens['[UNK]']) for token in tokens]

        if truncation and max_length and len(token_ids) > max_length:
            token_ids = token_ids[:max_length]

        if padding and max_length and len(token_ids) < max_length:
            token_ids = token_ids + [self.pad_token_id] * (max_length - len(token_ids))

        return {'input_ids': token_ids}

    def get_vocab_size(self):
        return len(self.vocab)

    def decode(self, token_ids):
        """解码token IDs为文本"""
        tokens = []
        for token_id in token_ids:
            if token_id == self.pad_token_id:
                continue
            token = self.inverse_vocab.get(token_id, '[UNK]')
            if token not in ['[CLS]', '[SEP]', '[PAD]']:
                tokens.append(token)
        return ' '.join(tokens)


class TranslationDataset(Dataset):
    def __init__(self, source_texts, target_texts, tokenizer, max_length=128):
        self.pairs = []
        for src, tgt in zip(source_texts, target_texts):
            if src.strip() and tgt.strip():
                self.pairs.append((src.strip(), tgt.strip()))
        self.tokenizer = tokenizer
        self.max_length = max_length
        print(f"创建数据集，包含 {len(self.pairs)} 个样本")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src_text, tgt_text = self.pairs[idx]

        src_encoding = self.tokenizer.encode(src_text, max_length=self.max_length)
        tgt_encoding = self.tokenizer.encode(tgt_text, max_length=self.max_length)

        return torch.tensor(src_encoding['input_ids'], dtype=torch.long), torch.tensor(tgt_encoding['input_ids'],
                                                                                       dtype=torch.long)


def load_iwslt_data(data_dir):
    """正确加载IWSLT数据"""
    print(f"正在从 {data_dir} 加载数据集...")

    if not os.path.exists(data_dir):
        print(f"数据集路径不存在: {data_dir}")
        return create_sample_data()

    # IWSLT数据集通常有train.en和train.de文件
    train_en_path = os.path.join(data_dir, "train.tags.de-en.en")
    train_de_path = os.path.join(data_dir, "train.tags.de-en.de")

    if not os.path.exists(train_en_path) or not os.path.exists(train_de_path):
        print("未找到标准的IWSLT训练文件")
        # 查找其他可能的文件
        files = os.listdir(data_dir)
        print(f"目录中的文件: {files}")
        return create_sample_data()

    print(f"找到英文训练文件: {train_en_path}")
    print(f"找到德文训练文件: {train_de_path}")

    try:
        # 读取英文文件
        with open(train_en_path, 'r', encoding='utf-8') as f:
            en_lines = f.readlines()

        # 读取德文文件
        with open(train_de_path, 'r', encoding='utf-8') as f:
            de_lines = f.readlines()

        print(f"英文文件行数: {len(en_lines)}")
        print(f"德文文件行数: {len(de_lines)}")

        # 清洗数据，移除XML标签和空行
        train_src, train_tgt = [], []

        for en_line, de_line in zip(en_lines, de_lines):
            en_line = en_line.strip()
            de_line = de_line.strip()

            # 跳过空行和XML标签行
            if not en_line or not de_line:
                continue
            if en_line.startswith('<') or de_line.startswith('<'):
                continue

            train_src.append(en_line)
            train_tgt.append(de_line)

        print(f"成功加载 {len(train_src)} 个有效翻译对")

        if len(train_src) == 0:
            print("警告: 没有找到有效数据，使用示例数据")
            return create_sample_data()

    except Exception as e:
        print(f"读取文件失败: {e}")
        return create_sample_data()

    # 分割训练集和验证集
    split_idx = int(0.9 * len(train_src))
    val_src = train_src[split_idx:]
    val_tgt = train_tgt[split_idx:]
    train_src = train_src[:split_idx]
    train_tgt = train_tgt[:split_idx]

    print(f"训练集: {len(train_src)} 个样本")
    print(f"验证集: {len(val_src)} 个样本")

    return (train_src, train_tgt), (val_src, val_tgt)


def create_sample_data():
    """创建示例数据"""
    print("创建示例数据用于训练...")

    example_pairs = [
        ("Hello world", "Hallo Welt"),
        ("How are you", "Wie geht es dir"),
        ("Good morning", "Guten Morgen"),
        ("Thank you", "Danke"),
        ("I love programming", "Ich liebe Programmieren"),
        ("The weather is nice", "Das Wetter ist schön"),
        ("What is your name", "Wie ist dein Name"),
        ("This is a test", "Dies ist ein Test"),
        ("Machine learning is interesting", "Maschinelles Lernen ist interessant"),
        ("Have a nice day", "Einen schönen Tag noch")
    ]

    # 扩展数据量
    train_src, train_tgt = [], []
    for _ in range(100):
        for en, de in example_pairs:
            train_src.append(en)
            train_tgt.append(de)

    # 分割训练集和验证集
    split_idx = int(0.8 * len(train_src))
    val_src = train_src[split_idx:]
    val_tgt = train_tgt[split_idx:]
    train_src = train_src[:split_idx]
    train_tgt = train_tgt[:split_idx]

    print(f"创建了 {len(train_src)} 个训练样本和 {len(val_src)} 个验证样本")
    return (train_src, train_tgt), (val_src, val_tgt)


def get_iwslt_dataloaders(batch_size=32, max_length=128, data_dir=None):
    """获取数据加载器"""
    print("初始化本地分词器...")
    tokenizer = SimpleTokenizer(vocab_size=30000)

    print("加载数据集...")
    (train_src, train_tgt), (val_src, val_tgt) = load_iwslt_data(data_dir)

    # 构建词汇表
    print("构建词汇表...")
    all_texts = train_src + train_tgt + val_src + val_tgt
    tokenizer.build_vocab(all_texts)

    # 创建数据集
    train_dataset = TranslationDataset(train_src, train_tgt, tokenizer, max_length)
    val_dataset = TranslationDataset(val_src, val_tgt, tokenizer, max_length)

    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    print(f"数据加载完成: {len(train_loader.dataset)} 训练样本, {len(val_loader.dataset)} 验证样本")
    return train_loader, val_loader, tokenizer