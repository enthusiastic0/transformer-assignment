import torch

class Config:
    # 模型参数
    d_model = 256
    num_heads = 8
    d_ff = 1024
    num_layers = 3
    dropout = 0.1
    max_seq_len = 128

    # 训练参数
    batch_size = 32
    learning_rate = 1e-4
    num_epochs = 20
    warmup_steps = 1000
    max_grad_norm = 1.0
    patience = 5

    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 路径
    checkpoint_dir = '/root/autodl-tmp/transformer-assignment/checkpoints'
    results_dir = '/root/autodl-tmp/transformer-assignment/results'
    data_dir = '/root/iwslt2017'

    # 分词器
    vocab_size = 30000
    pad_token_id = 0

    @property
    def total_steps(self):
        return self.num_epochs * 1000

    def __str__(self):
        return f"Config: d_model={self.d_model}, heads={self.num_heads}, layers={self.num_layers}, batch_size={self.batch_size}"