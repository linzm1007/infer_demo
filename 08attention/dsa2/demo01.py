"""
Demo 1: 基础稀疏注意力机制
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SimpleSparseAttention(nn.Module):
    """
    简化的稀疏注意力机制demo，展示DSA核心思想
    """

    def __init__(self, dim=128, num_heads=4, topk=8):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.topk = topk

        # 简化的QKV投影
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x, mask=None):
        """
        x: [batch_size, seq_len, dim]
        """
        B, L, D = x.shape

        # 计算Q, K, V
        q = self.q_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)  # [B, num_heads, L, head_dim]
        k = self.k_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)  # [B, num_heads, L, head_dim]
        v = self.v_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)  # [B, num_heads, L, head_dim]

        # 计算注意力分数
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B, num_heads, L, L]

        if mask is not None:
            # 确保mask的维度与attn_scores匹配
            # mask shape: [L, L] -> [1, 1, L, L] -> [B, num_heads, L, L]
            mask = mask.unsqueeze(0).unsqueeze(0).expand(B, self.num_heads, L, L)
            attn_scores = attn_scores + mask

        # 应用稀疏选择 - 只保留每个query的top-k key
        if L > self.topk:
            # 获取top-k索引
            topk_scores, topk_indices = torch.topk(attn_scores, k=min(self.topk, L), dim=-1)

            # 创建稀疏注意力矩阵
            sparse_attn = torch.full_like(attn_scores, float('-inf'))
            sparse_attn.scatter_(-1, topk_indices, topk_scores)
            attn_scores = sparse_attn

        # 应用softmax
        attn_probs = F.softmax(attn_scores, dim=-1)

        # 计算输出
        output = torch.matmul(attn_probs, v)  # [B, num_heads, L, head_dim]
        output = output.transpose(1, 2).contiguous().view(B, L, D)  # [B, L, D]
        output = self.out_proj(output)

        return output


# 测试代码
if __name__ == "__main__":
    # 创建模型
    model = SimpleSparseAttention(dim=128, num_heads=4, topk=8)

    # 创建随机输入 [batch_size, seq_len, dim]
    x = torch.randn(2, 16, 128)

    # 创建因果掩码
    seq_len = x.shape[1]
    mask = torch.triu(torch.ones(seq_len, seq_len) * float('-inf'), diagonal=1)

    # 前向传播
    output = model(x, mask)

    print("输入形状:", x.shape)
    print("输出形状:", output.shape)
    print("稀疏注意力机制工作正常!")
