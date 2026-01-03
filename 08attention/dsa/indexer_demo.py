"""
1. Lightning Indexer 基础实现 (indexer_demo.py)
"""
import torch
import torch.nn as nn
import math
import numpy as np


class LightningIndexer(nn.Module):
    """Lightning Indexer 模块简化实现"""

    def __init__(self, dim=7168, index_n_heads=64, index_head_dim=128, q_lora_rank=1536,
                 qk_rope_head_dim=64, index_topk=2048, dtype=torch.float16):
        super().__init__()
        self.dim = dim
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim
        self.q_lora_rank = q_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.index_topk = index_topk
        self.dtype = dtype

        # 线性投影层
        self.wq_b = nn.Linear(self.q_lora_rank, self.index_n_heads * self.index_head_dim, dtype=dtype)
        self.wk = nn.Linear(self.dim, self.index_head_dim, dtype=dtype)
        self.weights_proj = nn.Linear(self.dim, self.index_n_heads, dtype=dtype)

        # LayerNorm
        self.k_norm = nn.LayerNorm(self.index_head_dim, dtype=dtype)

        # 缓存
        self.register_buffer("k_cache", None)
        self.register_buffer("k_scale_cache", None)

        # 缩放因子
        self.softmax_scale = self.index_head_dim ** -0.5

    def _apply_rotary_emb(self, x, seq_len, device):
        """彻底修复的旋转位置编码实现"""
        # 确保输入x的形状正确
        # x 形状应为 [batch_size, seq_len, num_heads, head_dim] 或 [batch_size, seq_len, head_dim]
        batch_size = x.shape[0]

        # 1. 创建位置编码 - 确保形状为 [seq_len]
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        theta = positions * 0.1  # 简化的频率

        # 2. 计算cos和sin - 形状为 [seq_len]
        cos_val = torch.cos(theta)  # [seq_len]
        sin_val = torch.sin(theta)  # [seq_len]

        # 3. 处理x的形状
        if x.dim() == 4:
            # [batch_size, seq_len, num_heads, head_dim]
            # 重塑为 [batch_size * num_heads, seq_len, head_dim]
            batch_size, seq_len_x, num_heads, head_dim = x.shape
            x_reshaped = x.permute(0, 2, 1, 3).reshape(batch_size * num_heads, seq_len_x, head_dim)
        elif x.dim() == 3:
            # [batch_size, seq_len, head_dim]
            x_reshaped = x.view(batch_size, seq_len, -1)
        else:
            raise ValueError(f"Unsupported input dimension: {x.dim()}")

        # 4. 拆分需要应用RoPE的部分
        x_pe = x_reshaped[..., :self.qk_rope_head_dim]
        x_nope = x_reshaped[..., self.qk_rope_head_dim:]

        # 5. 确保维度匹配
        # x_pe: [total_heads, seq_len, rope_dim]
        # cos_val, sin_val: [seq_len] -> 需要扩展为 [1, seq_len, 1]
        cos_expanded = cos_val.view(1, seq_len, 1)  # [1, seq_len, 1]
        sin_expanded = sin_val.view(1, seq_len, 1)  # [1, seq_len, 1]

        # 6. 应用旋转 - 确保维度匹配
        x_rotated = torch.zeros_like(x_pe)

        # 处理偶数索引
        x_rotated[..., 0::2] = (
                x_pe[..., 0::2] * cos_expanded -
                x_pe[..., 1::2] * sin_expanded
        )

        # 处理奇数索引
        x_rotated[..., 1::2] = (
                x_pe[..., 0::2] * sin_expanded +
                x_pe[..., 1::2] * cos_expanded
        )

        # 7. 恢复原始形状
        if x.dim() == 4:
            # 恢复为 [batch_size, seq_len, num_heads, head_dim]
            x_rotated_full = torch.cat([x_rotated, x_nope], dim=-1)
            x_rotated_full = x_rotated_full.view(batch_size, num_heads, seq_len, -1)
            x_rotated_full = x_rotated_full.permute(0, 2, 1, 3)
        else:
            x_rotated_full = torch.cat([x_rotated, x_nope], dim=-1)
            x_rotated_full = x_rotated_full.view_as(x)

        return x_rotated_full

    def _quantize_fp8(self, x, block_size=64):
        """简化FP8量化"""
        scale = torch.max(torch.abs(x)) / 127.0
        scale = torch.clamp(scale, min=1e-8)
        x_quant = (x / scale).round().clamp(-127, 127).to(torch.int8)
        return x_quant, scale

    def forward(self, x, qr, start_pos=0, mask=None):
        """
        Indexer前向传播
        Args:
            x: 输入张量 [batch_size, seq_len, dim]
            qr: Q的低秩表示 [batch_size, seq_len, q_lora_rank]
            start_pos: 起始位置
            mask: 注意力掩码
        """
        bsz, seqlen, _ = x.size()
        end_pos = start_pos + seqlen
        device = x.device

        # 1. 计算Q
        q = self.wq_b(qr)  # [bsz, seqlen, index_n_heads * index_head_dim]
        q = q.view(bsz, seqlen, self.index_n_heads, self.index_head_dim)

        # 应用RoPE到Q - 确保形状正确
        q = self._apply_rotary_emb(q, seqlen, device)
        print(f"RoPE后Q的形状: {q.shape}")

        # 2. 计算K
        k = self.wk(x)  # [bsz, seqlen, index_head_dim]
        k = self.k_norm(k)

        # 应用RoPE到K - 确保k的形状正确
        k_pe = k[..., :self.qk_rope_head_dim]
        k_nope = k[..., self.qk_rope_head_dim:]

        # 为k_pe添加头维度以便应用RoPE
        k_pe_expanded = k_pe.unsqueeze(2)  # [bsz, seqlen, 1, rope_dim]
        k_pe_rotated = self._apply_rotary_emb(k_pe_expanded, seqlen, device)
        k_pe_rotated = k_pe_rotated.squeeze(2)  # 移除头维度

        # 重新组合k
        k = torch.cat([k_pe_rotated, k_nope], dim=-1)
        print(f"RoPE后K的形状: {k.shape}")

        # 3. 量化Q和K
        q_fp8, q_scale = self._quantize_fp8(q)
        k_fp8, k_scale = self._quantize_fp8(k)

        # 4. 更新K缓存
        if self.k_cache is None:
            max_seq_len = 8192  # 模拟最大序列长度
            self.register_buffer("k_cache",
                                 torch.zeros(bsz, max_seq_len, self.index_head_dim, dtype=torch.int8, device=device))
            self.register_buffer("k_scale_cache", torch.zeros(bsz, max_seq_len, dtype=torch.float32, device=device))

        # 保存K缓存 (简化版)
        if end_pos > self.k_cache.shape[1]:
            # 扩展缓存
            new_max_seq_len = max(end_pos, self.k_cache.shape[1] * 2)
            new_k_cache = torch.zeros(bsz, new_max_seq_len, self.index_head_dim, dtype=torch.int8, device=device)
            new_k_scale_cache = torch.zeros(bsz, new_max_seq_len, dtype=torch.float32, device=device)
            new_k_cache[:, :self.k_cache.shape[1]] = self.k_cache
            new_k_scale_cache[:, :self.k_cache.shape[1]] = self.k_scale_cache
            self.k_cache = new_k_cache
            self.k_scale_cache = new_k_scale_cache

        self.k_cache[:, start_pos:end_pos] = k_fp8
        self.k_scale_cache[:, start_pos:end_pos] = k_scale

        # 5. 计算权重
        weights = self.weights_proj(x) * self.index_n_heads ** -0.5  # [bsz, seqlen, index_n_heads]
        weights = weights.unsqueeze(-1).unsqueeze(-1) * q_scale.unsqueeze(-1) * self.softmax_scale

        # 6. 计算Index分数 (简化版)
        k_cache_used = self.k_cache[:, :end_pos]
        k_scale_cache_used = self.k_scale_cache[:, :end_pos]

        # 简化的分数计算
        index_score = torch.zeros(bsz, seqlen, end_pos, device=device)

        # 为每个样本计算
        for b in range(bsz):
            # 获取当前batch的数据
            q_batch = q_fp8[b].float()  # [seqlen, index_n_heads, index_head_dim]
            k_cache_batch = k_cache_used[b].float()  # [end_pos, index_head_dim]
            weights_batch = weights[b]  # [seqlen, index_n_heads, 1, 1]
            k_scale_batch = k_scale_cache_used[b, :end_pos]  # [end_pos]

            # 为每个头计算
            for h in range(self.index_n_heads):
                q_head = q_batch[:, h]  # [seqlen, index_head_dim]
                # 计算QK^T
                score = torch.matmul(q_head, k_cache_batch.transpose(-1, -2))  # [seqlen, end_pos]
                # 应用权重和缩放
                weighted_score = score * weights_batch[:, h, 0, 0].unsqueeze(-1) * k_scale_batch.unsqueeze(0)
                index_score[b] += weighted_score

        # 7. 应用掩码和Top-k选择
        if mask is not None:
            # 确保mask形状正确
            if mask.dim() == 2:
                mask = mask.unsqueeze(0)  # [1, seqlen, end_pos]
            mask = mask.to(device)
            index_score = index_score + mask

        # 获取Top-k索引
        topk_val = min(self.index_topk, end_pos)
        topk_scores, topk_indices = torch.topk(index_score, topk_val, dim=-1)

        return topk_indices, index_score


def demo_indexer():
    """Indexer模块演示"""
    print("=== Lightning Indexer 演示 ===")

    # 配置参数 (使用DeepSeek-V3.2-Exp的部分配置)
    batch_size = 2
    seq_len = 128
    dim = 256  # 简化维度
    q_lora_rank = 64
    index_n_heads = 8
    index_head_dim = 32
    qk_rope_head_dim = 16

    # 创建Indexer
    indexer = LightningIndexer(
        dim=dim,
        index_n_heads=index_n_heads,
        index_head_dim=index_head_dim,
        q_lora_rank=q_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        index_topk=64,  # 简化topk
        dtype=torch.float16
    ).to('cuda' if torch.cuda.is_available() else 'cpu')

    device = indexer.k_norm.weight.device

    # 创建随机输入
    x = torch.randn(batch_size, seq_len, dim, dtype=torch.float16, device=device)
    qr = torch.randn(batch_size, seq_len, q_lora_rank, dtype=torch.float16, device=device)

    # 创建因果掩码
    mask = torch.full((batch_size, seq_len, seq_len), float('-inf'), device=device)
    mask = torch.triu(mask, diagonal=1)

    print("开始前向传播...")
    topk_indices, index_scores = indexer(x, qr, start_pos=0, mask=mask)

    print("\n演示完成! 结果:")
    print(f"Top-k索引形状: {topk_indices.shape}")
    print(f"Index分数形状: {index_scores.shape}")


if __name__ == "__main__":
    # 设置随机种子确保结果可重现
    torch.manual_seed(42)

    # 检查CUDA可用性
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 检查PyTorch版本
    print(f"PyTorch版本: {torch.__version__}")

    # 运行演示
    demo_indexer()
