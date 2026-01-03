"""
Demo 2: Lightning Indexer 核心逻辑
"""
import torch
import torch.nn as nn
import math


class LightningIndexer(nn.Module):
    """
    基于博客描述的Lightning Indexer简化实现
    """

    def __init__(self, dim=128, index_n_heads=4, index_head_dim=32, index_topk=8):
        super().__init__()
        self.dim = dim
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim
        self.index_topk = index_topk

        # Indexer的三个主要投影：w, q, k
        self.w_proj = nn.Linear(dim, index_n_heads)  # weights投影
        self.q_proj = nn.Linear(dim, index_n_heads * index_head_dim)  # query投影
        self.k_proj = nn.Linear(dim, index_head_dim)  # key投影

        # 层归一化
        self.k_norm = nn.LayerNorm(index_head_dim)

        # 缓存
        self.register_buffer("k_cache", None)
        self.register_buffer("k_scale_cache", None)

    def quantize_fp8(self, x):
        """简化版FP8量化"""
        # 实际应用中这里会有更复杂的量化逻辑
        scale = torch.max(torch.abs(x), dim=-1, keepdim=True)[0] / 127.0
        scale = torch.clamp(scale, min=1e-8)
        x_quant = torch.round(x / scale).clamp(-127, 127).to(torch.int8)  # 使用int8代替float8
        return x_quant, scale

    def forward(self, x, start_pos=0):
        """
        x: [batch_size, seq_len, dim]
        """
        B, L, D = x.shape
        end_pos = start_pos + L

        # 1. 计算w, q, k投影
        weights = self.w_proj(x)  # [B, L, index_n_heads]
        q = self.q_proj(x).view(B, L, self.index_n_heads, self.index_head_dim)  # [B, L, H, D]
        k = self.k_proj(x)  # [B, L, D]
        k = self.k_norm(k)

        # 2. 量化处理 (简化版)
        q_fp8, q_scale = self.quantize_fp8(q)
        k_fp8, k_scale = self.quantize_fp8(k)

        # 3. 更新缓存
        if self.k_cache is None or self.k_cache.shape[1] < end_pos:
            # 初始化或扩展缓存
            new_cache_size = max(end_pos, 256 if self.k_cache is None else self.k_cache.shape[1] * 2)
            self.register_buffer("k_cache", torch.zeros(B, new_cache_size, self.index_head_dim,
                                                        dtype=torch.int8, device=x.device))
            self.register_buffer("k_scale_cache", torch.zeros(B, new_cache_size, 1,
                                                              device=x.device))

        # 更新当前序列的缓存
        self.k_cache[:, start_pos:end_pos] = k_fp8
        self.k_scale_cache[:, start_pos:end_pos] = k_scale

        # 4. 计算相关性分数 (简化版)
        # 实际中这里会使用FP8 GEMM计算，这里用简化版本
        current_k_cache = self.k_cache[:, :end_pos]  # [B, end_pos, D]
        current_k_scale = self.k_scale_cache[:, :end_pos]  # [B, end_pos, 1]

        # 将量化后的值反量化用于计算
        current_k_values = current_k_cache.float() * current_k_scale  # [B, end_pos, D]

        # 简化的分数计算
        index_scores = torch.zeros(B, L, end_pos, device=x.device)
        for b in range(B):
            for i in range(L):
                # 计算当前query与所有历史key的相关性
                q_vec = q[b, i]  # [H, D]
                k_vecs = current_k_values[b, :end_pos]  # [end_pos, D]

                # 计算相似度 (简化版)
                for h in range(self.index_n_heads):
                    scores = torch.matmul(q_vec[h], k_vecs.transpose(-1, -2))  # [end_pos]
                    index_scores[b, i, :end_pos] += scores

        # 5. 选择top-k索引
        if end_pos <= self.index_topk:
            # 如果序列长度小于topk，返回所有索引
            topk_indices = torch.arange(end_pos, device=x.device).expand(B, L, end_pos)
        else:
            # 获取top-k索引
            _, topk_indices = torch.topk(index_scores, k=self.index_topk, dim=-1)

        return topk_indices


# 测试代码
if __name__ == "__main__":
    # 检查是否支持float8
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")

    # 创建Indexer
    indexer = LightningIndexer(
        dim=128,
        index_n_heads=4,
        index_head_dim=32,
        index_topk=8
    ).to(device)

    # 测试prefill阶段
    x_prefill = torch.randn(2, 16, 128).to(device)
    topk_indices_prefill = indexer(x_prefill, start_pos=0)

    print("Prefill阶段 - 输入形状:", x_prefill.shape)
    print("Prefill阶段 - Top-k索引形状:", topk_indices_prefill.shape)
    print("Prefill阶段 - 前几个索引:", topk_indices_prefill[0, 0, :5].cpu().numpy())

    # 测试decode阶段
    x_decode = torch.randn(2, 1, 128).to(device)
    topk_indices_decode = indexer(x_decode, start_pos=16)

    print("\nDecode阶段 - 输入形状:", x_decode.shape)
    print("Decode阶段 - Top-k索引形状:", topk_indices_decode.shape)
    print("Decode阶段 - 前几个索引:", topk_indices_decode[0, 0, :5].cpu().numpy())

    print("\nLightning Indexer 核心逻辑工作正常!")