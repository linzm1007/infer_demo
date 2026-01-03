"""
Demo 3: 完整的MLA + Indexer 简化工作流
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple
from demo02 import LightningIndexer


class RMSNorm(nn.Module):
    """RMS归一化层"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return output * self.weight


class MLAWithIndexer(nn.Module):
    """
    简化的MLA (Multi-Head Latent Attention) + Indexer实现
    基于博客中的架构描述
    """

    def __init__(
            self,
            dim: int = 128,
            n_heads: int = 8,
            q_lora_rank: int = 64,
            kv_lora_rank: int = 32,
            qk_nope_head_dim: int = 16,
            qk_rope_head_dim: int = 8,
            v_head_dim: int = 16,
            index_n_heads: int = 4,
            index_head_dim: int = 32,
            index_topk: int = 8,
            max_seq_len: int = 256
    ):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.index_topk = index_topk
        self.max_seq_len = max_seq_len

        # MLA组件
        self.wq_a = nn.Linear(dim, q_lora_rank)
        self.q_norm = RMSNorm(q_lora_rank)
        self.wq_b = nn.Linear(q_lora_rank, n_heads * self.qk_head_dim)

        self.wkv_a = nn.Linear(dim, kv_lora_rank + qk_rope_head_dim)
        self.kv_norm = RMSNorm(kv_lora_rank)
        self.wkv_b = nn.Linear(kv_lora_rank, n_heads * (qk_nope_head_dim + v_head_dim))

        self.wo = nn.Linear(n_heads * v_head_dim, dim)

        # Indexer组件
        self.indexer = LightningIndexer(
            dim=dim,
            index_n_heads=index_n_heads,
            index_head_dim=index_head_dim,
            index_topk=index_topk
        )

        # KV缓存
        self.register_buffer("kv_cache", None)
        self.register_buffer("pe_cache", None)

        # RoPE频率
        self.freqs_cis = self._precompute_freqs_cis(max_seq_len, qk_rope_head_dim)

    def _precompute_freqs_cis(self, seq_len: int, dim: int) -> torch.Tensor:
        """预计算RoPE频率"""
        theta = 10000.0
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
        t = torch.arange(seq_len)
        freqs = torch.outer(t, freqs).float()
        freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
        return freqs_cis

    def _apply_rotary_emb(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        """应用旋转位置编码"""
        x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        freqs_cis = freqs_cis.view(1, x_complex.shape[1], 1, x_complex.shape[-1])
        x_rotated = torch.view_as_real(x_complex * freqs_cis).flatten(3)
        return x_rotated.type_as(x)

    def forward(
            self,
            x: torch.Tensor,
            start_pos: int = 0,
            mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        x: [batch_size, seq_len, dim]
        start_pos: 序列起始位置
        mask: 注意力掩码
        """
        B, L, D = x.shape
        end_pos = start_pos + L

        # 1. 计算query
        qr = self.q_norm(self.wq_a(x))  # [B, L, q_lora_rank]
        q = self.wq_b(qr)  # [B, L, n_heads * qk_head_dim]
        q = q.view(B, L, self.n_heads, self.qk_head_dim)

        # 分离nope和rope部分
        q_nope = q[..., :self.qk_nope_head_dim]
        q_pe = q[..., self.qk_nope_head_dim:]

        # 应用RoPE
        if self.freqs_cis.device != x.device:
            self.freqs_cis = self.freqs_cis.to(x.device)

        freqs_cis_current = self.freqs_cis[start_pos:end_pos]
        q_pe = self._apply_rotary_emb(q_pe, freqs_cis_current)

        # 2. 计算key和value
        kv = self.wkv_a(x)  # [B, L, kv_lora_rank + qk_rope_head_dim]
        kv, k_pe = torch.split(kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv = self.kv_norm(kv)

        # 应用RoPE到key
        k_pe = k_pe.unsqueeze(2)  # [B, L, 1, qk_rope_head_dim]
        k_pe = self._apply_rotary_emb(k_pe, freqs_cis_current)
        k_pe = k_pe.squeeze(2)

        # 3. 更新缓存
        if self.kv_cache is None or self.kv_cache.shape[1] < self.max_seq_len:
            self.register_buffer("kv_cache", torch.zeros(B, self.max_seq_len, self.kv_lora_rank, device=x.device))
            self.register_buffer("pe_cache", torch.zeros(B, self.max_seq_len, self.qk_rope_head_dim, device=x.device))

        self.kv_cache[:, start_pos:end_pos] = kv
        self.pe_cache[:, start_pos:end_pos] = k_pe

        # 4. 计算Indexer的top-k索引
        topk_indices = self.indexer(x, start_pos=start_pos)

        # 5. 构建稀疏掩码
        if mask is not None:
            index_mask = torch.full((B, L, end_pos), float('-inf'), device=x.device)
            # 确保topk_indices的形状正确
            if topk_indices.dim() == 3 and topk_indices.shape[1] == L:
                # Prefill阶段
                for b in range(B):
                    for i in range(L):
                        indices = topk_indices[b, i, :min(self.index_topk, end_pos)]
                        index_mask[b, i, indices] = 0
            else:
                # Decode阶段
                for b in range(B):
                    indices = topk_indices[b, 0, :min(self.index_topk, end_pos)]
                    index_mask[b, :, indices] = 0

            # 合并原始掩码和稀疏掩码
            combined_mask = mask + index_mask if mask is not None else index_mask
        else:
            combined_mask = None

        # 6. 计算注意力
        # 简化版：先计算完整的QK，然后应用稀疏掩码
        kv_proj = self.wkv_b(kv)  # [B, L, n_heads * (qk_nope_head_dim + v_head_dim)]
        kv_proj = kv_proj.view(B, L, self.n_heads, self.qk_nope_head_dim + self.v_head_dim)
        k_nope, v = torch.split(kv_proj, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        # 组合key
        k_pe_expanded = k_pe.unsqueeze(2).expand(-1, -1, self.n_heads, -1)
        k = torch.cat([k_nope, k_pe_expanded], dim=-1)

        # 计算注意力分数
        q_combined = torch.cat([q_nope, q_pe], dim=-1)
        attn_scores = torch.einsum('bqhd,bkhd->bqhk', q_combined, k) / math.sqrt(self.qk_head_dim)

        if combined_mask is not None:
            attn_scores = attn_scores + combined_mask.unsqueeze(2)

        attn_probs = F.softmax(attn_scores, dim=-1)

        # 7. 计算输出
        output = torch.einsum('bqhv,bkhd->bqhd', attn_probs, v)
        output = output.reshape(B, L, -1)
        output = self.wo(output)

        return output


# 测试完整工作流
if __name__ == "__main__":
    # 设置设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")

    # 创建模型
    model = MLAWithIndexer(
        dim=128,
        n_heads=4,
        q_lora_rank=64,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        index_n_heads=2,
        index_head_dim=32,
        index_topk=8,
        max_seq_len=128
    ).to(device)

    # 测试prefill阶段
    print("\n=== 测试 Prefill 阶段 ===")
    x_prefill = torch.randn(2, 16, 128).to(device)

    # 创建因果掩码
    seq_len = x_prefill.shape[1]
    mask_prefill = torch.triu(torch.ones(seq_len, seq_len, device=device) * float('-inf'), diagonal=1)

    output_prefill = model(x_prefill, start_pos=0, mask=mask_prefill)
    print(f"Prefill输入形状: {x_prefill.shape}")
    print(f"Prefill输出形状: {output_prefill.shape}")

    # 测试decode阶段
    print("\n=== 测试 Decode 阶段 ===")
    x_decode = torch.randn(2, 1, 128).to(device)

    # Decode阶段的掩码 (只关注历史token)
    current_seq_len = 16 + 1  # 16个历史 + 1个当前
    mask_decode = torch.triu(torch.ones(1, current_seq_len, device=device) * float('-inf'), diagonal=1)

    output_decode = model(x_decode, start_pos=16, mask=mask_decode)
    print(f"Decode输入形状: {x_decode.shape}")
    print(f"Decode输出形状: {output_decode.shape}")

    # 测试长序列性能
    print("\n=== 测试长序列性能 ===")
    x_long = torch.randn(1, 64, 128).to(device)
    seq_len_long = x_long.shape[1]
    mask_long = torch.triu(torch.ones(seq_len_long, seq_len_long, device=device) * float('-inf'), diagonal=1)

    with torch.no_grad():
        output_long = model(x_long, start_pos=0, mask=mask_long)

    print(f"长序列输入形状: {x_long.shape}")
    print(f"长序列输出形状: {output_long.shape}")
    print("MLA + Indexer 完整工作流测试成功!")
