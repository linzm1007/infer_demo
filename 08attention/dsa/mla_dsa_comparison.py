import torch
import torch.nn as nn
import time
import matplotlib.pyplot as plt
import numpy as np


class MLALayer(nn.Module):
    """MLA (Multi-Head Latent Attention) 简化实现"""

    def __init__(self, dim=256, n_heads=8, q_lora_rank=64, kv_lora_rank=64,
                 qk_nope_head_dim=16, qk_rope_head_dim=16, v_head_dim=32, dtype=torch.float16):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim

        # 投影层
        self.wq_a = nn.Linear(dim, q_lora_rank, dtype=dtype)
        self.q_norm = nn.LayerNorm(q_lora_rank, dtype=dtype)
        self.wq_b = nn.Linear(q_lora_rank, n_heads * self.qk_head_dim, dtype=dtype)

        self.wkv_a = nn.Linear(dim, kv_lora_rank + qk_rope_head_dim, dtype=dtype)
        self.kv_norm = nn.LayerNorm(kv_lora_rank, dtype=dtype)
        self.wkv_b = nn.Linear(kv_lora_rank, n_heads * (qk_nope_head_dim + v_head_dim), dtype=dtype)

        self.wo = nn.Linear(n_heads * v_head_dim, dim, dtype=dtype)

        # 缓存
        self.register_buffer("kv_cache", None)
        self.register_buffer("pe_cache", None)

        # 缩放因子
        self.softmax_scale = self.qk_head_dim ** -0.5

    def _apply_rotary_emb(self, x, seq_len):
        """Corrected rotary position embedding implementation"""
        device = x.device
        # x shape: [bsz, seq_len, head_dim] or [bsz, seq_len, n_heads, head_dim]

        # Create position indices
        positions = torch.arange(seq_len, device=device)

        # Standard RoPE frequency calculation
        head_dim = x.shape[-1]
        inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
        sinusoid_inp = torch.outer(positions.float(), inv_freq)  # [seq_len, head_dim/2]

        cos_val = torch.cos(sinusoid_inp)
        sin_val = torch.sin(sinusoid_inp)

        # Reshape for proper broadcasting
        if x.dim() == 3:  # [bsz, seq_len, head_dim]
            cos_val = cos_val[None, :, :]  # [1, seq_len, head_dim/2]
            sin_val = sin_val[None, :, :]
        elif x.dim() == 4:  # [bsz, seq_len, n_heads, head_dim]
            cos_val = cos_val[None, :, None, :]  # [1, seq_len, 1, head_dim/2]
            sin_val = sin_val[None, :, None, :]

        # Split into even and odd dimensions
        x1 = x[..., 0::2]  # even indices
        x2 = x[..., 1::2]  # odd indices

        # Apply rotation
        x_rotated = torch.zeros_like(x)
        x_rotated[..., 0::2] = x1 * cos_val - x2 * sin_val
        x_rotated[..., 1::2] = x1 * sin_val + x2 * cos_val

        return x_rotated

    def forward(self, x, start_pos=0, is_prefill=True):
        bsz, seqlen, _ = x.size()
        end_pos = start_pos + seqlen

        # 1. 计算Q
        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr)
        q = q.view(bsz, seqlen, self.n_heads, self.qk_head_dim)

        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        # Apply rotary embedding to q_pe - now handles dimensions correctly
        q_pe = self._apply_rotary_emb(q_pe, seqlen)

        # 2. 计算KV
        kv = self.wkv_a(x)
        kv_proj, k_pe = torch.split(kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_proj = self.kv_norm(kv_proj)

        # Apply rotary embedding to k_pe - ensure proper dimensions
        # First, reshape k_pe to [bsz, seqlen, qk_rope_head_dim] for RoPE
        k_pe = k_pe.view(bsz, seqlen, self.qk_rope_head_dim)
        k_pe = self._apply_rotary_emb(k_pe, seqlen)

        # 3. 更新缓存
        if self.kv_cache is None or self.kv_cache.size(1) < end_pos:
            max_seq_len = max(8192, end_pos + 128)  # Ensure cache is large enough
            self.register_buffer("kv_cache",
                                 torch.zeros(bsz, max_seq_len, self.kv_lora_rank, dtype=x.dtype, device=x.device))
            self.register_buffer("pe_cache",
                                 torch.zeros(bsz, max_seq_len, self.qk_rope_head_dim, dtype=x.dtype, device=x.device))

        self.kv_cache[:, start_pos:end_pos] = kv_proj
        self.pe_cache[:, start_pos:end_pos] = k_pe

        # 4. 计算注意力
        if is_prefill:
            # Prefill阶段: 使用完整序列
            kv = self.wkv_b(kv_proj)
            kv = kv.view(bsz, seqlen, self.n_heads, self.qk_nope_head_dim + self.v_head_dim)
            k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)

            # Properly expand k_pe to match head dimension
            k_pe_expanded = k_pe.unsqueeze(2).expand(-1, -1, self.n_heads, -1)
            k = torch.cat([k_nope, k_pe_expanded], dim=-1)

            # 计算注意力分数 - 确保转换为 float 类型
            q_float = torch.cat([q_nope, q_pe], dim=-1).float()
            k_float = k.float()
            scores = torch.einsum("bshd,bthd->bsht", q_float, k_float) * self.softmax_scale

            # 因果掩码 - 修正形状匹配问题
            mask = torch.triu(torch.ones(seqlen, seqlen, device=x.device), diagonal=1).bool()
            # scores shape: [bsz, seqlen, n_heads, seqlen]
            # mask shape: [seqlen, seqlen] -> [1, seqlen, 1, seqlen] for broadcasting
            scores = scores.masked_fill(mask[None, :, None, :], float('-inf'))

            # 计算注意力权重和输出
            weights = torch.softmax(scores, dim=-1)
            output = torch.einsum("bsht,bthd->bshd", weights, v.float()).to(x.dtype)
        else:
            # Decode阶段: 只处理当前token
            kv_b = self.wkv_b.weight.view(self.n_heads, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank)

            # 计算Q的nope部分 - 确保转换为 float 类型
            q_nope_proj = torch.einsum("bshd,hdc->bshc", q_nope.float(), kv_b[:, :self.qk_nope_head_dim].float())

            # 计算注意力分数
            kv_cache_used = self.kv_cache[:, :end_pos]
            pe_cache_used = self.pe_cache[:, :end_pos]

            # Properly expand pe_cache for attention calculation
            pe_cache_used_expanded = pe_cache_used.unsqueeze(2).expand(-1, -1, self.n_heads, -1)

            scores_nope = torch.einsum("bshc,btc->bsht", q_nope_proj, kv_cache_used.float())
            scores_pe = torch.einsum("bshr,bthr->bsht", q_pe.float(), pe_cache_used_expanded.float())
            scores = (scores_nope + scores_pe) * self.softmax_scale

            # 因果掩码 (修正) - 修正形状匹配问题
            # 在decode阶段，我们只计算当前token对所有缓存token的注意力
            # mask shape: [end_pos, end_pos]
            # 我们只需要最后seqlen行，对应当前query对所有key的attention
            mask = torch.triu(torch.ones(end_pos, end_pos, device=x.device), diagonal=1).bool()
            # 取最后seqlen行: [seqlen, end_pos]
            mask_for_decode = mask[-seqlen:, :end_pos]  # [1, 257] if seqlen=1, end_pos=257
            # 扩展以匹配scores的形状 [bsz, seqlen, n_heads, end_pos]
            scores = scores.masked_fill(mask_for_decode[None, :, None, :], float('-inf'))

            # 计算注意力权重和输出
            weights = torch.softmax(scores, dim=-1)
            # 修正：确保 weights 转换为 float 类型用于 einsum
            context = torch.einsum("bsht,btc->bshc", weights.float(), kv_cache_used.float())

            # Decode阶段：从context计算V的投影
            # context shape: [bsz, seqlen, self.n_heads, self.kv_lora_rank]
            # 需要从kv_b中获取V的投影权重
            v_proj_weights = kv_b[:, self.qk_nope_head_dim:self.qk_nope_head_dim + self.v_head_dim,
                             :]  # [n_heads, v_head_dim, kv_lora_rank]
            # 计算V的输出: [bsz, seqlen, n_heads, v_head_dim] = einsum([bsz, seqlen, n_heads, kv_lora_rank], [n_heads, v_head_dim, kv_lora_rank])
            # 转置v_proj_weights使最后两维变为[kv_lora_rank, v_head_dim]以匹配context的最后一个维度
            output = torch.einsum("bshk,hkv->bshv", context, v_proj_weights.transpose(-2, -1).float()).to(x.dtype)

        # 5. 投影输出
        output = output.reshape(bsz, seqlen, -1)
        output = self.wo(output)

        return output


class DSALayer(nn.Module):
    """DSA (DeepSeek Sparse Attention) 简化实现，基于MLA + Indexer"""

    def __init__(self, dim=256, n_heads=8, q_lora_rank=64, kv_lora_rank=64,
                 qk_nope_head_dim=16, qk_rope_head_dim=16, v_head_dim=32,
                 index_n_heads=4, index_head_dim=32, index_topk=64, dtype=torch.float16):
        super().__init__()
        # MLA部分
        self.mla = MLALayer(
            dim=dim, n_heads=n_heads, q_lora_rank=q_lora_rank, kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=qk_nope_head_dim, qk_rope_head_dim=qk_rope_head_dim, v_head_dim=v_head_dim,
            dtype=dtype
        )

        # Indexer部分 (简化实现，因为没有 indexer_demo 模块)
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim
        self.index_topk = index_topk

        # 创建一个简单的 indexer 替代方案
        self.index_proj = nn.Linear(dim, index_n_heads * index_head_dim, dtype=dtype)
        self.index_norm = nn.LayerNorm(index_head_dim, dtype=dtype)

    def _get_topk_indices(self, x, start_pos, mask=None):
        """简化版 indexer 实现"""
        bsz, seqlen, _ = x.shape
        end_pos = start_pos + seqlen

        # 计算 query 表示
        index_q = self.index_proj(x)
        index_q = index_q.view(bsz, seqlen, self.index_n_heads, self.index_head_dim)
        index_q = self.index_norm(index_q)

        # 简化的相似度计算 (使用随机或基于内容的索引)
        # 这里我们使用一个简化的策略：选择最近的 topk 位置
        if end_pos <= self.index_topk:
            return None  # 不需要稀疏化

        # 创建 topk 索引 (简化：选择最后 index_topk 个位置)
        topk_indices = torch.zeros(bsz, seqlen, self.index_topk, dtype=torch.long, device=x.device)

        for b in range(bsz):
            for s in range(seqlen):
                current_pos = start_pos + s
                # 选择最近的 index_topk 个位置 (包括当前位置)
                if current_pos < self.index_topk:
                    indices = torch.arange(current_pos + 1, device=x.device)
                else:
                    indices = torch.arange(current_pos - self.index_topk + 1, current_pos + 1, device=x.device)

                topk_indices[b, s, :len(indices)] = indices

        return topk_indices

    def forward(self, x, start_pos=0, is_prefill=True):
        bsz, seqlen, _ = x.size()
        end_pos = start_pos + seqlen

        # 1. 先计算MLA的QR (Q的低秩表示)
        qr = self.mla.q_norm(self.mla.wq_a(x))

        # 2. 使用Indexer获取Top-k索引
        if end_pos > self.index_topk:  # 只有当序列长度超过topk时才使用稀疏注意力
            # 获取Top-k索引
            topk_indices = self._get_topk_indices(x, start_pos)
        else:
            # 序列较短，直接使用完整注意力
            topk_indices = None

        # 3. 根据Top-k索引修改MLA的注意力计算
        if topk_indices is not None:
            # 保存原始缓存
            original_kv_cache = self.mla.kv_cache.clone() if self.mla.kv_cache is not None else None
            original_pe_cache = self.mla.pe_cache.clone() if self.mla.pe_cache is not None else None

            # 创建稀疏缓存 (仅保留Top-k位置)
            if self.mla.kv_cache is not None and end_pos > self.index_topk:
                # 简化的稀疏缓存实现
                max_seq_len = self.mla.kv_cache.size(1)
                sparse_kv_cache = torch.zeros_like(self.mla.kv_cache)
                sparse_pe_cache = torch.zeros_like(self.mla.pe_cache)

                # 只保留最后 index_topk 个位置 (简化策略)
                recent_indices = torch.arange(end_pos - self.index_topk, end_pos, device=x.device)

                for b in range(bsz):
                    sparse_kv_cache[b, :self.index_topk] = self.mla.kv_cache[b, recent_indices]
                    sparse_pe_cache[b, :self.index_topk] = self.mla.pe_cache[b, recent_indices]

                # 临时替换缓存
                self.mla.kv_cache = sparse_kv_cache
                self.mla.pe_cache = sparse_pe_cache

            # 计算稀疏注意力
            output = self.mla(x, start_pos, is_prefill)

            # 恢复原始缓存
            if original_kv_cache is not None:
                self.mla.kv_cache = original_kv_cache
                self.mla.pe_cache = original_pe_cache

            return output
        else:
            # 使用完整MLA
            return self.mla(x, start_pos, is_prefill)


def benchmark_attention_layers():
    """比较MLA和DSA在不同序列长度下的性能"""
    print("=== MLA vs DSA 性能对比 ===")

    # 配置参数
    batch_size = 1
    dim = 256
    n_heads = 8
    q_lora_rank = 64
    kv_lora_rank = 64
    qk_nope_head_dim = 16
    qk_rope_head_dim = 16
    v_head_dim = 32
    index_n_heads = 4
    index_head_dim = 32
    index_topk = 64

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 创建层
    mla_layer = MLALayer(
        dim=dim, n_heads=n_heads, q_lora_rank=q_lora_rank, kv_lora_rank=kv_lora_rank,
        qk_nope_head_dim=qk_nope_head_dim, qk_rope_head_dim=qk_rope_head_dim, v_head_dim=v_head_dim,
        dtype=torch.float16
    ).to(device)

    dsa_layer = DSALayer(
        dim=dim, n_heads=n_heads, q_lora_rank=q_lora_rank, kv_lora_rank=kv_lora_rank,
        qk_nope_head_dim=qk_nope_head_dim, qk_rope_head_dim=qk_rope_head_dim, v_head_dim=v_head_dim,
        index_n_heads=index_n_heads, index_head_dim=index_head_dim, index_topk=index_topk,
        dtype=torch.float16
    ).to(device)

    # 测试不同序列长度
    seq_lengths = [64, 128, 256, 512, 1024]
    mla_times = []
    dsa_times = []

    # 预热
    with torch.no_grad():
        x = torch.randn(batch_size, 64, dim, dtype=torch.float16, device=device)
        _ = mla_layer(x, start_pos=0, is_prefill=True)
        _ = dsa_layer(x, start_pos=0, is_prefill=True)

    # 正式测试
    print("测试不同序列长度下的性能...")
    with torch.no_grad():
        for seq_len in seq_lengths:
            x = torch.randn(batch_size, seq_len, dim, dtype=torch.float16, device=device)

            # 测试MLA
            torch.cuda.synchronize()
            start_time = time.time()
            _ = mla_layer(x, start_pos=0, is_prefill=True)
            torch.cuda.synchronize()
            mla_time = time.time() - start_time
            mla_times.append(mla_time)

            # 测试DSA
            torch.cuda.synchronize()
            start_time = time.time()
            _ = dsa_layer(x, start_pos=0, is_prefill=True)
            torch.cuda.synchronize()
            dsa_time = time.time() - start_time
            dsa_times.append(dsa_time)

            print(
                f"序列长度={seq_len:4d} | MLA时间={mla_time * 1000:6.2f}ms | DSA时间={dsa_time * 1000:6.2f}ms | 加速比={mla_time / dsa_time:.2f}x")


def demo_mla_dsa_comparison():
    """MLA和DSA功能对比演示"""
    print("=== MLA vs DSA 功能对比演示 ===")

    # 配置参数
    batch_size = 1
    seq_len = 128
    dim = 256
    n_heads = 8

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 创建输入
    x = torch.randn(batch_size, seq_len, dim, dtype=torch.float16, device=device)

    # 创建层
    mla_layer = MLALayer(
        dim=dim, n_heads=n_heads, q_lora_rank=64, kv_lora_rank=64,
        qk_nope_head_dim=16, qk_rope_head_dim=16, v_head_dim=32,
        dtype=torch.float16
    ).to(device)

    dsa_layer = DSALayer(
        dim=dim, n_heads=n_heads, q_lora_rank=64, kv_lora_rank=64,
        qk_nope_head_dim=16, qk_rope_head_dim=16, v_head_dim=32,
        index_n_heads=4, index_head_dim=32, index_topk=64,
        dtype=torch.float16
    ).to(device)

    print("1. 执行MLA前向传播...")
    with torch.no_grad():
        mla_output = mla_layer(x, start_pos=0, is_prefill=True)
    print(f"   MLA输出形状: {mla_output.shape}")

    print("2. 执行DSA前向传播...")
    with torch.no_grad():
        dsa_output = dsa_layer(x, start_pos=0, is_prefill=True)
    print(f"   DSA输出形状: {dsa_output.shape}")

    # 比较输出差异
    difference = torch.mean(torch.abs(mla_output - dsa_output))
    print(f"3. 输出平均差异: {difference.item():.6f}")

    # 检查Indexer是否被激活
    if seq_len > dsa_layer.index_topk:
        print(f"4. Indexer已激活 (序列长度 {seq_len} > Top-k {dsa_layer.index_topk})")
    else:
        print(f"4. Indexer未激活 (序列长度 {seq_len} <= Top-k {dsa_layer.index_topk})")

    # 演示长序列情况
    long_seq_len = 1024
    x_long = torch.randn(batch_size, long_seq_len, dim, dtype=torch.float16, device=device)

    print(f"\n5. 长序列测试 (序列长度={long_seq_len})...")

    # 测试MLA
    with torch.no_grad():
        torch.cuda.synchronize()
        start_time = time.time()
        _ = mla_layer(x_long, start_pos=0, is_prefill=True)
        torch.cuda.synchronize()
        mla_time = time.time() - start_time

    # 测试DSA
    with torch.no_grad():
        torch.cuda.synchronize()
        start_time = time.time()
        _ = dsa_layer(x_long, start_pos=0, is_prefill=True)
        torch.cuda.synchronize()
        dsa_time = time.time() - start_time

    print(f"   MLA执行时间: {mla_time * 1000:.2f} ms")
    print(f"   DSA执行时间: {dsa_time * 1000:.2f} ms")
    print(f"   DSA相对于MLA的加速比: {mla_time / dsa_time:.2f}x")


if __name__ == "__main__":
    # 设置随机种子
    torch.manual_seed(42)

    # 运行功能演示
    demo_mla_dsa_comparison()

    # 运行性能基准测试
    benchmark_attention_layers()