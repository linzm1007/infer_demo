"""
Demo 3：MLA vs 传统 MHA 性能对比
"""
import time
import math
import torch
import torch.nn as nn


# 传统 MHA 实现（对比基准）
class TraditionalMHA(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv_proj(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        output = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, D)
        output = self.out_proj(output)
        return output


# 复用 Demo1 的 MLA 实现（简化版）
class SimplifiedMLA(nn.Module):
    def __init__(self, d_model, num_heads, latent_dim=None):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.latent_dim = latent_dim or self.head_dim

        # 输入投影
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        # 潜在投影
        self.latent_proj_q = nn.Linear(d_model, self.latent_dim)
        self.latent_proj_k = nn.Linear(d_model, self.latent_dim)
        self.latent_proj_v = nn.Linear(d_model, self.latent_dim)

        # 头部投影 + 输出投影
        self.head_proj = nn.Linear(self.latent_dim, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, N, D = x.shape

        # 输入投影
        q = self.q_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        # 潜在空间投影（合并头）
        q_flat = q.transpose(1, 2).reshape(B, N, D)
        k_flat = k.transpose(1, 2).reshape(B, N, D)
        v_flat = v.transpose(1, 2).reshape(B, N, D)

        q_latent = self.latent_proj_q(q_flat)
        k_latent = self.latent_proj_k(k_flat)
        v_latent = self.latent_proj_v(v_flat)

        # 注意力计算
        scores = torch.matmul(q_latent, k_latent.transpose(-2, -1)) / math.sqrt(self.latent_dim)
        attn = torch.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn, v_latent)

        # 头部投影 + 输出
        attn_output = self.head_proj(attn_output)
        output = self.out_proj(attn_output)

        return output


# 性能对比测试
def benchmark_mla_vs_mha():
    # 测试配置
    config = (1, 32, 2048, 64)  # B, H, N, D
    B, H, N, D = config
    d_model = H * D
    latent_dim = D

    # 设备（优先GPU）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"测试设备: {device}")
    print(f"测试配置: B={B}, H={H}, N={N}, D={D}")

    # 创建测试数据
    x = torch.randn(B, N, d_model).to(device)

    # 初始化模型
    mha_model = TraditionalMHA(d_model, H).to(device)
    mla_model = SimplifiedMLA(d_model, H, latent_dim).to(device)

    # 预热（消除初始化开销）
    with torch.no_grad():
        for _ in range(10):
            mha_model(x)
            mla_model(x)
    torch.cuda.synchronize() if device.type == "cuda" else None

    # 测试 MHA 耗时
    start = time.time()
    with torch.no_grad():
        for _ in range(100):
            mha_model(x)
    torch.cuda.synchronize() if device.type == "cuda" else None
    mha_time = (time.time() - start) / 100 * 1000  # 转毫秒

    # 测试 MLA 耗时
    start = time.time()
    with torch.no_grad():
        for _ in range(100):
            mla_model(x)
    torch.cuda.synchronize() if device.type == "cuda" else None
    mla_time = (time.time() - start) / 100 * 1000

    # 输出结果
    print(f"\n性能对比结果:")
    print(f"传统 MHA 平均耗时: {mha_time:.2f} ms")
    print(f"MLA 平均耗时: {mla_time:.2f} ms")
    print(f"MLA 加速比: {mha_time / mla_time:.2f}x")


# 独立运行
if __name__ == "__main__":
    benchmark_mla_vs_mha()
