"""
Demo 1：基础 MLA 完整实现（核心算法）
"""
import math
import torch
import torch.nn as nn


class LatentProjection(nn.Module):
    """潜在空间投影模块（MLA 核心组件）"""

    def __init__(self, num_heads, head_dim, latent_dim):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_heads = num_heads
        self.head_dim = head_dim

        # 潜在空间投影矩阵（H*D → D'）
        self.W_Q = nn.Linear(head_dim * num_heads, latent_dim)
        self.W_K = nn.Linear(head_dim * num_heads, latent_dim)
        self.W_V = nn.Linear(head_dim * num_heads, latent_dim)

        # 头部投影矩阵（D' → D）
        self.W_h = nn.Linear(latent_dim, head_dim)

    def forward(self, q, k, v):
        """
        输入：q/k/v → [B, H, N, D]
        输出：潜在空间q/k/v → [B, N, D']
        """
        B, H, N, D = q.shape

        # 重塑为 [B, N, H*D]（合并头维度）
        q_flat = q.transpose(1, 2).reshape(B, N, H * D)
        k_flat = k.transpose(1, 2).reshape(B, N, H * D)
        v_flat = v.transpose(1, 2).reshape(B, N, H * D)

        # 潜在空间投影
        q_latent = self.W_Q(q_flat)  # [B, N, D']
        k_latent = self.W_K(k_flat)
        v_latent = self.W_V(v_flat)

        return q_latent, k_latent, v_latent

    def project_to_heads(self, latent_output):
        """
        潜在空间输出 → 各头输出
        输入：latent_output → [B, N, D']
        输出：各头输出 → [B, N, H, D]
        """
        B, N, D_latent = latent_output.shape
        # 为每个头单独投影
        head_outputs = []
        for _ in range(self.num_heads):
            head_out = self.W_h(latent_output)  # [B, N, D]
            head_outputs.append(head_out)
        # 拼接为 [B, N, H, D]
        return torch.stack(head_outputs, dim=2)


class MultiHeadLatentAttention(nn.Module):
    """完整 MLA 实现"""

    def __init__(self, d_model, num_heads, latent_dim=None, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.latent_dim = latent_dim or self.head_dim  # 默认D'=D

        # 输入投影（d_model → d_model）
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        # 潜在空间投影
        self.latent_proj = LatentProjection(num_heads, self.head_dim, self.latent_dim)

        # 输出投影
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        """
        输入：x → [B, N, D_model]
        输出：MLA 注意力输出 → [B, N, D_model]
        """
        B, N, D = x.shape

        # 1. 输入投影 → [B, N, H, D]
        q = self.q_proj(x).view(B, N, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(B, N, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(B, N, self.num_heads, self.head_dim)

        # 2. 转置为 [B, H, N, D]（适配潜在投影输入）
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # 3. 潜在空间投影 → [B, N, D']
        q_latent, k_latent, v_latent = self.latent_proj(q, k, v)

        # 4. 潜在空间注意力计算
        scores = torch.matmul(q_latent, k_latent.transpose(-2, -1)) / math.sqrt(self.latent_dim)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attention_weights = torch.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        attn_output_latent = torch.matmul(attention_weights, v_latent)

        # 5. 头部投影 → [B, N, H, D]
        attn_output = self.latent_proj.project_to_heads(attn_output_latent)

        # 6. 重塑并输出投影
        attn_output = attn_output.reshape(B, N, self.num_heads * self.head_dim)
        output = self.out_proj(attn_output)

        return output


# 独立运行测试
if __name__ == "__main__":
    # 测试配置（B=2, N=128, d_model=512, num_heads=8）
    B, N, d_model = 2, 128, 512
    num_heads = 8
    latent_dim = 64

    # 创建测试数据
    x = torch.randn(B, N, d_model)
    # 创建MLA模型
    mla_model = MultiHeadLatentAttention(d_model, num_heads, latent_dim)

    # 前向传播
    with torch.no_grad():
        output = mla_model(x)

    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    print("基础 MLA 实现运行成功！")
