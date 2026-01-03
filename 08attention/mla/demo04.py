"""
Demo 4：带 KV 缓存的 MLA 推理（LLM 场景）
"""
import math
import torch
import torch.nn as nn


class MLAWithKVCache(nn.Module):
    """带 KV 缓存的 MLA（适配 LLM 增量推理）"""

    def __init__(self, d_model, num_heads, latent_dim=None):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.latent_dim = latent_dim or self.head_dim

        # 投影层
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        # 潜在空间投影
        self.latent_proj_q = nn.Linear(d_model, self.latent_dim)
        self.latent_proj_k = nn.Linear(d_model, self.latent_dim)
        self.latent_proj_v = nn.Linear(d_model, self.latent_dim)

        # 输出投影
        self.head_proj = nn.Linear(self.latent_dim, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x, cache=None):
        """
        输入：
            x → [B, N_new, D_model]（新token）
            cache → 字典，包含 'k_latent'/'v_latent'（历史KV）
        输出：
            output → [B, N_new, D_model]
            cache → 更新后的KV缓存
        """
        B, N_new, D = x.shape

        # 1. 输入投影
        q = self.q_proj(x).reshape(B, N_new, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(B, N_new, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(B, N_new, self.num_heads, self.head_dim).transpose(1, 2)

        # 2. 潜在空间投影（合并头）
        q_flat = q.transpose(1, 2).reshape(B, N_new, D)
        k_flat = k.transpose(1, 2).reshape(B, N_new, D)
        v_flat = v.transpose(1, 2).reshape(B, N_new, D)

        q_latent = self.latent_proj_q(q_flat)  # [B, N_new, D']
        k_latent = self.latent_proj_k(k_flat)
        v_latent = self.latent_proj_v(v_flat)

        # 3. 合并 KV 缓存
        if cache is not None:
            k_latent = torch.cat([cache['k_latent'], k_latent], dim=1)
            v_latent = torch.cat([cache['v_latent'], v_latent], dim=1)

        # 4. 注意力计算
        scores = torch.matmul(q_latent, k_latent.transpose(-2, -1)) / math.sqrt(self.latent_dim)
        attn = torch.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn, v_latent)

        # 5. 输出投影
        attn_output = self.head_proj(attn_output)
        output = self.out_proj(attn_output)

        # 6. 更新缓存
        new_cache = {'k_latent': k_latent, 'v_latent': v_latent}

        return output, new_cache


# 模拟 LLM 增量推理
if __name__ == "__main__":
    # 配置（LLM 典型参数）
    d_model = 1024
    num_heads = 16
    latent_dim = 128
    B = 1  # 批量大小
    max_new_tokens = 50  # 生成token数

    # 初始化模型和缓存
    model = MLAWithKVCache(d_model, num_heads, latent_dim)
    cache = None

    # 初始 prompt（10个token）
    prompt = torch.randn(B, 10, d_model)

    # 第一步：处理prompt，初始化缓存
    with torch.no_grad():
        output, cache = model(prompt, cache)
    print(f"Prompt 处理完成，缓存 KV 形状: {cache['k_latent'].shape}")

    # 增量生成新token
    generated_tokens = []
    for i in range(max_new_tokens):
        # 模拟新token输入（仅1个token）
        new_token = torch.randn(B, 1, d_model)

        # 增量推理（复用缓存）
        with torch.no_grad():
            output, cache = model(new_token, cache)

        # 模拟采样（取最后一维最大值作为token）
        sampled_token = output.argmax(-1).item()
        generated_tokens.append(sampled_token)

        if i % 10 == 0:
            print(f"生成第 {i + 1} 个token，当前缓存长度: {cache['k_latent'].shape[1]}")

    print(f"\n成功生成 {len(generated_tokens)} 个token！")
    print(f"最终 KV 缓存形状: {cache['k_latent'].shape}")
    print("带 KV 缓存的 MLA 推理运行成功！")
