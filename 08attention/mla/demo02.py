"""
Demo 2：分块 MLA 注意力（长序列处理）
"""
import math
import torch


def chunked_mla_attention(q_latent, k_latent, v_latent, chunk_size=128):
    """
    分块计算 MLA 注意力（降低长序列内存占用）
    输入：q/k/v_latent → [B, N, D']
    输出：注意力输出 → [B, N, D']
    """
    B, N, D_latent = q_latent.shape
    output = torch.zeros_like(q_latent, device=q_latent.device)

    # 分块处理查询序列
    for i in range(0, N, chunk_size):
        end_i = min(i + chunk_size, N)
        q_chunk = q_latent[:, i:end_i, :]  # [B, chunk_size, D']

        # 计算当前块与所有键的注意力
        scores = torch.matmul(q_chunk, k_latent.transpose(-2, -1)) / math.sqrt(D_latent)
        attention_weights = torch.softmax(scores, dim=-1)

        # 应用注意力权重
        chunk_output = torch.matmul(attention_weights, v_latent)
        output[:, i:end_i, :] = chunk_output

    return output


# 独立运行测试
if __name__ == "__main__":
    # 长序列配置（B=1, N=4096, D'=64）
    B, N, D_latent = 1, 4096, 64
    chunk_size = 256

    # 创建测试数据（潜在空间）
    q_latent = torch.randn(B, N, D_latent).cuda()  # 用GPU加速长序列
    k_latent = torch.randn(B, N, D_latent).cuda()
    v_latent = torch.randn(B, N, D_latent).cuda()

    # 分块注意力计算
    with torch.no_grad():
        output = chunked_mla_attention(q_latent, k_latent, v_latent, chunk_size)

    print(f"潜在空间输入形状: {q_latent.shape}")
    print(f"分块注意力输出形状: {output.shape}")
    print(f"分块大小: {chunk_size}, 总块数: {N // chunk_size + 1}")
    print("分块 MLA 注意力运行成功！")
