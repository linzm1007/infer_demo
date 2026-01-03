"""
Demo 5：MLA 内存使用分析
"""
import torch


def calculate_memory_usage(B, H, N, D, D_latent):
    """
    计算 MLA 和传统 MHA 的内存使用（单位：MB）
    B: batch_size, H: num_heads, N: seq_len, D: head_dim, D_latent: 潜在空间维度
    """
    # 传统 MHA 内存（注意力矩阵 + 中间激活）
    mha_attention_matrix = B * H * N * N * 4  # float32，字节
    mha_intermediate = B * H * N * D * 4
    mha_total = (mha_attention_matrix + mha_intermediate) / (1024 * 1024)  # 转MB

    # MLA 内存（潜在注意力 + 潜在激活 + 头部输出）
    mla_latent_attention = B * N * N * 4
    mla_latent_activations = B * N * D_latent * 4
    mla_head_outputs = B * H * N * D * 4
    mla_total = (mla_latent_attention + mla_latent_activations + mla_head_outputs) / (1024 * 1024)

    # 内存节省比例
    memory_saving = (mha_total - mla_total) / mha_total * 100

    return {
        'mha_memory_mb': round(mha_total, 2),
        'mla_memory_mb': round(mla_total, 2),
        'memory_saving_percent': round(memory_saving, 2)
    }


# 多配置内存分析
if __name__ == "__main__":
    # 测试不同序列长度的内存使用
    test_configs = [
        (1, 16, 1024, 64, 64),  # B, H, N, D, D_latent
        (1, 16, 2048, 64, 64),
        (1, 16, 4096, 64, 64),
        (4, 16, 2048, 64, 64),
    ]

    print("MLA vs 传统 MHA 内存使用对比（单位：MB）:")
    print("-" * 80)
    print(f"{'配置 (B,H,N,D)':<20} {'MHA 内存':<10} {'MLA 内存':<10} {'内存节省':<10}")
    print("-" * 80)

    for B, H, N, D, D_latent in test_configs:
        res = calculate_memory_usage(B, H, N, D, D_latent)
        config_str = f"({B},{H},{N},{D})"
        print(f"{config_str:<20} {res['mha_memory_mb']:<10} {res['mla_memory_mb']:<10} {res['memory_saving_percent']}%")

    print("-" * 80)
    print("结论：MLA 随序列长度增加，内存节省比例显著提升！")
