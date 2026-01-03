"""
Demo 4: 性能对比分析
"""
import torch
import torch.nn.functional as F  # 修正导入
import torch.nn as nn
import time
import matplotlib.pyplot as plt
import math
from demo01 import SimpleSparseAttention


class StandardAttention(nn.Module):
    """标准注意力机制，用于对比"""

    def __init__(self, dim=128, num_heads=4):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x, mask=None):
        B, L, D = x.shape

        q = self.q_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if mask is not None:
            # 修正掩码维度匹配
            # mask shape: [L, L] -> [1, 1, L, L] -> [B, num_heads, L, L]
            mask = mask.unsqueeze(0).unsqueeze(0).expand(B, self.num_heads, L, L)
            attn_scores = attn_scores + mask

        attn_probs = F.softmax(attn_scores, dim=-1)
        output = torch.matmul(attn_probs, v)

        output = output.transpose(1, 2).contiguous().view(B, L, D)
        output = self.out_proj(output)
        return output


def benchmark_attention_models(seq_lengths=[8, 16, 32, 64, 128, 256], num_trials=5):
    """对比标准注意力和稀疏注意力的性能"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"基准测试设备: {device}")

    dim = 128
    batch_size = 2
    topk = 32

    # 创建模型
    standard_attn = StandardAttention(dim=dim, num_heads=4).to(device)
    sparse_attn = SimpleSparseAttention(dim=dim, num_heads=4, topk=topk).to(device)

    # 预热
    print("预热模型...")
    with torch.no_grad():
        x_warm = torch.randn(batch_size, 64, dim).to(device)
        mask_warm = torch.triu(torch.ones(64, 64, device=device) * float('-inf'), diagonal=1)
        for _ in range(10):
            standard_attn(x_warm, mask_warm)
            sparse_attn(x_warm, mask_warm)

    if device == 'cuda':
        torch.cuda.synchronize()

    results = {
        'seq_lengths': seq_lengths,
        'standard_time': [],
        'sparse_time': [],
        'flops_ratio': []
    }

    print("\n开始基准测试...")
    for seq_len in seq_lengths:
        print(f"测试序列长度: {seq_len}")

        # 创建输入和掩码
        x = torch.randn(batch_size, seq_len, dim).to(device)
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device) * float('-inf'), diagonal=1)

        # 标准注意力
        std_times = []
        for _ in range(num_trials):
            if device == 'cuda':
                torch.cuda.synchronize()
            start_time = time.perf_counter()

            with torch.no_grad():
                standard_attn(x, mask)

            if device == 'cuda':
                torch.cuda.synchronize()
            end_time = time.perf_counter()
            std_times.append(end_time - start_time)

        # 稀疏注意力
        sparse_times = []
        for _ in range(num_trials):
            if device == 'cuda':
                torch.cuda.synchronize()
            start_time = time.perf_counter()

            with torch.no_grad():
                sparse_attn(x, mask)

            if device == 'cuda':
                torch.cuda.synchronize()
            end_time = time.perf_counter()
            sparse_times.append(end_time - start_time)

        # 计算平均时间
        avg_std_time = sum(std_times[1:]) / (num_trials - 1)  # 忽略第一次
        avg_sparse_time = sum(sparse_times[1:]) / (num_trials - 1)

        results['standard_time'].append(avg_std_time * 1000)  # 转换为毫秒
        results['sparse_time'].append(avg_sparse_time * 1000)

        # 理论FLOPs比率 (简化计算)
        # 标准注意力: O(L²), 稀疏注意力: O(L*k)
        theoretical_ratio = (seq_len * topk) / (seq_len * seq_len)
        results['flops_ratio'].append(theoretical_ratio)

        print(f"  标准注意力时间: {avg_std_time * 1000:.2f}ms")
        print(f"  稀疏注意力时间: {avg_sparse_time * 1000:.2f}ms")
        print(f"  理论FLOPs比率: {theoretical_ratio:.4f}")

    return results


# 可视化结果
def plot_benchmark_results(results):
    """绘制基准测试结果"""
    plt.figure(figsize=(15, 10))

    # 1. 时间对比
    plt.subplot(2, 2, 1)
    plt.plot(results['seq_lengths'], results['standard_time'], 'o-', label='标准注意力', linewidth=2)
    plt.plot(results['seq_lengths'], results['sparse_time'], 's-', label='稀疏注意力 (DSA)', linewidth=2)
    plt.xlabel('序列长度')
    plt.ylabel('推理时间 (ms)')
    plt.title('推理时间 vs 序列长度')
    plt.legend()
    plt.grid(True)

    # 2. 加速比
    plt.subplot(2, 2, 2)
    speedup = [std / sparse for std, sparse in zip(results['standard_time'], results['sparse_time'])]
    plt.plot(results['seq_lengths'], speedup, 'D-', linewidth=2)
    plt.xlabel('序列长度')
    plt.ylabel('加速比 (标准/稀疏)')
    plt.title('稀疏注意力加速比')
    plt.grid(True)

    # 3. 理论FLOPs比率
    plt.subplot(2, 2, 3)
    plt.plot(results['seq_lengths'], results['flops_ratio'], '^-', linewidth=2)
    plt.xlabel('序列长度')
    plt.ylabel('理论FLOPs比率')
    plt.title('理论计算量比率 (稀疏/标准)')
    plt.grid(True)

    # 4. 时间比率
    plt.subplot(2, 2, 4)
    time_ratio = [sparse / std for sparse, std in zip(results['sparse_time'], results['standard_time'])]
    plt.plot(results['seq_lengths'], time_ratio, 'p-', linewidth=2)
    plt.xlabel('序列长度')
    plt.ylabel('实际时间比率 (稀疏/标准)')
    plt.title('实际运行时间比率')
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('dsa_benchmark_comparison.png')
    print("\n基准测试结果图表已保存为 'dsa_benchmark_comparison.png'")

    # 打印详细结果
    print("\n=== 详细基准测试结果 ===")
    print("序列长度 | 标准注意力(ms) | 稀疏注意力(ms) | 加速比 | 理论FLOPs比率")
    print("-" * 70)
    for i, seq_len in enumerate(results['seq_lengths']):
        std_time = results['standard_time'][i]
        sparse_time = results['sparse_time'][i]
        speedup = std_time / sparse_time
        flops_ratio = results['flops_ratio'][i]
        print(f"{seq_len:8d} | {std_time:12.2f} | {sparse_time:13.2f} | {speedup:6.2f} | {flops_ratio:15.4f}")


# 执行基准测试
if __name__ == "__main__":
    print("=== DeepSeek Sparse Attention (DSA) 性能基准测试 ===")

    # 小规模测试
    small_seq_lengths = [8, 16, 32, 64, 128]
    small_results = benchmark_attention_models(small_seq_lengths, num_trials=3)
    plot_benchmark_results(small_results)

    # 如果GPU内存足够，测试更长序列
    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory > 8 * 1024 ** 3:
        print("\n" + "=" * 50)
        print("GPU内存充足，测试更长序列...")
        print("=" * 50)

        long_seq_lengths = [256, 512]
        long_results = benchmark_attention_models(long_seq_lengths, num_trials=3)

        # 合并结果
        for key in small_results:
            if key != 'seq_lengths':
                small_results[key].extend(long_results[key])
        small_results['seq_lengths'].extend(long_seq_lengths)

        plot_benchmark_results(small_results)

    print("\n基准测试完成！这些demo展示了DSA的核心思想和性能优势。")
    print("在实际的DeepSeek模型中，Indexer模块会更加复杂，包含FP8量化、RoPE等高级特性。")
