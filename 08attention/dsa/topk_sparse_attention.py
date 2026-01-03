"""
5. Top-k 选择与稀疏注意力 (topk_sparse_attention.py)
"""
import torch
import torch.nn as nn
import time
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple


class TopKSelector(nn.Module):
    """Top-k选择器，实现DSA中的稀疏注意力机制"""

    def __init__(self, k=64, temperature=1.0):
        super().__init__()
        self.k = k
        self.temperature = temperature

    def forward(self, scores: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        选择Top-k位置并创建稀疏注意力掩码
        Args:
            scores: 注意力分数 [batch_size, seq_len, context_len]
            mask: 原始掩码 [batch_size, seq_len, context_len]
        Returns:
            稀疏注意力分数, Top-k索引
        """
        bsz, seq_len, context_len = scores.shape

        # 应用掩码
        if mask is not None:
            scores = scores + mask

        # 获取Top-k索引
        k = min(self.k, context_len)
        topk_scores, topk_indices = torch.topk(scores, k, dim=-1)

        # 创建稀疏掩码
        sparse_mask = torch.full_like(scores, float('-inf'))
        sparse_mask.scatter_(-1, topk_indices, 0.0)

        # 应用稀疏掩码
        scores = scores + sparse_mask

        # 应用温度缩放
        scores = scores / self.temperature

        # 计算注意力权重
        weights = torch.softmax(scores, dim=-1)

        return weights, topk_indices


class SparseAttention(nn.Module):
    """稀疏注意力实现，结合Top-k选择"""

    def __init__(self, dim=256, n_heads=8, top_k=64, temperature=1.0):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.top_k = top_k

        # 投影层
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        # Top-k选择器
        self.topk_selector = TopKSelector(k=top_k, temperature=temperature)

        # 缩放因子
        self.scale = self.head_dim ** -0.5

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        稀疏注意力前向传播
        Args:
            x: 查询张量 [batch_size, seq_len, dim]
            context: 键值上下文 [batch_size, context_len, dim]，如果为None则使用x
            mask: 注意力掩码 [batch_size, seq_len, context_len]
        """
        bsz, seq_len, _ = x.shape
        if context is None:
            context = x
        _, context_len, _ = context.shape

        # 1. 投影Q, K, V
        q = self.q_proj(x)  # [bsz, seq_len, dim]
        k = self.k_proj(context)  # [bsz, context_len, dim]
        v = self.v_proj(context)  # [bsz, context_len, dim]

        # 2. 重塑为多头
        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, context_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, context_len, self.n_heads, self.head_dim).transpose(1, 2)

        # 3. 计算注意力分数
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [bsz, n_heads, seq_len, context_len]

        # 4. 应用Top-k选择
        scores = scores.permute(0, 2, 1, 3).contiguous()  # [bsz, seq_len, n_heads, context_len]
        scores = scores.view(bsz * seq_len, self.n_heads, context_len)

        # 合并头维度进行Top-k选择
        scores_merged = scores.mean(dim=1)  # [bsz * seq_len, context_len]

        # 重塑回批次形式
        scores_merged = scores_merged.view(bsz, seq_len, context_len)

        # 创建因果掩码 (如果是自注意力)
        if mask is None and seq_len == context_len:
            causal_mask = torch.triu(torch.ones(seq_len, context_len, device=x.device), diagonal=1).bool()
            causal_mask = causal_mask.unsqueeze(0).expand(bsz, -1, -1)
            mask = causal_mask.float() * float('-inf')

        # 应用Top-k选择
        weights, topk_indices = self.topk_selector(scores_merged, mask)

        # 5. 应用稀疏注意力
        weights = weights.unsqueeze(1).expand(-1, self.n_heads, -1, -1)  # [bsz, n_heads, seq_len, context_len]
        weights = weights.contiguous().view(bsz * self.n_heads, seq_len, context_len)

        v = v.permute(0, 2, 1, 3).contiguous().view(bsz * self.n_heads, context_len, self.head_dim)

        # 应用注意力权重
        output = torch.matmul(weights, v)  # [bsz * n_heads, seq_len, head_dim]

        # 6. 重塑输出
        output = output.view(bsz, self.n_heads, seq_len, self.head_dim)
        output = output.permute(0, 2, 1, 3).contiguous().view(bsz, seq_len, self.dim)

        # 7. 投影输出
        output = self.out_proj(output)

        return output, topk_indices


class SparseAttentionDemo:
    """稀疏注意力演示"""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def demo_basic_sparse_attention(self):
        """基本稀疏注意力演示"""
        print("=== 基本稀疏注意力演示 ===")

        # 配置参数
        batch_size = 2
        seq_len = 128
        dim = 256
        n_heads = 8
        top_k = 32

        print(f"配置: batch_size={batch_size}, seq_len={seq_len}, dim={dim}, n_heads={n_heads}, top_k={top_k}")

        # 创建模型
        model = SparseAttention(dim=dim, n_heads=n_heads, top_k=top_k, temperature=1.0)
        model = model.to(self.device)

        # 创建输入
        x = torch.randn(batch_size, seq_len, dim, device=self.device)

        print(f"输入形状: {x.shape}")

        # 前向传播
        print("\n执行稀疏注意力前向传播...")
        output, topk_indices = model(x)

        print(f"输出形状: {output.shape}")
        print(f"Top-k索引形状: {topk_indices.shape}")
        print(f"Top-k索引示例 (batch 0, token 0): {topk_indices[0, 0, :10]}")

        # 可视化Top-k选择
        self.visualize_topk_selection(topk_indices[0, 0].cpu().numpy(), seq_len, top_k)

    def visualize_topk_selection(self, topk_indices, seq_len, top_k):
        """可视化Top-k选择"""
        plt.figure(figsize=(12, 6))

        # 创建选择矩阵 - 只显示一个查询位置的选择模式
        selection_matrix = np.zeros((1, seq_len))
        selection_matrix[0, topk_indices] = 1

        # 绘制热力图
        plt.imshow(selection_matrix, cmap='hot', interpolation='nearest', aspect='auto')
        plt.colorbar(label='是否选择 (1=是, 0=否)')
        plt.xlabel('上下文位置')
        plt.ylabel('查询位置 (示例)')
        plt.title(f'单个查询位置的Top-{top_k} 选择模式 (序列长度={seq_len})')

        # 保存图表
        plt.savefig('topk_selection_pattern.png')
        print("Top-k选择模式图表已保存为 'topk_selection_pattern.png'")

    def benchmark_sparse_vs_dense(self):
        """稀疏vs密集注意力性能基准测试"""
        print("\n=== 稀疏 vs 密集注意力性能对比 ===")

        batch_size = 1
        dim = 256
        n_heads = 8

        # 测试不同序列长度
        seq_lengths = [128, 256, 512, 1024]
        top_k_values = [32, 64, 128]

        results = {}

        for top_k in top_k_values:
            dense_times = []
            sparse_times = []

            print(f"\nTop-k = {top_k}")
            print("-" * 40)

            for seq_len in seq_lengths:
                # 创建模型
                dense_model = nn.MultiheadAttention(
                    embed_dim=dim, num_heads=n_heads, batch_first=True
                ).to(self.device)

                sparse_model = SparseAttention(
                    dim=dim, n_heads=n_heads, top_k=top_k, temperature=1.0
                ).to(self.device)

                # 创建输入
                x = torch.randn(batch_size, seq_len, dim, device=self.device)

                # 测试密集注意力
                torch.cuda.synchronize()
                start_time = time.time()
                _ = dense_model(x, x, x)
                torch.cuda.synchronize()
                dense_time = time.time() - start_time
                dense_times.append(dense_time)

                # 测试稀疏注意力
                torch.cuda.synchronize()
                start_time = time.time()
                _ = sparse_model(x)
                torch.cuda.synchronize()
                sparse_time = time.time() - start_time
                sparse_times.append(sparse_time)

                print(
                    f"序列长度={seq_len:4d} | 密集={dense_time * 1000:6.2f}ms | 稀疏={sparse_time * 1000:6.2f}ms | 加速比={dense_time / sparse_time:.2f}x")

            results[top_k] = {
                'seq_lengths': seq_lengths,
                'dense_times': dense_times,
                'sparse_times': sparse_times
            }

        # 绘制性能对比图表
        self.plot_performance_comparison(results)

    def plot_performance_comparison(self, results):
        """绘制性能对比图表"""
        plt.figure(figsize=(15, 10))

        # 1. 不同Top-k值的性能对比
        plt.subplot(2, 1, 1)

        for top_k, data in results.items():
            plt.plot(data['seq_lengths'], [t * 1000 for t in data['sparse_times']],
                     'o-', label=f'稀疏 Top-k={top_k}', linewidth=2)

        # 添加密集注意力作为基准
        dense_times = results[list(results.keys())[0]]['dense_times']
        seq_lengths = results[list(results.keys())[0]]['seq_lengths']
        plt.plot(seq_lengths, [t * 1000 for t in dense_times], 's-', label='密集 (完整注意力)', linewidth=2,
                 color='red')

        plt.xscale('log')
        plt.yscale('log')
        plt.xlabel('序列长度 (log scale)')
        plt.ylabel('执行时间 (ms, log scale)')
        plt.title('稀疏 vs 密集注意力执行时间对比')
        plt.legend()
        plt.grid(True)

        # 2. 加速比分析
        plt.subplot(2, 1, 2)

        for top_k, data in results.items():
            speedup = [d / s for d, s in zip(data['dense_times'], data['sparse_times'])]
            plt.plot(data['seq_lengths'], speedup, 'o-', label=f'Top-k={top_k}', linewidth=2)

        plt.xscale('log')
        plt.xlabel('序列长度 (log scale)')
        plt.ylabel('加速比 (密集/稀疏)')
        plt.title('稀疏注意力相对于密集注意力的加速比')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.savefig('sparse_dense_attention_comparison.png')
        print("性能对比图表已保存为 'sparse_dense_attention_comparison.png'")

    def demo_dynamic_topk(self):
        """动态Top-k演示，展示不同位置的注意力模式"""
        print("\n=== 动态Top-k演示 ===")

        batch_size = 1
        seq_len = 256
        dim = 128
        n_heads = 4
        base_top_k = 32

        # 创建模型
        model = SparseAttention(dim=dim, n_heads=n_heads, top_k=base_top_k, temperature=0.5)
        model = model.to(self.device)

        # 创建有意义的输入 (模拟文本序列)
        # 早期token关注局部，后期token关注全局
        x = torch.zeros(batch_size, seq_len, dim, device=self.device)

        for i in range(seq_len):
            # 位置编码
            pos = i / seq_len
            for j in range(dim):
                # 修复：使用torch.tensor来创建张量
                x[0, i, j] = torch.sin(torch.tensor(pos * (2 * np.pi * j / dim)))

        print(f"输入形状: {x.shape}")

        # 前向传播
        output, topk_indices = model(x)

        print(f"Top-k索引形状: {topk_indices.shape}")

        # 分析不同位置的注意力模式
        positions_to_analyze = [0, 63, 127, 191, 255]  # 序列中的关键位置
        attention_patterns = {}

        for pos in positions_to_analyze:
            if pos < seq_len:
                indices = topk_indices[0, pos].cpu().numpy()
                attention_patterns[pos] = indices

        # 可视化注意力模式
        self.visualize_attention_patterns(attention_patterns, seq_len)

    def visualize_attention_patterns(self, patterns, seq_len):
        """可视化不同位置的注意力模式"""
        plt.figure(figsize=(15, 10))

        for i, (pos, indices) in enumerate(patterns.items()):
            plt.subplot(len(patterns), 1, i + 1)

            # 创建注意力分布
            attention = np.zeros(seq_len)
            attention[indices] = 1

            plt.plot(attention, 'b-', alpha=0.7)
            plt.fill_between(range(seq_len), 0, attention, alpha=0.3)

            plt.xlim(0, seq_len - 1)
            plt.ylim(0, 1.1)
            plt.title(f'位置 {pos} 的注意力模式 (Top-k={len(indices)})')
            plt.xlabel('上下文位置')
            plt.ylabel('注意力权重')
            plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('attention_patterns.png')
        print("注意力模式图表已保存为 'attention_patterns.png'")


def main():
    """主函数"""
    print("DSA (DeepSeek Sparse Attention) 稀疏注意力演示")
    print("=" * 60)

    demo = SparseAttentionDemo()

    # 1. 基本稀疏注意力演示
    demo.demo_basic_sparse_attention()

    # 2. 性能基准测试
    demo.benchmark_sparse_vs_dense()

    # 3. 动态Top-k演示
    demo.demo_dynamic_topk()

    print("\n" + "=" * 60)
    print("演示完成!")


if __name__ == "__main__":
    # 设置随机种子
    torch.manual_seed(42)

    # 运行主函数
    main()
