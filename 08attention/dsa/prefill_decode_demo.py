"""
3. Prefill 和 Decode 阶段差异演示 (prefill_decode_demo.py)
"""
import torch
import torch.nn as nn
import time
import numpy as np
import matplotlib.pyplot as plt
from mla_dsa_comparison import MLALayer, DSALayer


class PrefillDecodeSimulator:
    """模拟Prefill和Decode阶段的差异"""

    def __init__(self, dim=256, n_heads=8, index_topk=64, dtype=torch.float16):
        self.dim = dim
        self.n_heads = n_heads
        self.index_topk = index_topk
        self.dtype = dtype

        # 创建简化的MLA和DSA层
        self.mla_layer = MLALayer(
            dim=dim, n_heads=n_heads, q_lora_rank=64, kv_lora_rank=64,
            qk_nope_head_dim=16, qk_rope_head_dim=16, v_head_dim=32,
            dtype=dtype
        )
        self.dsa_layer = DSALayer(
            dim=dim, n_heads=n_heads, q_lora_rank=64, kv_lora_rank=64,
            qk_nope_head_dim=16, qk_rope_head_dim=16, v_head_dim=32,
            index_n_heads=4, index_head_dim=32, index_topk=index_topk,
            dtype=dtype
        )

    def simulate_prefill(self, batch_size=1, seq_len=512):
        """模拟Prefill阶段"""
        x = torch.randn(batch_size, seq_len, self.dim, dtype=self.dtype)

        # MLA
        torch.cuda.synchronize()
        start_time = time.time()
        mla_output = self.mla_layer(x, start_pos=0, is_prefill=True)
        torch.cuda.synchronize()
        mla_time = time.time() - start_time

        # DSA
        torch.cuda.synchronize()
        start_time = time.time()
        dsa_output = self.dsa_layer(x, start_pos=0, is_prefill=True)
        torch.cuda.synchronize()
        dsa_time = time.time() - start_time

        return {
            'type': 'prefill',
            'seq_len': seq_len,
            'batch_size': batch_size,
            'mla_time': mla_time,
            'dsa_time': dsa_time,
            'mla_output_shape': mla_output.shape,
            'dsa_output_shape': dsa_output.shape
        }

    def simulate_decode(self, batch_size=1, seq_len=1, context_len=512):
        """模拟Decode阶段"""
        x = torch.randn(batch_size, seq_len, self.dim, dtype=self.dtype)

        # MLA
        torch.cuda.synchronize()
        start_time = time.time()
        mla_output = self.mla_layer(x, start_pos=context_len, is_prefill=False)
        torch.cuda.synchronize()
        mla_time = time.time() - start_time

        # DSA
        torch.cuda.synchronize()
        start_time = time.time()
        dsa_output = self.dsa_layer(x, start_pos=context_len, is_prefill=False)
        torch.cuda.synchronize()
        dsa_time = time.time() - start_time

        return {
            'type': 'decode',
            'seq_len': seq_len,
            'context_len': context_len,
            'batch_size': batch_size,
            'mla_time': mla_time,
            'dsa_time': dsa_time,
            'mla_output_shape': mla_output.shape,
            'dsa_output_shape': dsa_output.shape
        }

    def benchmark_phase_performance(self):
        """基准测试Prefill和Decode阶段性能"""
        print("=== Prefill vs Decode 阶段性能对比 ===")

        # 测试不同序列长度的Prefill
        print("\n1. Prefill阶段性能测试:")
        prefill_results = []

        seq_lengths = [128, 256, 512, 1024]
        for seq_len in seq_lengths:
            result = self.simulate_prefill(batch_size=1, seq_len=seq_len)
            prefill_results.append(result)
            print(
                f"   序列长度={seq_len:4d} | MLA={result['mla_time'] * 1000:6.2f}ms | DSA={result['dsa_time'] * 1000:6.2f}ms | 加速比={result['mla_time'] / result['dsa_time']:.2f}x")

        # 测试不同上下文长度的Decode
        print("\n2. Decode阶段性能测试:")
        decode_results = []

        context_lengths = [128, 256, 512, 1024, 2048]
        for context_len in context_lengths:
            result = self.simulate_decode(batch_size=1, seq_len=1, context_len=context_len)
            decode_results.append(result)
            print(
                f"   上下文长度={context_len:4d} | MLA={result['mla_time'] * 1000:6.2f}ms | DSA={result['dsa_time'] * 1000:6.2f}ms | 加速比={result['mla_time'] / result['dsa_time']:.2f}x")

        # 绘制对比图表
        self.plot_phase_comparison(prefill_results, decode_results)

        return prefill_results, decode_results

    def plot_phase_comparison(self, prefill_results, decode_results):
        """绘制Prefill和Decode阶段对比图表"""
        plt.figure(figsize=(12, 8))

        # 1. Prefill阶段对比
        plt.subplot(2, 1, 1)
        seq_lengths = [r['seq_len'] for r in prefill_results]
        mla_prefill_times = [r['mla_time'] * 1000 for r in prefill_results]
        dsa_prefill_times = [r['dsa_time'] * 1000 for r in prefill_results]

        plt.plot(seq_lengths, mla_prefill_times, 'o-', label='MLA Prefill', linewidth=2)
        plt.plot(seq_lengths, dsa_prefill_times, 's-', label='DSA Prefill', linewidth=2)
        plt.xscale('log')
        plt.xlabel('序列长度 (log scale)')
        plt.ylabel('执行时间 (ms)')
        plt.title('Prefill阶段: MLA vs DSA')
        plt.legend()
        plt.grid(True)

        # 2. Decode阶段对比
        plt.subplot(2, 1, 2)
        context_lengths = [r['context_len'] for r in decode_results]
        mla_decode_times = [r['mla_time'] * 1000 for r in decode_results]
        dsa_decode_times = [r['dsa_time'] * 1000 for r in decode_results]

        plt.plot(context_lengths, mla_decode_times, 'o-', label='MLA Decode', linewidth=2)
        plt.plot(context_lengths, dsa_decode_times, 's-', label='DSA Decode', linewidth=2)
        plt.xscale('log')
        plt.xlabel('上下文长度 (log scale)')
        plt.ylabel('执行时间 (ms)')
        plt.title('Decode阶段: MLA vs DSA')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.savefig('prefill_decode_comparison.png')
        print("阶段对比图表已保存为 'prefill_decode_comparison.png'")


def demo_prefill_decode_difference():
    """演示Prefill和Decode阶段的核心差异"""
    print("=== Prefill和Decode阶段差异演示 ===")

    # 创建模拟器
    simulator = PrefillDecodeSimulator(dim=256, n_heads=8, index_topk=64)

    # 1. 演示Prefill阶段
    print("\n1. Prefill阶段演示 (序列长度=128):")
    prefill_result = simulator.simulate_prefill(batch_size=1, seq_len=128)

    print(f"   MLA执行时间: {prefill_result['mla_time'] * 1000:.2f} ms")
    print(f"   DSA执行时间: {prefill_result['dsa_time'] * 1000:.2f} ms")
    print(f"   输出形状: {prefill_result['mla_output_shape']}")

    # 检查是否使用了稀疏注意力
    if prefill_result['seq_len'] > simulator.index_topk:
        print(f"   ✓ 序列长度({prefill_result['seq_len']}) > Top-k({simulator.index_topk}), DSA使用稀疏注意力")
    else:
        print(f"   ✗ 序列长度({prefill_result['seq_len']}) <= Top-k({simulator.index_topk}), DSA使用完整注意力")

    # 2. 演示Decode阶段
    print("\n2. Decode阶段演示 (上下文长度=256):")
    decode_result = simulator.simulate_decode(batch_size=1, seq_len=1, context_len=256)

    print(f"   MLA执行时间: {decode_result['mla_time'] * 1000:.2f} ms")
    print(f"   DSA执行时间: {decode_result['dsa_time'] * 1000:.2f} ms")
    print(f"   输出形状: {decode_result['mla_output_shape']}")

    # 3. 演示长上下文Decode
    print("\n3. 长上下文Decode演示 (上下文长度=2048):")
    long_decode_result = simulator.simulate_decode(batch_size=1, seq_len=1, context_len=2048)

    print(f"   MLA执行时间: {long_decode_result['mla_time'] * 1000:.2f} ms")
    print(f"   DSA执行时间: {long_decode_result['dsa_time'] * 1000:.2f} ms")
    print(f"   DSA相对于MLA的加速比: {long_decode_result['mla_time'] / long_decode_result['dsa_time']:.2f}x")

    # 4. 展示时间复杂度差异
    print("\n4. 时间复杂度差异分析:")
    print("   - MLA Prefill: O(L²) 复杂度，随序列长度平方增长")
    print("   - DSA Prefill: O(L·k) 复杂度，k为Top-k值")
    print("   - MLA Decode: O(L) 复杂度，随上下文长度线性增长")
    print("   - DSA Decode: O(k) 复杂度，当L>k时保持常数")

    # 5. 运行完整基准测试
    print("\n5. 运行完整性能基准测试...")
    simulator.benchmark_phase_performance()


if __name__ == "__main__":
    # 设置随机种子
    torch.manual_seed(42)

    # 检查CUDA
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 运行演示
    demo_prefill_decode_difference()
