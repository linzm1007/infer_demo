"""
5. 性能基准测试 (demo_benchmark.py)
"""
import torch
import time
import numpy as np
import json
import matplotlib.pyplot as plt
from tqdm import tqdm


class MooncakePerformanceBenchmark:
    """Mooncake 性能基准测试套件"""

    def __init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.bandwidth_gb_s = 8.0  # WSL环境模拟带宽
        print(f"✓ 性能基准测试初始化 (设备: {self.device})")

    def _generate_test_data(self, size_mb, dtype=torch.float32):
        """生成测试数据"""
        num_elements = int(size_mb * 1024 * 1024 / torch.tensor(0, dtype=dtype).element_size())
        return torch.randn(num_elements, device=self.device, dtype=dtype)

    def benchmark_transfer_bandwidth(self, sizes_mb=[1, 10, 50, 100, 200, 500, 1000]):
        """基准测试传输带宽"""
        print(f"\n{'=' * 60}")
        print("传输带宽基准测试")
        print(f"{'=' * 60}")

        results = []

        for size_mb in tqdm(sizes_mb, desc="测试不同大小"):
            # 生成测试数据
            data = self._generate_test_data(size_mb)

            # 预热
            self._simulate_transfer(data)

            # 正式测试
            start_time = time.time()
            self._simulate_transfer(data)
            elapsed_time = time.time() - start_time

            # 计算带宽
            data_size_gb = size_mb / 1024
            bandwidth = data_size_gb / elapsed_time

            results.append({
                'size_mb': size_mb,
                'time_ms': elapsed_time * 1000,
                'bandwidth_gb_s': bandwidth,
                'throughput_mb_s': size_mb / elapsed_time
            })

            print(f"大小: {size_mb:4d} MB, 时间: {elapsed_time * 1000:7.2f} ms, 带宽: {bandwidth:6.2f} GB/s")

        return results

    def _simulate_transfer(self, tensor):
        """模拟传输过程"""
        data_size_bytes = tensor.numel() * tensor.element_size()
        transfer_time = (data_size_bytes / (1024 ** 3)) / self.bandwidth_gb_s
        transfer_time = max(transfer_time, 0.0001)  # 最小0.1ms
        time.sleep(transfer_time)

    def benchmark_kv_cache_operations(self, batch_sizes=[1, 2, 4, 8],
                                      seq_lengths=[64, 128, 256, 512]):
        """基准测试 KV cache 操作"""
        print(f"\n{'=' * 60}")
        print("KV Cache 操作基准测试")
        print(f"{'=' * 60}")

        results = []
        num_heads, head_dim = 8, 64

        for batch in batch_sizes:
            for seq_len in seq_lengths:
                # 创建 KV cache
                keys = torch.randn(batch, num_heads, seq_len, head_dim, device=self.device)
                values = torch.randn(batch, num_heads, seq_len, head_dim, device=self.device)

                kv_cache = {'keys': keys, 'values': values}
                total_size_mb = (keys.numel() + values.numel()) * keys.element_size() / (1024 * 1024)

                # 测试存储操作
                start_time = time.time()
                self._simulate_kv_cache_store(kv_cache)
                store_time = time.time() - start_time

                # 测试检索操作
                start_time = time.time()
                self._simulate_kv_cache_retrieve()
                retrieve_time = time.time() - start_time

                results.append({
                    'batch_size': batch,
                    'seq_len': seq_len,
                    'size_mb': total_size_mb,
                    'store_time_ms': store_time * 1000,
                    'retrieve_time_ms': retrieve_time * 1000,
                    'total_ops_time_ms': (store_time + retrieve_time) * 1000
                })

                print(f"批次: {batch:2d}, 序列: {seq_len:3d}, 大小: {total_size_mb:6.2f} MB, "
                      f"存储: {store_time * 1000:6.2f} ms, 检索: {retrieve_time * 1000:6.2f} ms")

        return results

    def _simulate_kv_cache_store(self, kv_cache):
        """模拟 KV cache 存储"""
        # 模拟存储延迟
        keys_size = kv_cache['keys'].numel() * kv_cache['keys'].element_size()
        values_size = kv_cache['values'].numel() * kv_cache['values'].element_size()
        total_size = keys_size + values_size

        store_time = 0.001 + (total_size / (1024 ** 3)) / self.bandwidth_gb_s
        time.sleep(store_time)

    def _simulate_kv_cache_retrieve(self):
        """模拟 KV cache 检索"""
        # 模拟检索延迟
        retrieve_time = 0.0005  # 0.5ms 基础延迟
        time.sleep(retrieve_time)

    def benchmark_pd_mode_latency(self, batch_sizes=[1, 2, 4],
                                  seq_lengths=[128, 256, 512],
                                  num_tokens=[5, 10, 15]):
        """基准测试 PD 模式延迟"""
        print(f"\n{'=' * 60}")
        print("PD 模式延迟基准测试")
        print(f"{'=' * 60}")

        results = []

        for batch in batch_sizes:
            for seq_len in seq_lengths:
                for tokens in num_tokens:
                    # 模拟 Prefill 阶段
                    prefill_time = 0.001 * batch * seq_len  # 1ms per token per batch
                    time.sleep(prefill_time)

                    # 模拟 KV cache 传输
                    kv_size_mb = batch * 8 * seq_len * 64 * 2 / (1024 * 1024)  # 8 heads, 64 dim, 2 tensors
                    transfer_time = (kv_size_mb / 1024) / self.bandwidth_gb_s

                    time.sleep(transfer_time)

                    # 模拟 Decode 阶段
                    decode_time = 0.005 * tokens * (seq_len / 100)  # 5ms per token per 100 context
                    time.sleep(decode_time)

                    total_time = prefill_time + transfer_time + decode_time
                    tokens_per_second = tokens / total_time

                    results.append({
                        'batch_size': batch,
                        'seq_len': seq_len,
                        'num_tokens': tokens,
                        'prefill_time_s': prefill_time,
                        'transfer_time_s': transfer_time,
                        'decode_time_s': decode_time,
                        'total_time_s': total_time,
                        'tokens_per_second': tokens_per_second
                    })

                    print(f"批次: {batch:2d}, 序列: {seq_len:3d}, tokens: {tokens:2d}, "
                          f"总时间: {total_time:6.4f} s, 吞吐量: {tokens_per_second:6.2f} tok/s")

        return results

    def plot_results(self, results, title, x_field, y_field,
                     xlabel, ylabel, log_scale=False):
        """绘制结果图表"""
        try:
            x_values = [r[x_field] for r in results]
            y_values = [r[y_field] for r in results]

            plt.figure(figsize=(10, 6))
            plt.plot(x_values, y_values, 'o-', linewidth=2, markersize=8)

            if log_scale:
                plt.xscale('log')

            plt.xlabel(xlabel)
            plt.ylabel(ylabel)
            plt.title(title)
            plt.grid(True, alpha=0.3)

            # 保存图表
            filename = title.lower().replace(' ', '_') + '.png'
            plt.savefig(filename)
            print(f"✓ 图表保存为: {filename}")

            return filename

        except Exception as e:
            print(f"绘制图表失败: {e}")
            return None

    def generate_report(self, all_results):
        """生成综合报告"""
        print(f"\n{'=' * 60}")
        print("Mooncake 性能基准测试综合报告")
        print(f"{'=' * 60}")

        report = {
            'environment': {
                'device': str(self.device),
                'simulated_bandwidth_gb_s': self.bandwidth_gb_s,
                'timestamp': time.time()
            },
            'results': all_results
        }

        # 保存报告
        with open('mooncake_performance_report.json', 'w') as f:
            json.dump(report, f, indent=2)

        print(f"✓ 报告保存为: mooncake_performance_report.json")

        # 显示关键指标
        if 'transfer_bandwidth' in all_results:
            max_bandwidth = max(r['bandwidth_gb_s'] for r in all_results['transfer_bandwidth'])
            print(f"\n关键指标:")
            print(f"  最大传输带宽: {max_bandwidth:.2f} GB/s")

        if 'pd_mode_latency' in all_results:
            max_throughput = max(r['tokens_per_second'] for r in all_results['pd_mode_latency'])
            print(f"  最大吞吐量: {max_throughput:.2f} tokens/秒")


def demo_benchmark():
    """性能基准测试示例"""
    print("=== Mooncake 性能基准测试套件 ===")

    # 初始化基准测试
    benchmark = MooncakePerformanceBenchmark()

    # 运行所有基准测试
    all_results = {}

    # 1. 传输带宽测试
    print("\n=== 传输带宽基准测试 ===")
    all_results['transfer_bandwidth'] = benchmark.benchmark_transfer_bandwidth(
        sizes_mb=[1, 10, 50, 100, 200, 500, 1000]
    )

    # 2. KV Cache 操作测试
    print("\n=== KV Cache 操作基准测试 ===")
    all_results['kv_cache_operations'] = benchmark.benchmark_kv_cache_operations(
        batch_sizes=[1, 2, 4, 8],
        seq_lengths=[64, 128, 256, 512]
    )

    # 3. PD 模式延迟测试
    print("\n=== PD 模式延迟基准测试 ===")
    all_results['pd_mode_latency'] = benchmark.benchmark_pd_mode_latency(
        batch_sizes=[1, 2, 4],
        seq_lengths=[128, 256, 512],
        num_tokens=[5, 10, 15]
    )

    # 生成综合报告
    benchmark.generate_report(all_results)


if __name__ == "__main__":
    demo_benchmark()
