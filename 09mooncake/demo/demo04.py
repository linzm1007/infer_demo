"""
4. 多 NIC 聚合传输 (demo_multi_nic.py)
"""
import torch
import time
import numpy as np
import threading
from concurrent.futures import ThreadPoolExecutor
import matplotlib.pyplot as plt


class MooncakeMultiNICSimulator:
    """Mooncake 多 NIC 聚合传输模拟器"""

    def __init__(self, nic_count=4, bandwidth_per_nic_gb_s=2.0):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.nic_count = nic_count
        self.bandwidth_per_nic_gb_s = bandwidth_per_nic_gb_s
        self.total_bandwidth_gb_s = nic_count * bandwidth_per_nic_gb_s

        print(f"✓ 多 NIC 模拟器初始化 (设备: {self.device})")
        print(f"  NIC 数量: {nic_count}")
        print(f"  每个 NIC 带宽: {bandwidth_per_nic_gb_s} GB/s")
        print(f"  总带宽: {self.total_bandwidth_gb_s} GB/s")

    def _split_tensor(self, tensor, num_chunks):
        """将张量分割成多个块"""
        if tensor.dim() == 0:
            return [tensor]

        # 按第一个维度分割
        chunk_size = max(1, tensor.shape[0] // num_chunks)
        chunks = []

        for i in range(0, tensor.shape[0], chunk_size):
            end_idx = min(i + chunk_size, tensor.shape[0])
            chunk = tensor[i:end_idx]
            chunks.append(chunk)

        return chunks

    def _nic_transfer_chunk(self, chunk, nic_id, bandwidth_gb_s):
        """单个 NIC 传输块"""
        data_size_bytes = chunk.numel() * chunk.element_size()
        transfer_time = (data_size_bytes / (1024 ** 3)) / bandwidth_gb_s
        transfer_time = max(transfer_time, 0.001)  # 最小1ms

        # 模拟 NIC 特定延迟
        nic_delay = nic_id * 0.0001  # 每个 NIC 有轻微的顺序延迟
        total_time = transfer_time + nic_delay

        time.sleep(total_time)

        return {
            'nic_id': nic_id,
            'chunk_size_mb': data_size_bytes / (1024 * 1024),
            'transfer_time_ms': total_time * 1000
        }

    def aggregate_transfer(self, tensor, enable_aggregation=True):
        """
        聚合传输
        
        Args:
            tensor: 要传输的张量
            enable_aggregation: 是否启用多 NIC 聚合
        
        Returns:
            传输结果
        """
        start_time = time.time()

        try:
            data_size_bytes = tensor.numel() * tensor.element_size()
            data_size_mb = data_size_bytes / (1024 * 1024)

            print(f"传输数据: 形状={tensor.shape}, 大小={data_size_mb:.2f} MB")
            print(f"聚合模式: {'启用' if enable_aggregation else '禁用'}")

            if enable_aggregation and self.nic_count > 1:
                # 多 NIC 聚合模式
                chunks = self._split_tensor(tensor, self.nic_count)

                results = []
                with ThreadPoolExecutor(max_workers=self.nic_count) as executor:
                    futures = []
                    for i, chunk in enumerate(chunks):
                        future = executor.submit(
                            self._nic_transfer_chunk,
                            chunk,
                            i,
                            self.bandwidth_per_nic_gb_s
                        )
                        futures.append(future)

                    for future in futures:
                        results.append(future.result())

                # 计算聚合性能
                total_transfer_time = max(r['transfer_time_ms'] for r in results) / 1000
                aggregate_bandwidth = data_size_bytes / total_transfer_time / (1024 ** 3)

                nic_stats = {r['nic_id']: r for r in results}

            else:
                # 单 NIC 模式
                transfer_time = (data_size_bytes / (1024 ** 3)) / self.bandwidth_per_nic_gb_s
                transfer_time = max(transfer_time, 0.001)
                time.sleep(transfer_time)

                total_transfer_time = transfer_time
                aggregate_bandwidth = self.bandwidth_per_nic_gb_s

                nic_stats = {
                    0: {
                        'nic_id': 0,
                        'chunk_size_mb': data_size_mb,
                        'transfer_time_ms': transfer_time * 1000
                    }
                }

            elapsed_time = time.time() - start_time

            return {
                'success': True,
                'tensor_shape': list(tensor.shape),
                'data_size_mb': data_size_mb,
                'enable_aggregation': enable_aggregation,
                'total_transfer_time_ms': elapsed_time * 1000,
                'aggregate_bandwidth_gb_s': aggregate_bandwidth,
                'theoretical_max_bandwidth_gb_s': self.total_bandwidth_gb_s,
                'nic_count': self.nic_count,
                'nic_stats': nic_stats
            }

        except Exception as e:
            elapsed_time = time.time() - start_time
            return {
                'success': False,
                'error': str(e),
                'total_transfer_time_ms': elapsed_time * 1000
            }

    def benchmark_aggregation(self, tensor_sizes_mb=[10, 50, 100, 200, 500]):
        """基准测试聚合性能"""
        print(f"\n{'=' * 60}")
        print("多 NIC 聚合性能基准测试")
        print(f"{'=' * 60}")

        results = {'single': [], 'aggregate': []}

        for size_mb in tensor_sizes_mb:
            # 创建测试张量
            num_elements = int(size_mb * 1024 * 1024 / 4)  # float32 4 bytes per element
            tensor = torch.randn(num_elements, device=self.device)

            print(f"\n测试大小: {size_mb} MB")

            # 单 NIC 测试
            print("  单 NIC 模式...")
            single_result = self.aggregate_transfer(tensor, enable_aggregation=False)
            if single_result['success']:
                results['single'].append(single_result)
                print(f"    带宽: {single_result['aggregate_bandwidth_gb_s']:.2f} GB/s")

            # 聚合模式测试
            print("  聚合模式...")
            aggregate_result = self.aggregate_transfer(tensor, enable_aggregation=True)
            if aggregate_result['success']:
                results['aggregate'].append(aggregate_result)
                print(f"    带宽: {aggregate_result['aggregate_bandwidth_gb_s']:.2f} GB/s")
                print(
                    f"    加速比: {aggregate_result['aggregate_bandwidth_gb_s'] / single_result['aggregate_bandwidth_gb_s']:.2f}x")

        # 绘制性能图表
        self.plot_performance_comparison(results)

        return results

    def plot_performance_comparison(self, results):
        """绘制性能对比图表"""
        try:
            sizes = [r['data_size_mb'] for r in results['single']]
            single_bandwidth = [r['aggregate_bandwidth_gb_s'] for r in results['single']]
            aggregate_bandwidth = [r['aggregate_bandwidth_gb_s'] for r in results['aggregate']]

            plt.figure(figsize=(10, 6))
            plt.plot(sizes, single_bandwidth, 'o-', label=f'单 NIC ({self.bandwidth_per_nic_gb_s} GB/s)', linewidth=2)
            plt.plot(sizes, aggregate_bandwidth, 's-', label=f'聚合 NIC ({self.total_bandwidth_gb_s} GB/s)',
                     linewidth=2)

            plt.xscale('log')
            plt.xlabel('数据大小 (MB, log scale)')
            plt.ylabel('有效带宽 (GB/s)')
            plt.title('Mooncake 多 NIC 聚合性能对比')
            plt.legend()
            plt.grid(True, alpha=0.3)

            # 设置 x 轴刻度
            plt.xticks(sizes, [f'{size}' for size in sizes])

            # 保存图表
            plt.savefig('mooncake_multi_nic_performance.png')
            print(f"\n✓ 性能图表已保存为 'mooncake_multi_nic_performance.png'")

            # 显示最大加速比
            if aggregate_bandwidth and single_bandwidth:
                max_speedup = max(a / s for a, s in zip(aggregate_bandwidth, single_bandwidth))
                print(f"✓ 最大加速比: {max_speedup:.2f}x")

        except Exception as e:
            print(f"绘制图表失败: {e}")


def demo_multi_nic():
    """多 NIC 聚合传输示例"""
    print("=== Mooncake 多 NIC 聚合传输示例 ===")

    # 初始化模拟器 (4个NIC，每个2GB/s，总带宽8GB/s)
    simulator = MooncakeMultiNICSimulator(nic_count=4, bandwidth_per_nic_gb_s=2.0)

    # 创建测试数据
    test_size_mb = 100
    num_elements = int(test_size_mb * 1024 * 1024 / 4)  # float32
    test_tensor = torch.randn(num_elements, device=simulator.device)

    print(f"测试张量: {test_tensor.shape}, 大小: {test_size_mb} MB")

    # 测试单 NIC 传输
    print("\n=== 单 NIC 传输测试 ===")
    single_result = simulator.aggregate_transfer(test_tensor, enable_aggregation=False)

    if single_result['success']:
        print(f"✓ 单 NIC 传输成功!")
        print(f"  传输时间: {single_result['total_transfer_time_ms']:.2f} ms")
        print(f"  有效带宽: {single_result['aggregate_bandwidth_gb_s']:.2f} GB/s")

    # 测试聚合传输
    print("\n=== 多 NIC 聚合传输测试 ===")
    aggregate_result = simulator.aggregate_transfer(test_tensor, enable_aggregation=True)

    if aggregate_result['success']:
        print(f"✓ 多 NIC 聚合传输成功!")
        print(f"  传输时间: {aggregate_result['total_transfer_time_ms']:.2f} ms")
        print(f"  有效带宽: {aggregate_result['aggregate_bandwidth_gb_s']:.2f} GB/s")
        print(f"  理论最大带宽: {aggregate_result['theoretical_max_bandwidth_gb_s']:.2f} GB/s")
        print(
            f"  加速比: {aggregate_result['aggregate_bandwidth_gb_s'] / single_result['aggregate_bandwidth_gb_s']:.2f}x")

        # 显示每个 NIC 的统计
        print("\nNIC 详细统计:")
        for nic_id, stats in sorted(aggregate_result['nic_stats'].items()):
            print(f"  NIC {nic_id}: 大小={stats['chunk_size_mb']:.2f} MB, 时间={stats['transfer_time_ms']:.2f} ms")

    # 运行基准测试
    print("\n=== 运行完整基准测试 ===")
    simulator.benchmark_aggregation(tensor_sizes_mb=[10, 50, 100, 200, 500])


if __name__ == "__main__":
    demo_multi_nic()
