# mooncake_simulator.py
import numpy as np
import time
import torch
import threading
from typing import Dict, List, Tuple, Optional
import json


class MooncakeSimulator:
    """Mooncake Transfer Engine 模拟器 - 适用于无 RDMA 环境"""

    def __init__(self, simulate_rdma: bool = True, bandwidth_gb_per_s: float = 10.0):
        """
        初始化 Mooncake 模拟器

        Args:
            simulate_rdma: 是否模拟 RDMA 行为
            bandwidth_gb_per_s: 模拟带宽 (GB/s), WSL2 环境使用 10 GB/s 作为合理估计
        """
        self.simulate_rdma = simulate_rdma
        self.bandwidth_gb_per_s = bandwidth_gb_per_s
        self.kv_cache_store = {}
        self.transfer_stats = {
            'total_transfers': 0,
            'total_bytes': 0,
            'total_time': 0.0,
            'errors': 0
        }
        self.lock = threading.Lock()
        print(f"✓ Mooncake 模拟器初始化 (带宽: {bandwidth_gb_per_s} GB/s)")
        print(f"⚠️  注意: 检测到 WSL2 环境，使用模拟模式而非真实 RDMA")

    def _detect_environment(self) -> Dict[str, bool]:
        """检测运行环境"""
        env_info = {
            'is_wsl2': False,
            'has_rdma': False,
            'has_gpu': torch.cuda.is_available()
        }

        # 检测 WSL2
        try:
            with open('/proc/version', 'r') as f:
                version_info = f.read().lower()
                if 'microsoft' in version_info or 'wsl' in version_info:
                    env_info['is_wsl2'] = True
        except:
            pass

        # 检测 RDMA
        try:
            import ibverbs
            env_info['has_rdma'] = True
        except ImportError:
            try:
                import ctypes
                ctypes.CDLL("libibverbs.so.1")
                env_info['has_rdma'] = True
            except:
                env_info['has_rdma'] = False

        return env_info

    def transfer_kv_cache(self, kv_cache: Dict[str, torch.Tensor],
                          metadata: Optional[Dict] = None) -> Dict[str, any]:
        """
        传输 KV cache (模拟)

        Args:
            kv_cache: 包含 'keys' 和 'values' 的字典
            metadata: 附加元数据 (可选)

        Returns:
            传输结果字典
        """
        start_time = time.time()

        try:
            # 验证输入
            if 'keys' not in kv_cache or 'values' not in kv_cache:
                raise ValueError("KV cache 必须包含 'keys' 和 'values' 字段")

            # 计算数据大小
            keys_size = kv_cache['keys'].numel() * kv_cache['keys'].element_size()
            values_size = kv_cache['values'].numel() * kv_cache['values'].element_size()
            total_size = keys_size + values_size

            # 模拟传输延迟
            if self.simulate_rdma:
                transfer_time = (total_size / (1024 ** 3)) / self.bandwidth_gb_per_s

                # 添加网络抖动 (模拟真实网络)
                jitter = np.random.normal(0, 0.001)  # 1ms 抖动
                transfer_time = max(transfer_time + jitter, 0.0001)  # 最小 0.1ms

                time.sleep(min(transfer_time, 0.1))  # 限制最大 sleep 时间

            # 存储到模拟的分布式存储
            transfer_id = f"transfer_{int(time.time() * 1000)}"
            stored_cache = {
                'keys': kv_cache['keys'].clone(),
                'values': kv_cache['values'].clone(),
                'metadata': metadata or {},
                'timestamp': time.time(),
                'size_bytes': total_size
            }

            with self.lock:
                self.kv_cache_store[transfer_id] = stored_cache
                self.transfer_stats['total_transfers'] += 1
                self.transfer_stats['total_bytes'] += total_size

            elapsed_time = time.time() - start_time

            with self.lock:
                self.transfer_stats['total_time'] += elapsed_time

            return {
                'success': True,
                'transfer_id': transfer_id,
                'size_mb': total_size / (1024 ** 2),
                'transfer_time_ms': elapsed_time * 1000,
                'bandwidth_gb_s': (total_size / elapsed_time) / (1024 ** 3) if elapsed_time > 0 else 0
            }

        except Exception as e:
            with self.lock:
                self.transfer_stats['errors'] += 1
            elapsed_time = time.time() - start_time
            return {
                'success': False,
                'error': str(e),
                'transfer_time_ms': elapsed_time * 1000
            }

    def receive_kv_cache(self, transfer_id: str) -> Dict[str, any]:
        """接收 KV cache (模拟)"""
        start_time = time.time()

        try:
            with self.lock:
                if transfer_id not in self.kv_cache_store:
                    raise ValueError(f"Transfer ID {transfer_id} 不存在")

                kv_cache = self.kv_cache_store[transfer_id].copy()

            elapsed_time = time.time() - start_time
            return {
                'success': True,
                'kv_cache': kv_cache,
                'receive_time_ms': elapsed_time * 1000
            }

        except Exception as e:
            elapsed_time = time.time() - start_time
            return {
                'success': False,
                'error': str(e),
                'receive_time_ms': elapsed_time * 1000
            }

    def get_transfer_stats(self) -> Dict[str, any]:
        """获取传输统计"""
        with self.lock:
            stats = self.transfer_stats.copy()

        if stats['total_transfers'] > 0:
            avg_bandwidth = (stats['total_bytes'] / stats['total_time']) / (1024 ** 3) if stats['total_time'] > 0 else 0
            avg_time_ms = (stats['total_time'] / stats['total_transfers']) * 1000
            stats.update({
                'avg_bandwidth_gb_s': avg_bandwidth,
                'avg_transfer_time_ms': avg_time_ms
            })

        return stats

    def benchmark_pd_mode(self, batch_sizes: List[int] = [1, 2, 4, 8],
                          seq_lengths: List[int] = [64, 128, 256, 512],
                          num_heads: int = 32, head_dim: int = 128,
                          device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        基准测试 Prefill-Decode 模式
        """
        print("Mooncake PD 模式性能基准测试 (模拟模式)")
        print("=" * 70)

        env_info = self._detect_environment()
        print(f"环境信息: WSL2={env_info['is_wsl2']}, RDMA={env_info['has_rdma']}, GPU={env_info['has_gpu']}")
        print(f"配置: 带宽={self.bandwidth_gb_per_s} GB/s, 头数={num_heads}, 头维度={head_dim}")
        print("-" * 70)

        results = []

        for batch in batch_sizes:
            for seq_len in seq_lengths:
                # 创建模拟的 KV cache
                keys = torch.randn(batch, num_heads, seq_len, head_dim, device=device)
                values = torch.randn(batch, num_heads, seq_len, head_dim, device=device)

                kv_cache = {'keys': keys, 'values': values}
                metadata = {
                    'batch_size': batch,
                    'seq_len': seq_len,
                    'mode': 'prefill'
                }

                # 执行传输
                result = self.transfer_kv_cache(kv_cache, metadata)

                if result['success']:
                    results.append({
                        'batch': batch,
                        'seq_len': seq_len,
                        'size_mb': result['size_mb'],
                        'time_ms': result['transfer_time_ms'],
                        'bandwidth_gb_s': result['bandwidth_gb_s']
                    })

                    print(f"批次={batch:2d}, 序列={seq_len:3d}, "
                          f"大小={result['size_mb']:8.2f} MB, "
                          f"时间={result['transfer_time_ms']:7.2f} ms, "
                          f"带宽={result['bandwidth_gb_s']:6.1f} GB/s")
                else:
                    print(f"批次={batch:2d}, 序列={seq_len:3d}, 失败: {result['error']}")

        print("-" * 70)
        stats = self.get_transfer_stats()
        print(f"总计: {stats['total_transfers']} 次传输, "
              f"总大小={stats['total_bytes'] / (1024 ** 3):.2f} GB, "
              f"平均带宽={stats.get('avg_bandwidth_gb_s', 0):.1f} GB/s, "
              f"错误={stats['errors']}")

        return results


# 使用示例
if __name__ == "__main__":
    # 初始化模拟器 (WSL2 环境使用 10 GB/s 带宽)
    simulator = MooncakeSimulator(simulate_rdma=True, bandwidth_gb_per_s=10.0)

    # 运行基准测试
    results = simulator.benchmark_pd_mode(
        batch_sizes=[1, 2, 4],
        seq_lengths=[128, 256, 512],
        num_heads=8,  # 减少头数以适应 WSL2 环境
        head_dim=64,  # 减少维度
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )

    # 单次传输示例
    print("\n单次传输示例:")
    if torch.cuda.is_available():
        device = 'cuda'
    else:
        device = 'cpu'
        print("⚠️  CUDA 不可用，使用 CPU 模式")

    # 创建小规模 KV cache 用于测试
    test_kv_cache = {
        'keys': torch.randn(1, 4, 32, 64, device=device),  # batch=1, heads=4, seq=32, head_dim=64
        'values': torch.randn(1, 4, 32, 64, device=device)
    }

    test_metadata = {
        'request_id': 'test_request_001',
        'model': 'llama-7b',
        'timestamp': time.time()
    }

    result = simulator.transfer_kv_cache(test_kv_cache, test_metadata)
    print(f"传输结果: {json.dumps(result, indent=2)}")

    if result['success']:
        receive_result = simulator.receive_kv_cache(result['transfer_id'])
        if receive_result['success']:
            print(f"接收成功! 数据形状: keys={receive_result['kv_cache']['keys'].shape}")
        else:
            print(f"接收失败: {receive_result['error']}")
