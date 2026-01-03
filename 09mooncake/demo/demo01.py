"""
1. Transfer Engine 基础传输 (demo_transfer_engine.py)
"""
import torch
import numpy as np
import time
import json


class MooncakeTransferEngineSimulator:
    """Mooncake Transfer Engine 模拟器 - WSL CUDA 环境专用"""

    def __init__(self, bandwidth_gb_per_s=10.0):
        self.bandwidth_gb_per_s = bandwidth_gb_per_s
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"✓ Transfer Engine 模拟器初始化 (设备: {self.device}, 带宽: {bandwidth_gb_per_s} GB/s)")

    def initiate_transfer(self, source_tensor, target_tensor=None, metadata=None):
        """
        模拟数据传输

        Args:
            source_tensor: 源张量 (PyTorch tensor)
            target_tensor: 目标张量 (可选，如果为None则创建新张量)
            metadata: 传输元数据 (字典)

        Returns:
            传输结果字典
        """
        start_time = time.time()

        try:
            # 验证输入
            if not isinstance(source_tensor, torch.Tensor):
                raise ValueError("源数据必须是PyTorch张量")

            # 计算数据大小
            data_size_bytes = source_tensor.numel() * source_tensor.element_size()
            data_size_mb = data_size_bytes / (1024 * 1024)

            # 模拟传输延迟
            transfer_time = (data_size_bytes / (1024 ** 3)) / self.bandwidth_gb_per_s
            transfer_time = max(transfer_time, 0.0001)  # 最小0.1ms

            # 模拟网络抖动
            jitter = np.random.normal(0, 0.0005)  # 0.5ms抖动
            transfer_time = max(transfer_time + jitter, 0.0001)

            time.sleep(transfer_time)

            # 创建目标张量（如果未提供）
            if target_tensor is None:
                target_tensor = torch.zeros_like(source_tensor, device=self.device)

            # 模拟数据复制
            target_tensor.copy_(source_tensor)

            elapsed_time = time.time() - start_time

            return {
                'success': True,
                'source_shape': list(source_tensor.shape),
                'target_shape': list(target_tensor.shape),
                'data_size_mb': data_size_mb,
                'transfer_time_ms': elapsed_time * 1000,
                'bandwidth_gb_s': (data_size_bytes / elapsed_time) / (1024 ** 3) if elapsed_time > 0 else 0,
                'metadata': metadata or {}
            }

        except Exception as e:
            elapsed_time = time.time() - start_time
            return {
                'success': False,
                'error': str(e),
                'transfer_time_ms': elapsed_time * 1000
            }


def demo_transfer_engine():
    """Transfer Engine 基础传输示例"""
    print("=== Mooncake Transfer Engine 基础传输示例 ===")

    # 初始化模拟器
    engine = MooncakeTransferEngineSimulator(bandwidth_gb_per_s=8.0)  # WSL环境带宽限制

    # 创建测试数据
    batch_size, seq_len, hidden_dim = 2, 128, 64
    source_data = torch.randn(batch_size, seq_len, hidden_dim, device=engine.device)

    print(f"源数据形状: {source_data.shape}")
    print(f"源数据设备: {source_data.device}")
    print(f"数据大小: {source_data.numel() * source_data.element_size() / (1024 * 1024):.2f} MB")

    # 执行传输
    result = engine.initiate_transfer(
        source_tensor=source_data,
        metadata={
            'source': 'prefill_node',
            'destination': 'decode_node',
            'protocol': 'simulated_rdma'
        }
    )

    if result['success']:
        print("\n✓ 传输成功!")
        print(f"数据大小: {result['data_size_mb']:.2f} MB")
        print(f"传输时间: {result['transfer_time_ms']:.2f} ms")
        print(f"有效带宽: {result['bandwidth_gb_s']:.2f} GB/s")
        print(f"元数据: {json.dumps(result['metadata'], indent=2)}")
    else:
        print(f"\n✗ 传输失败: {result['error']}")


if __name__ == "__main__":
    demo_transfer_engine()
