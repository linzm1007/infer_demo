"""
6. 容错与恢复机制 (demo_fault_tolerance.py)
"""
import torch
import time
import random
import threading
from enum import Enum


class TransferStatus(Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    RETRYING = "retrying"


class MooncakeFaultToleranceSimulator:
    """Mooncake 容错与恢复机制模拟器"""

    def __init__(self, max_retries=3, timeout_seconds=30):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self.active_transfers = {}
        self.transfer_history = {}

        print(f"✓ 容错机制模拟器初始化 (设备: {self.device})")
        print(f"  最大重试次数: {max_retries}")
        print(f"  超时时间: {timeout_seconds} 秒")

    def _simulate_transfer_with_failure(self, tensor, failure_probability=0.2):
        """模拟可能失败的传输"""
        # 模拟传输时间
        data_size_gb = (tensor.numel() * tensor.element_size()) / (1024 ** 3)
        transfer_time = data_size_gb / 8.0  # 8 GB/s 模拟带宽
        transfer_time = max(transfer_time, 0.001)  # 最小1ms

        # 模拟网络抖动
        jitter = random.uniform(0, 0.001)  # 0-1ms 抖动
        transfer_time += jitter

        # 检查是否失败
        if random.random() < failure_probability:
            # 模拟部分传输后失败
            partial_time = transfer_time * random.uniform(0.3, 0.8)
            time.sleep(partial_time)
            raise ConnectionError(f"网络中断: 传输在 {partial_time:.4f} 秒后失败")

        # 完整传输
        time.sleep(transfer_time)
        return True

    def transfer_with_retry(self, request_id, tensor, metadata=None):
        """带重试机制的传输"""
        print(f"\n{'=' * 50}")
        print(f"带容错的传输 (请求ID: {request_id})")

        self.active_transfers[request_id] = {
            'status': TransferStatus.PENDING,
            'start_time': time.time(),
            'retry_count': 0,
            'metadata': metadata or {}
        }

        try:
            for attempt in range(self.max_retries + 1):
                self.active_transfers[request_id]['status'] = TransferStatus.IN_PROGRESS
                self.active_transfers[request_id]['retry_count'] = attempt

                print(f"  尝试 {attempt + 1}/{self.max_retries + 1}...")

                try:
                    # 模拟传输 (20%失败概率)
                    failure_prob = 0.2 if attempt < self.max_retries else 0.0
                    success = self._simulate_transfer_with_failure(tensor, failure_prob)

                    if success:
                        self.active_transfers[request_id]['status'] = TransferStatus.COMPLETED
                        elapsed_time = time.time() - self.active_transfers[request_id]['start_time']

                        result = {
                            'success': True,
                            'request_id': request_id,
                            'attempts': attempt + 1,
                            'total_time_ms': elapsed_time * 1000,
                            'data_size_mb': (tensor.numel() * tensor.element_size()) / (1024 * 1024),
                            'metadata': metadata or {}
                        }

                        self.transfer_history[request_id] = result
                        del self.active_transfers[request_id]

                        print(f"✓ 传输成功! 尝试次数: {attempt + 1}, 总时间: {elapsed_time * 1000:.2f} ms")
                        return result

                except Exception as e:
                    print(f"  ✗ 尝试 {attempt + 1} 失败: {str(e)}")

                    if attempt < self.max_retries:
                        # 指数退避重试
                        wait_time = (2 ** attempt) * 0.1  # 0.1s, 0.2s, 0.4s...
                        print(f"    等待 {wait_time:.2f} 秒后重试...")
                        time.sleep(wait_time)
                        self.active_transfers[request_id]['status'] = TransferStatus.RETRYING
                    else:
                        # 达到最大重试次数
                        elapsed_time = time.time() - self.active_transfers[request_id]['start_time']
                        result = {
                            'success': False,
                            'request_id': request_id,
                            'attempts': attempt + 1,
                            'total_time_ms': elapsed_time * 1000,
                            'error': str(e),
                            'metadata': metadata or {}
                        }

                        self.active_transfers[request_id]['status'] = TransferStatus.FAILED
                        self.transfer_history[request_id] = result

                        print(f"✗ 传输最终失败! 尝试次数: {attempt + 1}, 错误: {str(e)}")
                        return result

            return {'success': False, 'error': '未知错误'}

        except Exception as e:
            self.active_transfers[request_id]['status'] = TransferStatus.FAILED
            return {'success': False, 'error': str(e)}

    def monitor_active_transfers(self):
        """监控活跃传输"""
        while True:
            if not self.active_transfers:
                time.sleep(1)
                continue

            print(f"\n{'-' * 50}")
            print("活跃传输监控:")

            current_time = time.time()
            to_remove = []

            for req_id, info in self.active_transfers.items():
                elapsed_time = current_time - info['start_time']

                if elapsed_time > self.timeout_seconds:
                    print(f"  ⚠️  请求 {req_id} 超时! (状态: {info['status'].value})")
                    info['status'] = TransferStatus.FAILED
                    to_remove.append(req_id)
                else:
                    print(f"  请求 {req_id}: 状态={info['status'].value}, "
                          f"重试次数={info['retry_count']}, "
                          f"运行时间={elapsed_time:.2f} 秒")

            for req_id in to_remove:
                if req_id in self.active_transfers:
                    del self.active_transfers[req_id]

            time.sleep(2)


def demo_fault_tolerance():
    """容错与恢复机制示例"""
    print("=== Mooncake 容错与恢复机制示例 ===")

    # 初始化容错模拟器
    ft_simulator = MooncakeFaultToleranceSimulator(max_retries=3, timeout_seconds=10)

    # 启动监控线程
    monitor_thread = threading.Thread(target=ft_simulator.monitor_active_transfers, daemon=True)
    monitor_thread.start()

    # 创建测试数据
    test_cases = [
        {
            'request_id': f"req_success_{int(time.time())}",
            'size_mb': 10,
            'expected_success': True
        },
        {
            'request_id': f"req_retry_{int(time.time())}",
            'size_mb': 50,
            'expected_success': True  # 带重试的成功
        },
        {
            'request_id': f"req_fail_{int(time.time())}",
            'size_mb': 100,
            'expected_success': False  # 最终失败
        }
    ]

    results = []

    for test_case in test_cases:
        print(f"\n{'#' * 60}")
        print(f"测试用例: {test_case['request_id']}")
        print(f"数据大小: {test_case['size_mb']} MB")
        print(f"预期结果: {'成功' if test_case['expected_success'] else '失败'}")
        print(f"{'#' * 60}")

        # 生成测试数据
        num_elements = int(test_case['size_mb'] * 1024 * 1024 / 4)  # float32
        tensor = torch.randn(num_elements, device=ft_simulator.device)

        # 执行带容错的传输
        result = ft_simulator.transfer_with_retry(
            request_id=test_case['request_id'],
            tensor=tensor,
            metadata={
                'test_case': test_case['request_id'],
                'data_size_mb': test_case['size_mb'],
                'timestamp': time.time()
            }
        )

        results.append(result)
        time.sleep(1)  # 间隔时间

    # 显示最终结果
    print(f"\n{'=' * 60}")
    print("测试结果汇总")
    print(f"{'=' * 60}")

    for result in results:
        status = "✓ 成功" if result['success'] else "✗ 失败"
        print(f"\n请求ID: {result['request_id']}")
        print(f"状态: {status}")
        print(f"尝试次数: {result['attempts']}")
        print(f"总时间: {result['total_time_ms']:.2f} ms")
        print(f"数据大小: {result['data_size_mb']:.2f} MB")

        if not result['success']:
            print(f"错误信息: {result['error']}")

    # 显示历史记录
    print(f"\n{'-' * 50}")
    print("传输历史记录:")
    print(f"  总传输次数: {len(ft_simulator.transfer_history)}")
    success_count = sum(1 for r in ft_simulator.transfer_history.values() if r['success'])
    print(f"  成功次数: {success_count}")
    print(f"  失败次数: {len(ft_simulator.transfer_history) - success_count}")


if __name__ == "__main__":
    demo_fault_tolerance()
