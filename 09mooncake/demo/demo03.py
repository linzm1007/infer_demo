"""
3. Prefill-Decode 模式 (demo_pd_mode.py)
"""
import torch
import time
import threading
import numpy as np
from queue import Queue


class MooncakePDModeSimulator:
    """Mooncake Prefill-Decode 模式模拟器"""

    def __init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.transfer_bandwidth_gb_s = 8.0  # WSL环境模拟带宽
        self.kv_cache_store = {}
        self.request_queue = Queue()
        self.results = {}

        print(f"✓ PD 模式模拟器初始化 (设备: {self.device})")

    def _prefill_node(self, batch_size, seq_len, num_heads, head_dim):
        """Prefill 节点模拟"""
        print(f"\n{'=' * 50}")
        print(f"Prefill 节点处理 (批次={batch_size}, 序列长度={seq_len})")

        # 模拟 Prefill 计算
        start_time = time.time()

        # 生成随机 KV cache
        keys = torch.randn(batch_size, num_heads, seq_len, head_dim, device=self.device)
        values = torch.randn(batch_size, num_heads, seq_len, head_dim, device=self.device)

        # 模拟计算时间 (与序列长度成正比)
        compute_time = 0.001 * batch_size * seq_len  # 1ms per token per batch
        time.sleep(compute_time)

        prefill_time = time.time() - start_time

        print(f"✓ Prefill 计算完成 (时间: {prefill_time:.4f} 秒)")
        print(f"  KV cache 形状: keys={keys.shape}, values={values.shape}")

        return {'keys': keys, 'values': values, 'prefill_time': prefill_time}

    def _transfer_kv_cache(self, request_id, kv_cache):
        """传输 KV cache 模拟"""
        print(f"\n{'-' * 50}")
        print(f"传输 KV cache (请求ID: {request_id})")

        keys_size = kv_cache['keys'].numel() * kv_cache['keys'].element_size()
        values_size = kv_cache['values'].numel() * kv_cache['values'].element_size()
        total_size = keys_size + values_size

        # 模拟传输时间
        transfer_time = (total_size / (1024 ** 3)) / self.transfer_bandwidth_gb_s
        transfer_time = max(transfer_time, 0.001)  # 最小1ms

        print(f"  KV cache 大小: {total_size / (1024 * 1024):.2f} MB")
        print(f"  预估传输时间: {transfer_time * 1000:.2f} ms")

        time.sleep(transfer_time)

        # 存储到共享存储
        self.kv_cache_store[request_id] = {
            'keys': kv_cache['keys'].clone(),
            'values': kv_cache['values'].clone(),
            'timestamp': time.time()
        }

        print(f"✓ KV cache 传输完成 (请求ID: {request_id})")
        return transfer_time

    def _decode_node(self, request_id, num_tokens=5):
        """Decode 节点模拟"""
        print(f"\n{'=' * 50}")
        print(f"Decode 节点处理 (请求ID: {request_id}, 生成tokens: {num_tokens})")

        # 检索 KV cache
        if request_id not in self.kv_cache_store:
            print(f"✗ KV cache 未找到 (请求ID: {request_id})")
            return None

        kv_cache = self.kv_cache_store[request_id]
        keys = kv_cache['keys']
        values = kv_cache['values']

        print(f"✓ KV cache 检索成功!")
        print(f"  Keys 形状: {keys.shape}")
        print(f"  Values 形状: {values.shape}")

        # 模拟 Decode 生成
        generated_tokens = []
        decode_start_time = time.time()

        for i in range(num_tokens):
            # 模拟单 token 生成 (时间随序列增长)
            token_time = 0.005 * (keys.shape[2] + i) / 100  # 5ms per 100 tokens
            time.sleep(token_time)
            token_id = np.random.randint(1000, 10000)
            generated_tokens.append(f"token_{token_id}")

            print(f"  生成 token {i + 1}/{num_tokens}: {generated_tokens[-1]} (时间: {token_time:.4f} 秒)")

        decode_time = time.time() - decode_start_time

        print(f"\n✓ Decode 阶段完成!")
        print(f"  生成 {num_tokens} 个 tokens, 总时间: {decode_time:.4f} 秒")
        print(f"  平均 token 生成时间: {decode_time / num_tokens:.4f} 秒/token")

        return {
            'tokens': generated_tokens,
            'total_time': decode_time,
            'avg_token_time': decode_time / num_tokens,
            'kv_cache_shape': list(keys.shape)
        }

    def process_request(self, request_id, batch_size, seq_len, num_tokens=5):
        """处理单个请求"""

        # 1. Prefill 阶段
        kv_cache_result = self._prefill_node(batch_size, seq_len, num_heads=8, head_dim=64)
        if kv_cache_result is None:
            return

        # 2. 传输 KV cache
        transfer_time = self._transfer_kv_cache(request_id, {
            'keys': kv_cache_result['keys'],
            'values': kv_cache_result['values']
        })

        # 3. Decode 阶段
        decode_result = self._decode_node(request_id, num_tokens)

        if decode_result:
            # 4. 计算端到端延迟
            end_to_end_time = kv_cache_result['prefill_time'] + transfer_time + decode_result['total_time']

            result = {
                'request_id': request_id,
                'batch_size': batch_size,
                'seq_len': seq_len,
                'num_tokens': num_tokens,
                'prefill_time': kv_cache_result['prefill_time'],
                'transfer_time': transfer_time,
                'decode_time': decode_result['total_time'],
                'end_to_end_time': end_to_end_time,
                'tokens_per_second': num_tokens / end_to_end_time,
                'tokens': decode_result['tokens']
            }

            self.results[request_id] = result
            return result

        return None


def demo_pd_mode():
    """Prefill-Decode 模式示例"""
    print("=== Mooncake Prefill-Decode 模式示例 ===")

    # 初始化模拟器
    simulator = MooncakePDModeSimulator()

    # 配置测试参数
    test_cases = [
        {'batch_size': 1, 'seq_len': 64, 'num_tokens': 5},
        {'batch_size': 2, 'seq_len': 128, 'num_tokens': 10},
        {'batch_size': 4, 'seq_len': 256, 'num_tokens': 15}
    ]

    all_results = []

    for i, test_case in enumerate(test_cases):
        print(f"\n{'#' * 60}")
        print(f"测试用例 {i + 1}/{len(test_cases)}: 批次={test_case['batch_size']}, 序列长度={test_case['seq_len']}")
        print(f"{'#' * 60}")

        request_id = f"req_{int(time.time())}_{i}"
        result = simulator.process_request(
            request_id=request_id,
            batch_size=test_case['batch_size'],
            seq_len=test_case['seq_len'],
            num_tokens=test_case['num_tokens']
        )

        if result:
            all_results.append(result)
            print(f"\n✓ 请求 {request_id} 处理完成!")
            print(f"  端到端延迟: {result['end_to_end_time']:.4f} 秒")
            print(f"  吞吐量: {result['tokens_per_second']:.2f} tokens/秒")
            print(f"  生成的 tokens: {', '.join(result['tokens'][:3])}...")

        # 模拟请求间隔
        if i < len(test_cases) - 1:
            time.sleep(0.5)

    # 显示汇总结果
    print(f"\n{'=' * 60}")
    print("测试结果汇总")
    print(f"{'=' * 60}")

    for result in all_results:
        print(f"\n请求ID: {result['request_id']}")
        print(f"配置: 批次={result['batch_size']}, 序列长度={result['seq_len']}, 生成tokens={result['num_tokens']}")
        print(f"Prefill 时间: {result['prefill_time']:.4f} 秒")
        print(f"传输时间: {result['transfer_time']:.4f} 秒")
        print(f"Decode 时间: {result['decode_time']:.4f} 秒")
        print(f"端到端延迟: {result['end_to_end_time']:.4f} 秒")
        print(f"吞吐量: {result['tokens_per_second']:.2f} tokens/秒")


if __name__ == "__main__":
    demo_pd_mode()
