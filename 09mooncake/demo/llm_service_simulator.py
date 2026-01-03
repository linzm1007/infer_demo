# pd_mode_example.py
from typing import Dict

import torch
import time
from mooncake_simulator import MooncakeSimulator
from mooncake_config import MooncakeConfig


class LLMServiceSimulator:
    """LLM 服务模拟器 - 展示 Prefill-Decode 模式"""

    def __init__(self, config=None):
        self.config = config or MooncakeConfig.load_config()
        self.simulator = MooncakeSimulator(
            simulate_rdma=self.config['transfer']['simulate_rdma'],
            bandwidth_gb_per_s=self.config['transfer']['bandwidth_gb_per_s']
        )
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"LLM 服务模拟器初始化完成 (设备: {self.device})")

    def prefill_phase(self, batch_size: int, seq_len: int, num_heads: int, head_dim: int):
        """Prefill 阶段 - 生成完整的 KV cache"""
        print(f"\n=== Prefill 阶段 (批次={batch_size}, 序列长度={seq_len}) ===")

        # 模拟 Prefill 计算
        start_time = time.time()

        # 生成随机的 KV cache
        keys = torch.randn(batch_size, num_heads, seq_len, head_dim, device=self.device)
        values = torch.randn(batch_size, num_heads, seq_len, head_dim, device=self.device)

        # 模拟计算时间
        compute_time = 0.1 * batch_size * seq_len / 1024  # 简化的计算模型
        time.sleep(compute_time)

        prefill_time = time.time() - start_time

        print(f"✓ Prefill 计算完成 (时间: {prefill_time:.4f} 秒)")
        print(f"  KV cache 形状: keys={keys.shape}, values={values.shape}")

        return {'keys': keys, 'values': values}

    def transfer_to_decode_node(self, kv_cache: Dict[str, torch.Tensor], request_id: str):
        """传输到 Decode 节点"""
        print(f"\n=== 传输到 Decode 节点 (请求ID: {request_id}) ===")

        metadata = {
            'request_id': request_id,
            'timestamp': time.time(),
            'source': 'prefill_node',
            'target': 'decode_node'
        }

        result = self.simulator.transfer_kv_cache(kv_cache, metadata)

        if result['success']:
            print(f"✓ 传输成功! 大小: {result['size_mb']:.2f} MB, 时间: {result['transfer_time_ms']:.2f} ms")
            return result['transfer_id']
        else:
            print(f"✗ 传输失败: {result['error']}")
            return None

    def decode_phase(self, transfer_id: str, num_tokens: int = 10):
        """Decode 阶段 - 使用传输的 KV cache 生成 token"""
        print(f"\n=== Decode 阶段 (请求ID: {transfer_id}) ===")

        # 接收 KV cache
        receive_result = self.simulator.receive_kv_cache(transfer_id)

        if not receive_result['success']:
            print(f"✗ 接收失败: {receive_result['error']}")
            return None

        kv_cache = receive_result['kv_cache']
        keys = kv_cache['keys']
        values = kv_cache['values']

        print(f"✓ 接收成功! KV cache 形状: keys={keys.shape}, values={values.shape}")
        print(f"  接收时间: {receive_result['receive_time_ms']:.2f} ms")

        # 模拟 Decode 生成
        generated_tokens = []
        decode_start_time = time.time()

        for i in range(num_tokens):
            # 模拟单 token 生成
            token_time = 0.01 * (i + 1)  # 随着序列增长，时间略有增加
            time.sleep(token_time)
            generated_tokens.append(f"token_{i}")

            print(f"  生成 token {i + 1}/{num_tokens}: {generated_tokens[-1]} (时间: {token_time:.4f} 秒)")

        decode_time = time.time() - decode_start_time
        total_time = decode_time + receive_result['receive_time_ms'] / 1000

        print(f"\n✓ Decode 阶段完成!")
        print(f"  生成 {num_tokens} 个 tokens, 总时间: {total_time:.4f} 秒")
        print(f"  平均 token 生成时间: {decode_time / num_tokens:.4f} 秒/token")

        return {
            'tokens': generated_tokens,
            'total_time_s': total_time,
            'avg_token_time_s': decode_time / num_tokens,
            'kv_cache_size_mb': kv_cache['size_bytes'] / (1024 ** 2)
        }

    def run_pd_mode_demo(self):
        """运行完整的 PD 模式演示"""
        print("Mooncake Prefill-Decode 模式演示 (WSL2 模拟模式)")
        print("=" * 80)

        # 配置
        batch_size = 2
        seq_len = 128
        num_heads = 8
        head_dim = 64
        request_id = f"req_{int(time.time())}"

        # 1. Prefill 阶段
        kv_cache = self.prefill_phase(batch_size, seq_len, num_heads, head_dim)

        if kv_cache is None:
            return

        # 2. 传输到 Decode 节点
        transfer_id = self.transfer_to_decode_node(kv_cache, request_id)

        if transfer_id is None:
            return

        # 3. Decode 阶段
        decode_result = self.decode_phase(transfer_id, num_tokens=5)

        # 4. 显示统计
        print("\n" + "=" * 80)
        print("性能统计:")
        stats = self.simulator.get_transfer_stats()
        print(f"总传输次数: {stats['total_transfers']}")
        print(f"总传输数据: {stats['total_bytes'] / (1024 ** 3):.2f} GB")
        print(f"平均传输带宽: {stats.get('avg_bandwidth_gb_s', 0):.1f} GB/s")
        print(f"总错误次数: {stats['errors']}")

        if decode_result:
            print(f"\n端到端延迟 (Prefill + Transfer + Decode): {decode_result['total_time_s']:.4f} 秒")
            print(f"吞吐量: {5 / decode_result['total_time_s']:.2f} tokens/秒")


# 运行演示
if __name__ == "__main__":
    service = LLMServiceSimulator()
    service.run_pd_mode_demo()
