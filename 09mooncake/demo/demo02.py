"""
2. KV Cache 管理 (demo_kv_cache.py)
"""
import torch
import time
import json
from collections import OrderedDict


class MooncakeKVCacheManager:
    """Mooncake KV Cache 管理器 - WSL CUDA 环境专用"""

    def __init__(self, max_cache_size_gb=1.0):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.max_cache_size_bytes = max_cache_size_gb * 1024 ** 3
        self.cache = OrderedDict()
        self.current_size_bytes = 0
        print(f"✓ KV Cache 管理器初始化 (设备: {self.device}, 最大缓存: {max_cache_size_gb} GB)")

    def _get_tensor_size(self, tensor):
        """获取张量大小（字节）"""
        return tensor.numel() * tensor.element_size()

    def store_kv_cache(self, request_id, kv_cache, metadata=None):
        """
        存储 KV cache
        
        Args:
            request_id: 请求ID
            kv_cache: 包含'keys'和'values'的字典
            metadata: 附加元数据
        
        Returns:
            存储结果
        """
        start_time = time.time()

        try:
            # 验证 KV cache
            if 'keys' not in kv_cache or 'values' not in kv_cache:
                raise ValueError("KV cache 必须包含 'keys' 和 'values' 字段")

            # 计算缓存大小
            keys_size = self._get_tensor_size(kv_cache['keys'])
            values_size = self._get_tensor_size(kv_cache['values'])
            total_size = keys_size + values_size

            # 检查缓存空间
            if self.current_size_bytes + total_size > self.max_cache_size_bytes:
                # LRU 缓存淘汰
                freed_size = 0
                while self.current_size_bytes + total_size > self.max_cache_size_bytes and self.cache:
                    oldest_id, oldest_cache = self.cache.popitem(last=False)
                    freed_size += self._get_tensor_size(oldest_cache['keys']) + self._get_tensor_size(
                        oldest_cache['values'])
                    self.current_size_bytes -= freed_size
                    print(f"  缓存淘汰: 淘汰请求 {oldest_id}, 释放 {freed_size / (1024 * 1024):.2f} MB")

            # 存储 KV cache
            self.cache[request_id] = {
                'keys': kv_cache['keys'].clone(),
                'values': kv_cache['values'].clone(),
                'metadata': metadata or {},
                'timestamp': time.time(),
                'size_bytes': total_size
            }

            self.current_size_bytes += total_size

            elapsed_time = time.time() - start_time

            return {
                'success': True,
                'request_id': request_id,
                'size_mb': total_size / (1024 * 1024),
                'store_time_ms': elapsed_time * 1000,
                'current_cache_usage_mb': self.current_size_bytes / (1024 * 1024),
                'cache_count': len(self.cache)
            }

        except Exception as e:
            elapsed_time = time.time() - start_time
            return {
                'success': False,
                'error': str(e),
                'store_time_ms': elapsed_time * 1000
            }

    def retrieve_kv_cache(self, request_id):
        """检索 KV cache"""
        start_time = time.time()

        try:
            if request_id not in self.cache:
                raise ValueError(f"请求ID {request_id} 不存在于缓存中")

            cache_entry = self.cache[request_id]
            elapsed_time = time.time() - start_time

            return {
                'success': True,
                'kv_cache': {
                    'keys': cache_entry['keys'].clone(),
                    'values': cache_entry['values'].clone()
                },
                'metadata': cache_entry['metadata'],
                'retrieve_time_ms': elapsed_time * 1000
            }

        except Exception as e:
            elapsed_time = time.time() - start_time
            return {
                'success': False,
                'error': str(e),
                'retrieve_time_ms': elapsed_time * 1000
            }

    def delete_kv_cache(self, request_id):
        """删除 KV cache"""
        try:
            if request_id not in self.cache:
                return {'success': False, 'error': f'请求ID {request_id} 不存在'}

            cache_entry = self.cache.pop(request_id)
            self.current_size_bytes -= cache_entry['size_bytes']

            return {
                'success': True,
                'deleted_size_mb': cache_entry['size_bytes'] / (1024 * 1024),
                'remaining_cache_usage_mb': self.current_size_bytes / (1024 * 1024)
            }

        except Exception as e:
            return {'success': False, 'error': str(e)}


def demo_kv_cache():
    """KV Cache 管理示例"""
    print("=== Mooncake KV Cache 管理示例 ===")

    # 初始化 KV Cache 管理器 (512MB 缓存)
    kv_manager = MooncakeKVCacheManager(max_cache_size_gb=0.5)

    # 创建测试 KV cache
    batch_size, num_heads, seq_len, head_dim = 2, 8, 128, 64
    device = kv_manager.device

    kv_cache = {
        'keys': torch.randn(batch_size, num_heads, seq_len, head_dim, device=device),
        'values': torch.randn(batch_size, num_heads, seq_len, head_dim, device=device)
    }

    request_id = f"req_{int(time.time())}"
    metadata = {
        'model': 'llama-7b',
        'timestamp': time.time(),
        'context_length': seq_len
    }

    print(f"KV Cache 形状:")
    print(f"  Keys: {kv_cache['keys'].shape}")
    print(f"  Values: {kv_cache['values'].shape}")
    print(f"  请求ID: {request_id}")

    # 存储 KV cache
    store_result = kv_manager.store_kv_cache(request_id, kv_cache, metadata)

    if store_result['success']:
        print("\n✓ KV Cache 存储成功!")
        print(f"缓存大小: {store_result['size_mb']:.2f} MB")
        print(f"存储时间: {store_result['store_time_ms']:.2f} ms")
        print(f"当前缓存使用: {store_result['current_cache_usage_mb']:.2f} MB")
        print(f"缓存条数: {store_result['cache_count']}")

        # 检索 KV cache
        retrieve_result = kv_manager.retrieve_kv_cache(request_id)

        if retrieve_result['success']:
            print("\n✓ KV Cache 检索成功!")
            print(f"检索时间: {retrieve_result['retrieve_time_ms']:.2f} ms")
            print(f"检索到的 Keys 形状: {retrieve_result['kv_cache']['keys'].shape}")
            print(f"检索到的 Values 形状: {retrieve_result['kv_cache']['values'].shape}")
            print(f"元数据: {json.dumps(retrieve_result['metadata'], indent=2)[:100]}...")

            # 删除 KV cache
            delete_result = kv_manager.delete_kv_cache(request_id)

            if delete_result['success']:
                print("\n✓ KV Cache 删除成功!")
                print(f"删除大小: {delete_result['deleted_size_mb']:.2f} MB")
                print(f"剩余缓存使用: {delete_result['remaining_cache_usage_mb']:.2f} MB")
            else:
                print(f"\n✗ KV Cache 删除失败: {delete_result['error']}")
        else:
            print(f"\n✗ KV Cache 检索失败: {retrieve_result['error']}")
    else:
        print(f"\n✗ KV Cache 存储失败: {store_result['error']}")


if __name__ == "__main__":
    demo_kv_cache()
