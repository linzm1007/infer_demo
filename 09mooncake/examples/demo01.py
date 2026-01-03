"""
Mooncake KVCache - Prefill/Decode 分离演示
独立可执行版，模拟LLM推理中的Prefill（预填充）和Decode（解码）阶段


代码核心逻辑解释
核心概念区分：
Prefill 阶段：处理输入 Prompt，分词后生成初始的 KV 缓存并存储到 Mooncake，这是一次性的 “预填充” 操作，数据量较大。
Decode 阶段：逐 Token 生成输出，每一步都会复用Prefill 阶段的 KV 缓存，仅新增当前 Token 的缓存数据，这是 LLM 推理中性能关键的阶段。
关键实现细节：
LLMInferenceSimulator：封装了 Prefill/Decode 的核心逻辑，通过session_id区分不同会话的 KV 缓存，避免冲突。
_generate_kv_cache_key：为每一步的 KV 缓存生成唯一键（会话 ID + 步骤），确保缓存隔离。
性能监控：分别记录prefill/decode/cleanup_session的耗时、成功率和数据大小，便于分析两个阶段的性能差异。
运行方式：
直接运行该脚本即可，无需依赖外部文件（整合了所有必要的 Mooncake 核心代码）。
运行后会输出 Prefill/Decode 的执行过程、缓存统计、性能数据和最终清理结果。
总结
Prefill 阶段：一次性处理 Prompt，生成并存储全量初始 KV 缓存，数据量大、耗时相对较长。
Decode 阶段：逐 Token 生成，核心是复用Prefill 的 KV 缓存，仅新增当前 Token 的缓存，耗时短、高频执行。
Mooncake 作用：为两个阶段提供线程安全的 KV 缓存管理，支持 TTL 过期、缓存统计和性能监控，适配 LLM 推理的缓存需求。
"""

import time
import threading
import random
from typing import Any, Dict, List, Optional
from dataclasses import dataclass
from collections import defaultdict


# ====================== 核心 Mooncake 实现 ======================
class SimpleMooncake:
    """简化版 Mooncake KVCache 实现"""

    def __init__(self):
        self.storage: Dict[str, Dict[str, Any]] = {}
        self.access_log: List[Dict[str, Any]] = []
        self._lock = threading.RLock()  # 线程安全锁

    def put(self, key: str, value: Any, ttl: int = 3600) -> bool:
        """存储KV缓存数据"""
        try:
            current_time = time.time()
            with self._lock:
                self.storage[key] = {
                    'value': value,
                    'created_at': current_time,
                    'ttl': ttl,
                    'access_count': 0
                }
            return True
        except Exception as e:
            print(f"Put error: {e}")
            return False

    def get(self, key: str) -> Optional[Any]:
        """获取KV缓存数据（自动检查过期）"""
        try:
            current_time = time.time()
            with self._lock:
                if key in self.storage:
                    data = self.storage[key]
                    # 检查TTL过期
                    if current_time - data['created_at'] > data['ttl']:
                        del self.storage[key]
                        return None
                    # 更新访问统计
                    data['access_count'] += 1
                    self.access_log.append({
                        'key': key,
                        'timestamp': current_time,
                        'operation': 'get'
                    })
                    return data['value']
            return None
        except Exception as e:
            print(f"Get error: {e}")
            return None

    def delete(self, key: str) -> bool:
        """删除指定KV缓存"""
        try:
            with self._lock:
                if key in self.storage:
                    del self.storage[key]
                    return True
                return False
        except Exception as e:
            print(f"Delete error: {e}")
            return False

    def get_stats(self) -> Dict[str, Any]:
        """获取缓存统计信息"""
        try:
            with self._lock:
                total_objects = len(self.storage)
                total_accesses = len(self.access_log)
                # 估算内存使用
                memory_usage = sum(
                    len(str(data['value'])) + len(str(data['created_at'])) +
                    len(str(data['ttl'])) + len(str(data['access_count']))
                    for data in self.storage.values()
                )
                return {
                    'total_objects': total_objects,
                    'total_accesses': total_accesses,
                    'memory_usage': memory_usage
                }
        except Exception as e:
            print(f"Get stats error: {e}")
            return {'total_objects': 0, 'total_accesses': 0, 'memory_usage': 0}


# ====================== 性能监控实现 ======================
@dataclass
class PerformanceMetrics:
    """性能指标数据结构"""
    timestamp: float
    operation: str
    duration: float
    success: bool
    data_size: int = 0


class SimpleMonitor:
    """简化版性能监控"""

    def __init__(self):
        self.metrics: List[PerformanceMetrics] = []
        self.operation_stats: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
            'count': 0, 'total_time': 0.0, 'success_count': 0, 'total_size': 0
        })
        self.lock = threading.Lock()

    def record_operation(self, operation: str, duration: float,
                         success: bool, data_size: int = 0):
        """记录操作性能指标"""
        metric = PerformanceMetrics(
            timestamp=time.time(), operation=operation,
            duration=duration, success=success, data_size=data_size
        )
        with self.lock:
            self.metrics.append(metric)
            # 更新统计
            stats = self.operation_stats[operation]
            stats['count'] += 1
            stats['total_time'] += duration
            if success:
                stats['success_count'] += 1
            stats['total_size'] += data_size
            # 限制存储条数，避免内存溢出
            if len(self.metrics) > 10000:
                self.metrics = self.metrics[-10000:]

    def get_performance_summary(self) -> Dict[str, Any]:
        """获取性能摘要"""
        summary = {}
        with self.lock:
            for operation, stats in self.operation_stats.items():
                if stats['count'] > 0:
                    summary[operation] = {
                        'count': stats['count'],
                        'avg_duration': stats['total_time'] / stats['count'],
                        'success_rate': stats['success_count'] / stats['count'],
                        'avg_data_size': stats['total_size'] / stats['count'] if stats['count'] > 0 else 0
                    }
        return summary


# ====================== Prefill/Decode 核心演示 ======================
class LLMInferenceSimulator:
    """模拟LLM推理的Prefill/Decode过程"""

    def __init__(self, mooncake: SimpleMooncake, monitor: SimpleMonitor):
        self.mooncake = mooncake
        self.monitor = monitor
        self.session_id = f"session_{random.randint(1000, 9999)}"  # 模拟会话ID

    def _generate_kv_cache_key(self, step: int) -> str:
        """生成KV缓存的唯一键（会话ID + 步骤）"""
        return f"{self.session_id}_kv_step_{step}"

    def prefill_stage(self, prompt: str, max_context_len: int = 1024) -> List[str]:
        """
        Prefill阶段：处理Prompt，生成初始KV缓存
        - 模拟将Prompt分词并生成对应KV缓存
        - 存储每一步的KV缓存到Mooncake
        """
        print(f"\n=== 开始 Prefill 阶段 (会话: {self.session_id}) ===")
        print(f"Prompt: {prompt[:50]}... (长度: {len(prompt)})")

        # 模拟分词（简化版）
        tokens = prompt.split()[:max_context_len]  # 取前max_context_len个token
        kv_cache_list = []

        start_time = time.time()
        success = True

        for step, token in enumerate(tokens):
            # 模拟生成KV缓存数据（实际LLM中是Key/Value矩阵）
            kv_cache = {
                'key': f"key_{step}_{token}",
                'value': f"value_{step}_{token}_data_{random.randint(100, 1000)}",
                'token': token,
                'step': step
            }

            # 存储到Mooncake，TTL设为300秒（5分钟）
            cache_key = self._generate_kv_cache_key(step)
            put_success = self.mooncake.put(cache_key, kv_cache, ttl=300)

            if put_success:
                kv_cache_list.append(kv_cache)
            else:
                success = False
                print(f"⚠️ Prefill步骤 {step} 缓存存储失败")

        # 记录Prefill阶段性能
        duration = time.time() - start_time
        data_size = sum(len(str(kv)) for kv in kv_cache_list)
        self.monitor.record_operation('prefill', duration, success, data_size)

        print(f"✅ Prefill完成：生成 {len(kv_cache_list)} 步KV缓存，耗时 {duration:.4f}s")
        return tokens

    def decode_stage(self, num_generate_tokens: int, total_prefill_steps: int) -> List[str]:
        """
        Decode阶段：逐Token生成，复用Prefill阶段的KV缓存
        - 每生成一个Token，读取已有KV缓存，生成新Token并更新缓存
        """
        print(f"\n=== 开始 Decode 阶段 (会话: {self.session_id}) ===")
        print(f"计划生成 {num_generate_tokens} 个Token")

        generated_tokens = []
        current_step = total_prefill_steps  # 从Prefill结束的步骤开始

        for i in range(num_generate_tokens):
            decode_start = time.time()
            success = True

            # 1. 读取已有KV缓存（复用Prefill阶段的缓存）
            cached_kv = []
            for step in range(total_prefill_steps):
                cache_key = self._generate_kv_cache_key(step)
                kv_data = self.mooncake.get(cache_key)
                if kv_data:
                    cached_kv.append(kv_data)
                else:
                    success = False
                    print(f"⚠️ Decode步骤 {i} 读取缓存步骤 {step} 失败")

            if not cached_kv:
                print(f"❌ Decode步骤 {i} 无可用KV缓存，终止生成")
                break

            # 2. 模拟生成新Token（简化版）
            new_token = f"gen_token_{current_step}_{random.randint(1000, 9999)}"
            generated_tokens.append(new_token)

            # 3. 存储新Token对应的KV缓存
            new_kv_cache = {
                'key': f"key_{current_step}_{new_token}",
                'value': f"value_{current_step}_{new_token}_data_{random.randint(100, 1000)}",
                'token': new_token,
                'step': current_step
            }
            cache_key = self._generate_kv_cache_key(current_step)
            put_success = self.mooncake.put(cache_key, new_kv_cache, ttl=300)
            if not put_success:
                success = False
                print(f"⚠️ Decode步骤 {i} 新缓存存储失败")

            # 记录单步Decode性能
            duration = time.time() - decode_start
            data_size = len(str(new_kv_cache))
            self.monitor.record_operation('decode', duration, success, data_size)

            print(f"  Decode步骤 {i + 1}: 生成Token [{new_token[:15]}...]，耗时 {duration:.4f}s")
            current_step += 1

        print(f"✅ Decode完成：生成 {len(generated_tokens)} 个Token")
        return generated_tokens

    def cleanup_session_cache(self):
        """清理当前会话的所有KV缓存"""
        print(f"\n=== 清理会话 {self.session_id} 的KV缓存 ===")
        start_time = time.time()
        deleted_count = 0

        # 遍历并删除所有该会话的缓存
        with self.mooncake._lock:
            keys_to_delete = [k for k in self.mooncake.storage.keys() if k.startswith(self.session_id)]

        for key in keys_to_delete:
            if self.mooncake.delete(key):
                deleted_count += 1

        duration = time.time() - start_time
        self.monitor.record_operation('cleanup_session', duration, True, 0)
        print(f"✅ 清理完成：删除 {deleted_count} 个缓存项，耗时 {duration:.4f}s")


# ====================== 主演示函数 ======================
def main():
    """运行Prefill/Decode分离演示"""
    print("=" * 60)
    print("Mooncake KVCache - Prefill/Decode 分离演示")
    print("=" * 60)

    # 初始化Mooncake和监控器
    mooncake = SimpleMooncake()
    monitor = SimpleMonitor()

    # 测试用Prompt
    test_prompt = """
    大语言模型（LLM）的推理过程分为两个核心阶段：
    1. Prefill阶段：处理输入Prompt，生成初始KV缓存
    2. Decode阶段：逐Token生成输出，复用已有KV缓存
    Mooncake作为分布式KV缓存系统，专门用于管理这些缓存数据。
    """

    # 创建LLM推理模拟器
    llm_sim = LLMInferenceSimulator(mooncake, monitor)

    # 1. 执行Prefill阶段
    prefill_tokens = llm_sim.prefill_stage(test_prompt, max_context_len=50)

    # 2. 执行Decode阶段（生成10个Token）
    generated_tokens = llm_sim.decode_stage(num_generate_tokens=10, total_prefill_steps=len(prefill_tokens))

    # 3. 展示缓存统计和性能数据
    print("\n" + "=" * 60)
    print("📊 系统统计信息")
    print("=" * 60)
    cache_stats = mooncake.get_stats()
    print(f"缓存总数量: {cache_stats['total_objects']}")
    print(f"缓存总访问次数: {cache_stats['total_accesses']}")
    print(f"缓存内存使用: {cache_stats['memory_usage']} 字节")

    # 4. 展示性能摘要
    print("\n" + "=" * 60)
    print("📈 性能监控摘要")
    print("=" * 60)
    perf_summary = monitor.get_performance_summary()
    for op, stats in perf_summary.items():
        print(f"\n{op.upper()}:")
        print(f"  执行次数: {stats['count']}")
        print(f"  平均耗时: {stats['avg_duration']:.4f}s")
        print(f"  成功率: {stats['success_rate']:.2%}")
        if stats['avg_data_size'] > 0:
            print(f"  平均数据大小: {stats['avg_data_size']:.0f} 字节")

    # 5. 清理会话缓存
    llm_sim.cleanup_session_cache()

    # 6. 最终状态
    final_stats = mooncake.get_stats()
    print("\n" + "=" * 60)
    print("🔚 最终系统状态")
    print("=" * 60)
    print(f"剩余缓存数量: {final_stats['total_objects']}")
    print(f"总访问次数: {final_stats['total_accesses']}")

    print("\n" + "=" * 60)
    print("✅ 所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
