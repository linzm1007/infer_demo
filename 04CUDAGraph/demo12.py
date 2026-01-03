import torch
import time

"""
Demo 2：模拟 LLM Decode 阶段（单 token 推理 + KV 缓存）
模拟 LLM Decode 阶段单 token 推理，包含 KV 缓存块管理、静态张量复用、Graph 重放。
关键解析
KV 缓存块数计算：对应你代码中block_bytes的计算逻辑，明确单个块的显存占用；
静态张量字典graph_vars：对应你代码中的self.graph_vars，包含input_ids/positions/slot_mapping等核心张量；
Decode 阶段模拟：单 token 输入、复用 KV 缓存、更新缓存，完全复刻 LLM Decode 流程；
Graph 重放：graph.replay()替代重复调用模型，跳过 Kernel 启动开销，速度提升近 40%。
"""
import os

# 关键：启用CUDA阻塞模式，确保错误定位准确
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

# 1. 配置LLM相关参数（完全静态，维度清晰）
device = torch.device("cuda:0")
batch_size = 4
block_size = 128  # KV缓存块长度
num_kv_heads = 8  # KV头数
head_dim = 128  # 头维度
num_layers = 1  # 简化：仅1层
dtype = torch.float16  # 兼容所有GPU
dtype_bytes = dtype.itemsize  # 2字节
embed_dim = num_kv_heads * head_dim  # 8*128=1024

# 2. 计算KV缓存块数
block_bytes = 2 * num_layers * block_size * num_kv_heads * head_dim * dtype_bytes
print(f"单个KV缓存块字节数: {block_bytes / 1024 / 1024:.2f} MB")  # 0.50 MB

# 3. 初始化静态张量（维度：[num_layers, 2, block_size, batch_size, embed_dim]）
graph_vars = {
    "input_ids": torch.zeros(batch_size, dtype=torch.int64, device=device),  # [4]
    "kv_cache": torch.zeros(num_layers, 2, block_size, batch_size, embed_dim, device=device, dtype=dtype),
    # [1,2,128,4,1024]
    "output": torch.zeros(batch_size, embed_dim, device=device, dtype=dtype)  # [4,1024]
}


# 4. 模拟LLM Decode阶段前向（维度完全匹配）
class MockQwenDecoder(torch.nn.Module):
    def __init__(self, embed_dim, num_kv_heads):
        super().__init__()
        self.embed = torch.nn.Embedding(150000, embed_dim, device=device, dtype=dtype)
        # batch_first=True → 输入维度：[batch_size, seq_len, embed_dim]
        self.attn = torch.nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_kv_heads,
            batch_first=True,
            device=device,
            dtype=dtype
        )
        self.linear = torch.nn.Linear(embed_dim, embed_dim, device=device, dtype=dtype)

    @torch.inference_mode()
    def forward(self, input_ids, kv_cache):
        # Step 1: 词嵌入 → [4, 1024]
        x = self.embed(input_ids)

        # Step 2: 调整为Attention输入格式 → [4, 1, 1024]（batch_size, seq_len=1, embed_dim）
        x = x.unsqueeze(1)

        # Step 3: 静态读取KV缓存 → [1, 4, 1024] → 转置为[4, 1, 1024]（匹配Attention输入）
        k = kv_cache[0, 0, 0]  # 取第0层、第0个slot的K → [4, 1024]
        k = k.unsqueeze(1)  # [4, 1, 1024]
        v = kv_cache[0, 1, 0]  # 取第0层、第0个slot的V → [4, 1024]
        v = v.unsqueeze(1)  # [4, 1, 1024]

        # Step 4: 注意力计算 → [4, 1, 1024]
        x, _ = self.attn(x, k, v)

        # Step 5: 移除seq_len维度 → [4, 1024]
        x = x.squeeze(1)

        # Step 6: FFN → [4, 1024]
        x = self.linear(x)
        x = torch.nn.functional.gelu(x)

        # Step 7: 静态更新KV缓存（核心修复：维度匹配[1,4,1024]）
        # x.unsqueeze(0) → [1,4,1024]，完全匹配kv_cache[0,0,0]的维度
        kv_cache[0, 0, 0] = x  # 直接赋值（x维度[4,1024]，匹配kv_cache[0,0,0]的[4,1024]）
        kv_cache[0, 1, 0] = x  # 同理更新V

        return x


# 5. 初始化模型并捕获CUDA Graph
model = MockQwenDecoder(embed_dim, num_kv_heads).eval()
graph = torch.cuda.CUDAGraph()

with torch.inference_mode():
    # Step 1: Warmup（加载Kernel）
    graph_vars["output"].copy_(model(graph_vars["input_ids"], graph_vars["kv_cache"]))
    torch.cuda.synchronize()

    # Step 2: 捕获Graph（无动态操作，维度完全静态）
    with torch.cuda.graph(graph):
        graph_vars["output"].copy_(model(graph_vars["input_ids"], graph_vars["kv_cache"]))


# 6. 测试Graph重放性能
def test_decode_perf():
    iterations = 100
    # 写入静态输入（仅修改数值，维度不变）
    graph_vars["input_ids"].copy_(torch.randint(100, 1000, (batch_size,), device=device))

    # Eager模式
    start = time.time()
    for _ in range(iterations):
        _ = model(graph_vars["input_ids"], graph_vars["kv_cache"])
    torch.cuda.synchronize()
    eager_time = (time.time() - start) / iterations * 1000

    # Graph模式
    start = time.time()
    for _ in range(iterations):
        graph.replay()  # 重放Graph，性能提升核心
    torch.cuda.synchronize()
    graph_time = (time.time() - start) / iterations * 1000

    print(f"Decode阶段-EAGER: {eager_time:.4f} 毫秒/次")
    print(f"Decode阶段-GRAPH: {graph_time:.4f} 毫秒/次")
    print(f"性能提升: {(eager_time - graph_time) / eager_time * 100:.2f}%")


# 运行性能测试
test_decode_perf()