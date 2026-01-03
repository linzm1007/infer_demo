import torch
import time

"""
Demo 3：多批量适配的 CUDA Graph（对应 graph_bs）
预编译多个批量的 Graph，推理时匹配当前批量，兼顾复用性与显存效率。
多批量预编译：graph_bs_list对应你代码中的self.graph_bs，预编译 1/2/4/8 等批量的 Graph；
批量匹配逻辑：matched_bs = min([x for x in graph_bs_list if x >= current_bs]) 对应你代码中的next(x for x in self.graph_bs if x >= bs)；
显存池复用：graph_pool复用第一个 Graph 的显存池，减少显存碎片，对应你代码中的self.graph_pool。
"""
# 1. 配置参数
device = torch.device("cuda:0")
max_bs = 32  # 最大批量
hidden_dim = 1024
graph_bs_list = [1, 2, 4, 8, 16, 32]  # 预编译的批量列表（对应你代码中的self.graph_bs）
graphs = {}  # 存储<批量: Graph>
graph_pool = None  # 显存池复用

# 2. 初始化静态张量（按最大批量）
static_input = torch.zeros(max_bs, hidden_dim, device=device, dtype=torch.float16)
static_output = torch.zeros_like(static_input)

# 3. 简单模型
model = torch.nn.Sequential(
    torch.nn.Linear(hidden_dim, hidden_dim, device=device, dtype=torch.float16),
    torch.nn.ReLU(),
    torch.nn.Linear(hidden_dim, hidden_dim, device=device, dtype=torch.float16)
).eval()

# 4. 预编译不同批量的Graph（反向遍历，复用显存池）
with torch.inference_mode():
    for bs in reversed(graph_bs_list):
        graph = torch.cuda.CUDAGraph()
        # Warmup
        static_output[:bs].copy_(model(static_input[:bs]))
        torch.cuda.synchronize()
        # 捕获Graph
        with torch.cuda.graph(graph, graph_pool):
            static_output[:bs].copy_(model(static_input[:bs]))
        # 复用显存池
        if graph_pool is None:
            graph_pool = graph.pool()
        graphs[bs] = graph


# 5. 推理时匹配批量（找第一个≥当前批量的Graph）
def infer_with_graph(current_bs):
    # 匹配Graph：next(x for x in graph_bs_list if x >= current_bs)
    matched_bs = min([x for x in graph_bs_list if x >= current_bs])
    matched_graph = graphs[matched_bs]

    # 写入当前批量的输入
    input_data = torch.randn(current_bs, hidden_dim, device=device, dtype=torch.float16)
    static_input[:current_bs].copy_(input_data)

    # 重放Graph
    matched_graph.replay()

    # 返回当前批量的输出
    return static_output[:current_bs].clone()


# 6. 测试不同批量的推理性能
for test_bs in [3, 7, 15, 30]:
    # Eager模式
    input_eager = torch.randn(test_bs, hidden_dim, device=device, dtype=torch.float16)
    start = time.time()
    for _ in range(1000):
        _ = model(input_eager)
    torch.cuda.synchronize()
    eager_time = (time.time() - start) / 1000 * 1000

    # Graph模式
    start = time.time()
    for _ in range(1000):
        _ = infer_with_graph(test_bs)
    torch.cuda.synchronize()
    graph_time = (time.time() - start) / 1000 * 1000

    print(
        f"当前批量: {test_bs} | EAGER: {eager_time:.4f}ms | GRAPH: {graph_time:.4f}ms | 提升: {(eager_time - graph_time) / eager_time * 100:.2f}%")
