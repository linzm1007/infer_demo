import torch
import time

"""
Demo 1：基础 CUDA Graph（简单张量运算）
核心目标
展示 CUDA Graph 的核心流程：初始化静态张量 → Warmup 加载 Kernel → 捕获 Graph → 重放 Graph → 性能对比（Graph vs Eager）。
关键解析
静态张量：input_tensor/output_tensor 地址固定，捕获 Graph 后仅修改数值，避免显存重新分配；
Warmup：先执行一次前向，加载linear/gelu的 CUDA Kernel，确保 Graph 捕获的是 “计算操作” 而非 “编译操作”；
性能提升：Graph 跳过了 Kernel 启动、显存分配等开销，简单运算也能提升 30%+ 速度（LLM Decode 阶段提升更明显）。
"""

# 1. 配置基础参数（CUDA设备、静态张量）
device = torch.device("cuda:0")
batch_size = 8
hidden_dim = 4096  # 模拟LLM隐藏层维度

# 静态张量（地址固定，仅修改数值）
input_tensor = torch.zeros(batch_size, hidden_dim, device=device, dtype=torch.float16)
output_tensor = torch.zeros_like(input_tensor)

# 模拟LLM的一层线性变换（简化版）
linear_layer = torch.nn.Linear(hidden_dim, hidden_dim, device=device, dtype=torch.float16)
linear_layer.eval()  # 推理模式


# 2. 定义待捕获的函数（模拟模型前向）
def model_forward(inputs):
    x = linear_layer(inputs)
    x = torch.nn.functional.gelu(x)
    return x


# 3. 捕获CUDA Graph
graph = torch.cuda.CUDAGraph()
with torch.inference_mode():
    # Step 1: Warmup（加载CUDA Kernel，避免捕获空操作）
    output_tensor.copy_(model_forward(input_tensor))
    torch.cuda.synchronize()  # 同步GPU

    # Step 2: 捕获Graph（记录GPU操作序列）
    with torch.cuda.graph(graph):
        output_tensor.copy_(model_forward(input_tensor))


# 4. 性能对比：Eager模式 vs Graph模式
def benchmark(mode="eager", iterations=1000):
    # 生成随机输入（写入静态张量）
    input_data = torch.randn(batch_size, hidden_dim, device=device, dtype=torch.float16)
    input_tensor.copy_(input_data)

    # 预热
    for _ in range(100):
        if mode == "eager":
            _ = model_forward(input_tensor)
        else:
            graph.replay()
    torch.cuda.synchronize()

    # 计时
    start = time.time()
    for _ in range(iterations):
        if mode == "eager":
            _ = model_forward(input_tensor)
        else:
            graph.replay()
    torch.cuda.synchronize()
    avg_time = (time.time() - start) / iterations * 1000  # 毫秒/次
    print(f"{mode.upper()}模式：平均耗时 {avg_time:.4f} 毫秒")


# 运行基准测试
benchmark("eager")
benchmark("graph")
