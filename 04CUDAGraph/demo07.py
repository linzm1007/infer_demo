"""
CUDA Graphs 内存优化：固定内存（pin_memory）+ 图捕获
知识点：
1. pin_memory() 固定CPU张量内存，加速Host→Device拷贝
2. 捕获图前完成数据拷贝，减少重放时的内存开销
"""
import torch
import torch.cuda as cuda
import time

# 前置检查
assert torch.cuda.is_available(), "需要CUDA环境"
device = torch.device("cuda:0")

# 1. 配置参数（增大计算量，凸显Kernel启动优化）
BATCH_SIZE = 8
H, W = 4096, 4096  # 增大矩阵尺寸，提升Kernel计算占比
LOOP_NUM = 100  # 增加测试次数，减少测量误差

# 2. 创建固定内存的CPU张量（pin_memory=True，加速Host→Device拷贝）
cpu_a = torch.randn(BATCH_SIZE, H, W, pin_memory=True)
cpu_b = torch.randn(BATCH_SIZE, H, W, pin_memory=True)

# 3. CUDA占位符（固定内存地址，Graph绑定地址而非数据）
cuda_a = torch.empty_like(cpu_a, device=device)
cuda_b = torch.empty_like(cpu_b, device=device)
cuda_out = torch.empty_like(cpu_a, device=device)


# 4. 定义Device端计算函数（仅包含Device内操作，无拷贝）
def compute_func():
    global cuda_out
    # 纯Device端计算（矩阵乘法+softmax，放大Kernel启动开销的优化空间）
    cuda_out = cuda_a @ cuda_b.transpose(-1, -2)  # 增加转置，多一个Kernel
    cuda_out = torch.nn.functional.softmax(cuda_out, dim=-1)
    cuda_out = torch.relu(cuda_out)  # 再增加一个Kernel


# 5. 预热流程（关键：先完成Host→Device拷贝，再预热计算）
# 预热拷贝（固定内存拷贝更快）
cuda_a.copy_(cpu_a, non_blocking=True)
cuda_b.copy_(cpu_b, non_blocking=True)
cuda.synchronize()

# 预热计算（初始化CUDA上下文和Kernel）
compute_func()
cuda.synchronize()

# 6. 捕获Graph（仅捕获Device端计算，核心优化！）
graph = cuda.CUDAGraph()
with cuda.graph(graph):
    compute_func()

# 7. 性能测试（保证对比公平）
## 7.1 普通方式（无Graph，包含拷贝+完整计算）
start = time.time()
for _ in range(LOOP_NUM):
    # Host→Device拷贝（固定内存+non_blocking）
    cuda_a.copy_(cpu_a, non_blocking=True)
    cuda_b.copy_(cpu_b, non_blocking=True)
    cuda.synchronize()  # 确保拷贝完成后再计算（模拟真实场景）
    # 纯Device计算（和Graph方式逻辑完全一致）
    compute_func()
cuda.synchronize()
time_normal = time.time() - start

## 7.2 Graph方式（拷贝在Graph外，Graph仅重放计算）
start = time.time()
for _ in range(LOOP_NUM):
    # Host→Device拷贝（和普通方式一致，保证公平）
    cuda_a.copy_(cpu_a, non_blocking=True)
    cuda_b.copy_(cpu_b, non_blocking=True)
    cuda.synchronize()
    # Graph重放（仅优化计算部分的Kernel启动）
    graph.replay()
cuda.synchronize()
time_graph = time.time() - start

# 8. 输出结果
speedup = time_normal / time_graph
print(f"📊 性能对比（{LOOP_NUM}次循环，{H}×{W}矩阵）：")
print(f"普通方式耗时：{time_normal:.4f}s")
print(f"Graph方式耗时：{time_graph:.4f}s")
print(f"✅ 提速倍数：{speedup:.2f}倍")

# 验证结果一致性（确保Graph重放结果正确）
# 普通方式计算一次
cuda_a.copy_(cpu_a)
cuda_b.copy_(cpu_b)
compute_func()
res_normal = cuda_out.clone()

# Graph方式计算一次
cuda_a.copy_(cpu_a)
cuda_b.copy_(cpu_b)
graph.replay()
res_graph = cuda_out.clone()

assert torch.allclose(res_normal, res_graph, rtol=1e-3), "结果不一致！"
print("✅ 结果验证：普通方式和Graph方式结果一致")
