"""
CUDA Graphs 异步重放：结合CUDA流实现并发执行
知识点：
1. 创建非默认流，在指定流上捕获/重放图
2. 使用 cuda.Event 同步异步操作
3. 异步重放可提升批量推理性能
"""
"""
CUDA Graphs 异步重放：结合CUDA流实现并发执行
1. CUDA同步方法（cuda.device.synchronize → torch.cuda.synchronize/stream.synchronize）
2.Graph捕获逻辑，确保操作被正确捕获到指定流的Graph中
3. 移除捕获函数内冗余的流上下文，避免Graph为空
4. 优化异步重放的事件同步逻辑
"""
import torch
import torch.cuda as cuda

# 前置检查
assert torch.cuda.is_available(), "需要CUDA环境运行"
device = torch.device("cuda:0")

# 1. 创建自定义CUDA流（非默认流）
stream = cuda.Stream(device=device)

# 2. 初始化固定内存地址的占位符（捕获前创建，固定内存）
a = torch.empty(1024, 1024, device=device)
b = torch.empty(1024, 1024, device=device)
out = torch.empty(1024, 1024, device=device)


# 3. 定义捕获函数（移除冗余的流上下文，捕获时已指定流）
def async_func():
    global out
    # 直接执行CUDA操作，捕获时会自动绑定到当前流（自定义流）
    out = a @ b + torch.relu(a)


# 4. 预热（在自定义流上执行，初始化CUDA状态）
with cuda.stream(stream):
    a.copy_(torch.randn_like(a))  # 给占位符赋值初始数据
    b.copy_(torch.randn_like(b))
    async_func()  # 预热执行函数
stream.synchronize()  # 同步自定义流，确保预热完成

# 5. 捕获图（绑定到自定义流，核心修复点）
graph = cuda.CUDAGraph()
# 步骤：先将自定义流设为当前流 → 启动Graph捕获 → 执行函数 → 结束捕获
with cuda.stream(stream):  # 设置自定义流为当前流
    with cuda.graph(graph, stream=stream):  # 指定Graph绑定到该流
        async_func()  # 执行函数，操作被捕获到Graph中

# 6. 异步重放（非阻塞执行）
# 创建CUDA事件，用于同步异步操作
event = cuda.Event()

# 步骤：更新输入数据 → 在自定义流上异步重放Graph → 记录事件
a.copy_(torch.ones_like(a) * 2)  # 新输入1：a全为2
b.copy_(torch.ones_like(b) * 3)  # 新输入2：b全为3

with cuda.stream(stream):
    graph.replay()  # 异步重放Graph（非阻塞）
    event.record(stream)  # 在自定义流上记录事件，标记重放完成

# 主线程可执行其他CPU任务（示例：打印提示）
print("📌 异步重放中，主线程可执行其他任务...")

# 等待异步重放完成（两种方式选其一）
# 方式1：等待事件完成（更精准，只等当前流的操作）
event.wait()
# 方式2：全局CUDA同步（等待所有CUDA操作完成）
# torch.cuda.synchronize()

# 复制结果（需在同步后执行，否则结果未就绪）
res = out.clone()

# 验证异步重放结果
print(f"✅ 异步重放成功：输出均值={res.mean().item():.2f}")
