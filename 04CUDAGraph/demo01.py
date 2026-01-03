"""
CUDA Graphs 基础：捕获+重放
知识点：
1. graph = cuda.CUDAGraph()：创建空图
2. cuda.graph(graph, capture_func)：捕获函数内的CUDA操作
3. graph.replay()：重放捕获的操作
"""
import torch
import torch.cuda as cuda

device = torch.device("cuda:0")
output = torch.empty(1024, 1024, device=device)
a = torch.randn(1024, 1024, device=device)
b = torch.randn(1024, 1024, device=device)

# 1. 定义要捕获的CUDA操作函数
def capture_func():
    global output
    c = a @ b  # 矩阵乘法（CUDA内核操作）
    d = torch.relu(c)
    output = d  # 保存输出，用于验证

# 2. 预热（首次执行CUDA操作，初始化内核等）
capture_func()

# 3. 创建并捕获图
graph = cuda.CUDAGraph()
with cuda.graph(graph):  # 捕获capture_func内的所有CUDA操作
    capture_func()

# 4. 重放图（多次重放，验证结果一致性）
outputs = []
for _ in range(3):
    graph.replay()  # 重放捕获的操作
    outputs.append(output.clone())

# 验证：多次重放结果一致（捕获的是固定操作，输入随机数也会被固定）
assert torch.allclose(outputs[0], outputs[1]) and torch.allclose(outputs[1], outputs[2])
print("✅ 基础捕获+重放成功，多次重放结果一致")