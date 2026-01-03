"""
CUDA Graphs 动态输入：修改张量数据后重放
修复点：
1. 使用正确的CUDA Graph捕获方式（上下文管理器）
2. 确保捕获流程完整，避免"无成功捕获"错误
3. 优化张量赋值逻辑，避免全局变量潜在问题
"""
import torch
import torch.cuda as cuda

# 前置检查：确保CUDA可用
assert torch.cuda.is_available(), "需要CUDA环境才能运行CUDA Graphs"
device = torch.device("cuda:0")

# 1. 创建固定内存地址的占位符张量（关键：捕获前创建，固定内存地址）
# 注意：这里直接初始化数据不影响，后续会用copy_()覆盖
a = torch.empty(1024, 1024, device=device)
b = torch.empty(1024, 1024, device=device)
output = torch.empty(1024, 1024, device=device)

# 2. 定义捕获函数（仅使用外部占位符张量，不创建新张量）
def capture_func_dynamic():
    global output
    # 直接操作外部占位符，图会绑定内存地址而非具体数据
    output = a @ b  # 矩阵乘法
    output = torch.relu(output)  # ReLU激活

# 3. 预热（首次执行，初始化CUDA上下文和张量）
a.copy_(torch.randn_like(a))  # 给占位符赋值初始数据
b.copy_(torch.randn_like(b))
capture_func_dynamic()  # 预热执行函数

# 4. 正确捕获CUDA Graph（核心修复点）
graph = cuda.CUDAGraph()  # 创建空的CUDA Graph对象
with torch.cuda.graph(graph):  # 上下文管理器启动捕获
    capture_func_dynamic()  # 执行要捕获的函数，完成图捕获

# 5. 动态修改输入并重放Graph
# 第一次重放：新输入1（全2矩阵 × 全3矩阵）
a.copy_(torch.ones_like(a) * 2)
b.copy_(torch.ones_like(b) * 3)
graph.replay()  # 重放图，使用新数据计算
res1 = output.clone()  # 保存结果

# 第二次重放：新输入2（全4矩阵 × 全5矩阵）
a.copy_(torch.ones_like(a) * 4)
b.copy_(torch.ones_like(b) * 5)
graph.replay()  # 重放图，使用新数据计算
res2 = output.clone()  # 保存结果

# 验证：两次结果不同，说明动态输入生效
assert not torch.allclose(res1, res2), "动态输入未生效！"
print(f"✅ 动态输入生效：res1均值={res1.mean().item():.2f}, res2均值={res2.mean().item():.2f}")