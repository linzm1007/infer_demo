"""
CUDA Graphs 多图切换：捕获多个图，按需重放
知识点：
1. 为不同操作序列创建不同的图
2. 根据条件切换重放的图，减少重复捕获开销
"""
import torch
import torch.cuda as cuda

device = torch.device("cuda:0")

# 1. 定义共享占位符
x = torch.empty(1024, 1024, device=device)
y = torch.empty(1024, 1024, device=device)
out = torch.empty(1024, 1024, device=device)

# 2. 定义两个不同的操作函数
def func_add():  # 图1：加法+relu
    global out
    out = torch.relu(x + y)

def func_mul():  # 图2：乘法+sigmoid
    global out
    out = torch.sigmoid(x * y)

# 3. 预热+捕获两个图
# 捕获图1（加法）
x.copy_(torch.randn_like(x))
y.copy_(torch.randn_like(y))
func_add()
graph_add = cuda.CUDAGraph()
with cuda.graph(graph_add):
    func_add()

# 捕获图2（乘法）
x.copy_(torch.randn_like(x))
y.copy_(torch.randn_like(y))
func_mul()
graph_mul = cuda.CUDAGraph()
with cuda.graph(graph_mul):
    func_mul()

# 4. 切换重放不同的图
# 重放加法图
x.copy_(torch.ones_like(x) * 10)
y.copy_(torch.ones_like(y) * 20)
graph_add.replay()
res_add = out.clone()

# 重放乘法图
x.copy_(torch.ones_like(x) * 10)
y.copy_(torch.ones_like(y) * 20)
graph_mul.replay()
res_mul = out.clone()

# 验证：两个图结果不同
assert not torch.allclose(res_add, res_mul)
print(f"✅ 多图切换成功：加法结果均值={res_add.mean().item():.2f}, 乘法结果均值={res_mul.mean().item():.2f}")