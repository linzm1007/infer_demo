"""
CUDA Graphs 复用实例更新：不创建新实例，重置后重新捕获
核心知识点：
1. 使用 graph.reset() 清空旧图，使实例回到未捕获状态
2. 同一实例可重复捕获不同逻辑（重置→预热→重新捕获）
3. 占位符张量全程复用，无需重建
"""
import torch
import torch.cuda as cuda

# 前置检查
assert torch.cuda.is_available(), "需要CUDA环境"
device = torch.device("cuda:0")

# 1. 初始化固定内存地址的占位符（全程复用）
a = torch.empty(512, 512, device=device)
b = torch.empty(512, 512, device=device)
out = torch.empty(512, 512, device=device)


# 2. 初始逻辑：加法
def func_v1():
    global out
    out = a + b


# 3. 第一次捕获：加法逻辑（创建并捕获第一个图）
# 预热
a.copy_(torch.ones_like(a))
b.copy_(torch.ones_like(b))
func_v1()

# 创建唯一的Graph实例
graph = cuda.CUDAGraph()
with cuda.graph(graph):
    func_v1()

# 重放验证初始逻辑
graph.replay()
res_v1 = out.clone()
print(f"初始逻辑（加法）结果均值：{res_v1.mean().item()}")


# 4. 逻辑更新：乘法+平方
def func_v2():
    global out
    out = (a * b) ** 2


# 5. 复用同一个Graph实例更新逻辑（核心步骤）
# 步骤1：重置Graph实例，清空旧图
graph.reset()  # 关键：释放原有捕获的图，使实例回到未捕获状态

# 步骤2：预热新逻辑（必须重新预热，否则捕获会失败）
a.copy_(torch.ones_like(a))
b.copy_(torch.ones_like(b))
func_v2()  # 执行一次新函数，初始化CUDA状态

# 步骤3：重新捕获新逻辑到同一个实例中
with cuda.graph(graph):
    func_v2()

# 6. 重放验证更新后的逻辑
graph.replay()
res_v2 = out.clone()
print(f"更新后逻辑（乘法+平方）结果均值：{res_v2.mean().item()}")

# 验证更新生效
assert not torch.allclose(res_v1, res_v2)
print(f"✅ 复用实例更新Graph成功！")
