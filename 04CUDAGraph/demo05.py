"""
CUDA Graphs 与 nn.Module 结合：捕获模型前向传播
知识点：
1. 模型前向需使用固定内存的输入张量（避免动态创建）
2. 捕获时需预热模型（首次前向）
3. 适合推理阶段（训练阶段不建议用，因为反向传播动态性强）
"""
import torch
import torch.nn as nn
import torch.cuda as cuda

device = torch.device("cuda:0")


# 1. 定义简单CNN模型
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1).to(device)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(16 * 32 * 32, 10).to(device)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = x.flatten(1)
        x = self.fc1(x)
        return x


# 2. 初始化模型和占位符
model = SimpleCNN().eval()  # 推理模式（关闭dropout/bn随机）
input_placeholder = torch.empty(1, 3, 32, 32, device=device)
output_placeholder = torch.empty(1, 10, device=device)


# 3. 定义捕获函数（模型前向）
def model_forward_func():
    global output_placeholder
    with torch.no_grad():  # 推理阶段禁用梯度
        output_placeholder = model(input_placeholder)


# 4. 预热（首次前向，初始化CUDA内核）
input_placeholder.copy_(torch.randn_like(input_placeholder))
model_forward_func()

# 5. 捕获模型前向图
graph = cuda.CUDAGraph()
with cuda.graph(graph):
    model_forward_func()

# 6. 重放图（推理）
# 输入1
input_placeholder.copy_(torch.ones_like(input_placeholder) * 0.5)
graph.replay()
res1 = output_placeholder.clone()

# 输入2
input_placeholder.copy_(torch.ones_like(input_placeholder) * 1.0)
graph.replay()
res2 = output_placeholder.clone()

# 验证：不同输入结果不同
assert not torch.allclose(res1, res2)
print(f"✅ 模型前向图捕获成功：res1.shape={res1.shape}, res2均值={res2.mean().item():.2f}")
