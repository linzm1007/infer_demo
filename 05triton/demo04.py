"""
Triton 动态形状：适配任意尺寸的ReLU激活
知识点：
1. triton.cdiv：向上取整除法，计算所需块数
2. 动态掩码：处理任意长度的张量（无需固定输入尺寸）
3. 单Kernel适配不同形状的输入
"""
import torch
import triton
import triton.language as tl

device = torch.device("cuda:0")


# 1. 定义动态形状的ReLU Kernel
@triton.jit
def relu_dynamic_kernel(
        x_ptr, z_ptr, n_elements,
        BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    # 动态掩码：适配任意n_elements
    mask = offsets < n_elements
    # 加载数据
    x = tl.load(x_ptr + offsets, mask=mask)
    # ReLU计算：max(x, 0)
    z = tl.maximum(x, 0.0)
    # 存储结果
    tl.store(z_ptr + offsets, z, mask=mask)


# 2. 封装动态调用函数
def relu_triton(x):
    assert x.is_cuda, "输入必须是CUDA张量"
    n_elements = x.numel()
    z = torch.empty_like(x)
    # 固定块大小，动态计算网格
    BLOCK_SIZE = 1024
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    # 启动Kernel（适配任意形状）
    relu_dynamic_kernel[grid](x, z, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return z


# 3. 测试不同形状的输入
test_shapes = [(123,), (4567,), (891011,), (2, 3, 4, 5)]
for shape in test_shapes:
    x = torch.randn(shape, device=device)
    # Triton ReLU
    z_triton = relu_triton(x)
    # PyTorch ReLU
    z_torch = torch.relu(x)
    # 验证结果
    assert torch.allclose(z_triton, z_torch, rtol=1e-5)
    print(f"✅ 动态形状验证成功：输入形状{shape}，输出均值={z_triton.mean().item():.4f}")
