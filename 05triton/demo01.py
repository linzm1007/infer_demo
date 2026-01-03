"""
Triton 基础：编写简单加法Kernel
知识点：
1. @triton.jit：装饰器标记Triton Kernel
2. tl.program_id(axis)：获取当前程序块的索引
3. tl.load/tl.store：加载/存储张量（全局内存）
4. 块大小（block_size）配置：适配CUDA线程块
"""
import torch
import triton
import triton.language as tl

device = torch.device("cuda:0")
torch.manual_seed(42)


# 1. 定义Triton加法Kernel
@triton.jit
def add_kernel(
        x_ptr,  # 输入张量x的指针
        y_ptr,  # 输入张量y的指针
        z_ptr,  # 输出张量z的指针
        n_elements,  # 张量总元素数
        BLOCK_SIZE: tl.constexpr,  # 块大小（编译期常量）
):
    # 获取当前块的索引
    pid = tl.program_id(axis=0)
    # 计算当前块处理的元素范围
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    # 掩码：避免处理超出张量长度的元素
    mask = offsets < n_elements
    # 加载x和y的元素（全局内存→寄存器）
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    # 计算加法
    z = x + y
    # 存储结果（寄存器→全局内存）
    tl.store(z_ptr + offsets, z, mask=mask)


# 2. 封装调用函数
def add_triton(x, y):
    # 检查输入形状一致
    assert x.shape == y.shape, "输入张量形状必须一致"
    assert x.is_cuda and y.is_cuda, "输入必须是CUDA张量"
    n_elements = x.numel()
    # 输出张量初始化
    z = torch.empty_like(x)
    # 配置块大小（自动适配，或手动指定）
    BLOCK_SIZE = triton.next_power_of_2(1024)
    # 计算需要的块数
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    # 启动Kernel
    add_kernel[grid](x, y, z, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return z


# 3. 验证结果
# 生成测试数据
x = torch.randn(1000000, device=device)
y = torch.randn(1000000, device=device)
# Triton加法
z_triton = add_triton(x, y)
# PyTorch原生加法（对比验证）
z_torch = x + y
# 验证结果一致
assert torch.allclose(z_triton, z_torch, rtol=1e-5)
print(f"✅ 基础加法Kernel验证成功：z_triton均值={z_triton.mean().item():.4f}, z_torch均值={z_torch.mean().item():.4f}")
