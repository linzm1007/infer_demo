"""
Triton 算子融合：ReLU + 加法 + 缩放
知识点：
1. 算子融合：多个操作合并到一个Kernel，减少内核启动次数
2. 减少中间张量的内存分配/访问，提升性能
3. 融合是LLM推理优化的核心技巧
"""
import torch
import triton
import triton.language as tl
import time

device = torch.device("cuda:0")


# 1. 定义融合算子Kernel（x + y → ReLU → * scale）
@triton.jit
def fused_relu_add_scale_kernel(
        x_ptr, y_ptr, z_ptr, n_elements, scale,
        BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # 加载数据
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)

    # 融合操作：加法 → ReLU → 缩放
    z = tl.maximum(x + y, 0.0) * scale

    # 存储结果（仅一次内存写入）
    tl.store(z_ptr + offsets, z, mask=mask)


# 2. 封装融合函数
def fused_relu_add_scale_triton(x, y, scale=0.5):
    assert x.shape == y.shape and x.is_cuda, "输入必须是同形状CUDA张量"
    n_elements = x.numel()
    z = torch.empty_like(x)
    BLOCK_SIZE = 1024
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    fused_relu_add_scale_kernel[grid](x, y, z, n_elements, scale, BLOCK_SIZE=BLOCK_SIZE)
    return z


# 3. 对比融合 vs 非融合性能
x = torch.randn(10_000_000, device=device)
y = torch.randn(10_000_000, device=device)
scale = 0.5

# 融合版本（Triton）
start = time.time()
for _ in range(100):
    z_fused = fused_relu_add_scale_triton(x, y, scale)
torch.cuda.synchronize()
t_fused = time.time() - start

# 非融合版本（PyTorch分步）
start = time.time()
for _ in range(100):
    z_step1 = x + y
    z_step2 = torch.relu(z_step1)
    z_step3 = z_step2 * scale
torch.cuda.synchronize()
t_step = time.time() - start

# 验证结果
assert torch.allclose(z_fused, z_step3, rtol=1e-5)
print(f"✅ 算子融合验证成功：")
print(f"  融合版本耗时：{t_fused:.4f}s (100次)")
print(f"  非融合版本耗时：{t_step:.4f}s (100次)")
print(f"  提速倍数：{t_step / t_fused:.2f}x")
