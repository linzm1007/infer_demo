"""
Triton 自动向量化：动态块大小 + 向量化运算
知识点：
1. triton.next_power_of_two：自动选择最优块大小
2. tl.arange：生成向量化索引，自动适配SIMD
3. 多块大小对比：找到最优配置
"""
import torch
import triton
import triton.language as tl
import time

device = torch.device("cuda:0")
torch.manual_seed(42)


# 1. 定义向量化乘法Kernel
@triton.jit
def mul_vectorized_kernel(
        x_ptr, y_ptr, z_ptr, n_elements,
        BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    # 向量化索引：tl.arange生成的是向量（SIMD）
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    # 向量化加载（一次加载多个元素）
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    # 向量化乘法
    z = x * y
    tl.store(z_ptr + offsets, z, mask=mask)


# 2. 测试不同块大小的性能
def test_block_sizes(x, y, block_sizes=[256, 512, 1024, 2048]):
    results = {}
    for bs in block_sizes:
        # 封装调用
        def mul_triton_bs():
            z = torch.empty_like(x)
            grid = lambda meta: (triton.cdiv(x.numel(), meta['BLOCK_SIZE']),)
            mul_vectorized_kernel[grid](x, y, z, x.numel(), BLOCK_SIZE=bs)
            return z

        # 预热
        z = mul_triton_bs()
        # 计时（100次运行）
        start = time.time()
        for _ in range(100):
            z = mul_triton_bs()
        torch.cuda.synchronize()
        elapsed = time.time() - start
        results[bs] = elapsed
        # 验证结果
        assert torch.allclose(z, x * y, rtol=1e-5)
    return results


# 3. 运行测试
x = torch.randn(10_000_000, device=device)
y = torch.randn(10_000_000, device=device)
# 测试不同块大小
bs_results = test_block_sizes(x, y)
# 输出结果
print("✅ 不同块大小性能对比：")
for bs, t in bs_results.items():
    print(f"  BLOCK_SIZE={bs}: {t:.4f}s (100次)，速度={x.numel() * 100 / (t * 1e6):.2f} Melem/s")
# 最优块大小
best_bs = min(bs_results, key=bs_results.get)
print(f"✅ 最优块大小：{best_bs}")
