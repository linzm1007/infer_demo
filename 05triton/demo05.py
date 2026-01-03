"""
Triton 矩阵乘法：优化版MatMul
知识点：
1. 二维网格配置（按行/列分块）
2. 共享内存缓存K/V矩阵，减少全局内存访问
3. 向量化矩阵乘法，适配CUDA核心
"""
import torch
import triton
import triton.language as tl
import time

device = torch.device("cuda:0")


# 1. 定义Triton矩阵乘法Kernel
@triton.jit
def matmul_kernel(
        a_ptr, b_ptr, c_ptr,
        M, N, K,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_cm, stride_cn,
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
):
    # 程序块索引（二维：M/N维度）
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    # 共享内存缓存A和B的块
    shared_a = tl.shared([BLOCK_SIZE_M, BLOCK_SIZE_K], dtype=tl.float32)
    shared_b = tl.shared([BLOCK_SIZE_K, BLOCK_SIZE_N], dtype=tl.float32)

    # 计算当前块的偏移
    offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    # 初始化输出累加器
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    # 遍历K维度（分块）
    for k in range(0, K, BLOCK_SIZE_K):
        # 加载A块到共享内存
        a_mask = (offs_am < M) & (k + offs_k < K)
        shared_a[tl.arange(0, BLOCK_SIZE_M)[:, None], offs_k[None, :]] = tl.load(
            a_ptr + offs_am[:, None] * stride_am + (k + offs_k)[None, :] * stride_ak,
            mask=a_mask
        )
        # 加载B块到共享内存
        b_mask = (k + offs_k < K) & (offs_bn < N)
        shared_b[offs_k[:, None], tl.arange(0, BLOCK_SIZE_N)[None, :]] = tl.load(
            b_ptr + (k + offs_k)[:, None] * stride_bk + offs_bn[None, :] * stride_bn,
            mask=b_mask
        )
        # 同步共享内存
        tl.sync()

        # 矩阵乘法累加
        acc += tl.dot(shared_a, shared_b)
        # 同步共享内存
        tl.sync()

    # 存储结果
    c_mask = (offs_am < M) & (offs_bn < N)
    tl.store(
        c_ptr + offs_am[:, None] * stride_cm + offs_bn[None, :] * stride_cn,
        acc, mask=c_mask
    )


# 2. 封装调用函数
def matmul_triton(a, b):
    assert a.dim() == 2 and b.dim() == 2, "输入必须是2D矩阵"
    assert a.shape[1] == b.shape[0], "矩阵维度不匹配"
    assert a.is_cuda and b.is_cuda, "输入必须是CUDA张量"
    M, K = a.shape
    K, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)

    # 配置块大小
    BLOCK_SIZE_M = 64
    BLOCK_SIZE_N = 64
    BLOCK_SIZE_K = 32

    # 二维网格配置
    grid = (
        triton.cdiv(M, BLOCK_SIZE_M),
        triton.cdiv(N, BLOCK_SIZE_N)
    )

    # 启动Kernel
    matmul_kernel[grid](
        a, b, c,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        BLOCK_SIZE_K=BLOCK_SIZE_K
    )
    return c


# 3. 验证结果 & 性能对比
a = torch.randn(1024, 1024, device=device, dtype=torch.float32)
b = torch.randn(1024, 1024, device=device, dtype=torch.float32)

# 验证结果
c_triton = matmul_triton(a, b)
c_torch = torch.matmul(a, b)
assert torch.allclose(c_triton, c_torch, rtol=1e-3)

# 性能对比
# Triton
start = time.time()
for _ in range(10):
    c_triton = matmul_triton(a, b)
torch.cuda.synchronize()
t_triton = time.time() - start

# PyTorch原生
start = time.time()
for _ in range(10):
    c_torch = torch.matmul(a, b)
torch.cuda.synchronize()
t_torch = time.time() - start

print(f"✅ 矩阵乘法验证成功：")
print(f"  Triton版本耗时：{t_triton:.4f}s (10次)")
print(f"  PyTorch版本耗时：{t_torch:.4f}s (10次)")
print(f"  性能对比：Triton / PyTorch = {t_torch / t_triton:.2f}x")
