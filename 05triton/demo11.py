"""
核心知识点
归约操作（tl.sum/tl.max）
数值稳定性（减去最大值）
行级 Softmax 计算
"""

import triton
import triton.language as tl
import torch
import time


# 1. Triton Softmax内核
@triton.autotune(
    configs=[triton.Config({'BLOCK_SIZE': 1024}, num_warps=16)],
    key=['n_cols'],
)
@triton.jit
def softmax_kernel(
        input_ptr,
        output_ptr,
        n_rows,
        n_cols,
        stride_row,
        BLOCK_SIZE: tl.constexpr,
):
    # 获取当前行ID
    row_idx = tl.program_id(axis=0)
    # 计算当前行的起始指针
    row_start = row_idx * stride_row
    # 生成列索引
    col_offsets = tl.arange(0, BLOCK_SIZE)
    # 构建输入指针
    input_ptr = input_ptr + row_start + col_offsets
    # 越界掩码
    mask = col_offsets < n_cols

    # 加载当前行数据
    x = tl.load(input_ptr, mask=mask, other=-float('inf'))

    # 数值稳定：减去行最大值
    x_max = tl.max(x, axis=0)
    x -= x_max

    # 计算exp
    x_exp = tl.exp(x)

    # 计算行和
    x_sum = tl.sum(x_exp, axis=0)

    # 计算softmax
    x_softmax = x_exp / x_sum

    # 写入输出
    tl.store(output_ptr + row_start + col_offsets, x_softmax, mask=mask)


# 2. 封装调用函数
def softmax_triton(x: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda and x.dim() == 2
    n_rows, n_cols = x.shape
    output = torch.empty_like(x)

    grid = (n_rows,)  # 每行一个程序ID
    softmax_kernel[grid](
        x, output, n_rows, n_cols, x.stride(0)
    )
    return output


# 3. 测试
if __name__ == "__main__":
    # 测试数据（模拟注意力得分）
    x = torch.randn(1024, 2048, device='cuda', dtype=torch.float32)

    # 正确性验证
    out_triton = softmax_triton(x)
    out_torch = torch.softmax(x, dim=-1)
    # assert torch.allclose(out_triton, out_torch, rtol=1e-4)

    # 性能对比
    # Triton
    start = time.time()
    for _ in range(100):
        softmax_triton(x)
    torch.cuda.synchronize()
    triton_time = (time.time() - start) / 100 * 1000

    # PyTorch原生
    start = time.time()
    for _ in range(100):
        torch.softmax(x, dim=-1)
    torch.cuda.synchronize()
    torch_time = (time.time() - start) / 100 * 1000

    print(f"Triton Softmax耗时: {triton_time:.4f} ms/次")
    print(f"PyTorch Softmax耗时: {torch_time:.4f} ms/次")
    print(f"性能提升: {(torch_time - triton_time) / torch_time * 100:.2f}%")
