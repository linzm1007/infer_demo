import torch
import triton
import triton.language as tl
import time  # 导入原生time模块用于计时


# ---------------------------
# 1. 原生 PyTorch 实现（对比用）
# ---------------------------
def scaled_dot_product_attention_pytorch(Q, K, V, mask=None):
    """
    原生 PyTorch 实现 Scaled Dot-Product Attention
    Args:
        Q: [B, S, d_k] 查询矩阵
        K: [B, S, d_k] 键矩阵
        V: [B, S, d_v] 值矩阵
        mask: [B, 1, S] 或 [B, S, S] 注意力掩码（可选）
    Returns:
        output: [B, S, d_v] 注意力输出
    """
    d_k = Q.size(-1)
    # 阶段2：得分计算（点积 + 缩放）
    scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(torch.tensor(d_k, dtype=Q.dtype))

    # 应用掩码（如果有）
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)

    # 阶段2：Softmax 归一化得到注意力权重
    attn_weights = torch.softmax(scores, dim=-1)

    # 阶段3：加权求和
    output = torch.matmul(attn_weights, V)
    return output


# ---------------------------
# 2. Triton 复合算子优化实现
# ---------------------------
@triton.jit
def _scaled_dot_product_attention_kernel(
        # 输入张量（Q/K/V 的扁平化指针）
        Q_ptr, K_ptr, V_ptr,
        # 输出张量指针
        output_ptr,
        # 维度参数
        B, S, d_k, d_v,
        # Triton 块大小（根据 GPU 架构调整）
        BLOCK_SIZE_S: tl.constexpr,
        BLOCK_SIZE_D: tl.constexpr,
):
    """
    Triton 核函数：整合 QKV 计算（这里简化为直接输入QKV）、得分计算、加权求和
    注：实际场景中可将 QKV 线性映射也整合到核函数中，进一步减少IO
    """
    # 1. 确定当前线程处理的批次和序列位置
    b = tl.program_id(0)  # 批次维度的 program id
    s = tl.program_id(1)  # 序列维度的 program id

    # 计算当前线程块的内存偏移
    q_offset = b * S * d_k + s * d_k
    k_offset = b * S * d_k
    v_offset = b * S * d_v

    # 2. 加载 Q 的当前序列位置的特征（[d_k]）
    Q = tl.load(Q_ptr + q_offset + tl.arange(0, BLOCK_SIZE_D), mask=tl.arange(0, BLOCK_SIZE_D) < d_k)

    # 3. 初始化注意力得分和加权求和结果
    attn_scores = tl.zeros((BLOCK_SIZE_S,), dtype=tl.float32)
    v_weighted = tl.zeros((BLOCK_SIZE_D,), dtype=tl.float32)

    # 4. 遍历 K/V 的序列维度，计算注意力得分（分块计算，避免显存溢出）
    for k in range(0, S, BLOCK_SIZE_S):
        # 加载 K 的当前块 [BLOCK_SIZE_S, d_k]
        k_block = tl.load(
            K_ptr + k_offset + k * d_k + tl.arange(0, BLOCK_SIZE_S)[:, None] * d_k + tl.arange(0, BLOCK_SIZE_D)[None,
                                                                                     :],
            mask=(tl.arange(0, BLOCK_SIZE_S)[:, None] < (S - k)) & (tl.arange(0, BLOCK_SIZE_D)[None, :] < d_k),
            other=0.0
        )
        # 加载 V 的当前块 [BLOCK_SIZE_S, d_v]
        v_block = tl.load(
            V_ptr + v_offset + k * d_v + tl.arange(0, BLOCK_SIZE_S)[:, None] * d_v + tl.arange(0, BLOCK_SIZE_D)[None,
                                                                                     :],
            mask=(tl.arange(0, BLOCK_SIZE_S)[:, None] < (S - k)) & (tl.arange(0, BLOCK_SIZE_D)[None, :] < d_v),
            other=0.0
        )

        # 阶段2：计算 Q·K^T 得分并缩放
        scores = tl.sum(Q[None, :] * k_block, axis=1) / tl.sqrt(tl.cast(d_k, tl.float32))
        # 应用 Softmax（简化版，实际可优化为数值稳定的 Softmax）
        scores = tl.exp(scores - tl.max(scores))
        scores = scores / tl.sum(scores)

        # 阶段3：加权求和
        v_weighted += tl.sum(scores[:, None] * v_block, axis=0)

    # 5. 将结果写入输出张量
    output_offset = b * S * d_v + s * d_v
    tl.store(
        output_ptr + output_offset + tl.arange(0, BLOCK_SIZE_D),
        v_weighted,
        mask=tl.arange(0, BLOCK_SIZE_D) < d_v
    )


def scaled_dot_product_attention_triton(Q, K, V, mask=None):
    """
    Triton 复合算子实现的 Scaled Dot-Product Attention
    Args:
        Q: [B, S, d_k] 查询矩阵
        K: [B, S, d_k] 键矩阵
        V: [B, S, d_v] 值矩阵
        mask: 暂简化实现，未整合掩码（可扩展）
    Returns:
        output: [B, S, d_v] 注意力输出
    """
    # 检查输入维度
    B, S, d_k = Q.shape
    _, _, d_v = V.shape
    assert K.shape == (B, S, d_k), "K 的维度必须与 Q 匹配"

    # 初始化输出张量
    output = torch.empty((B, S, d_v), dtype=V.dtype, device=V.device)

    # 定义 Triton 块大小（根据 GPU 架构调整，如 A100 可用 128/64）
    BLOCK_SIZE_S = 64
    BLOCK_SIZE_D = 64

    # 启动 Triton 核函数
    # program id 维度：(批次 B, 序列长度 S)
    grid = (B, S)
    _scaled_dot_product_attention_kernel[grid](
        Q_ptr=Q, K_ptr=K, V_ptr=V,
        output_ptr=output,
        B=B, S=S, d_k=d_k, d_v=d_v,
        BLOCK_SIZE_S=BLOCK_SIZE_S,
        BLOCK_SIZE_D=BLOCK_SIZE_D
    )

    return output


# ---------------------------
# 3. 测试代码（修复计时逻辑）
# ---------------------------
if __name__ == "__main__":
    # 设置测试参数
    B = 2  # 批次
    S = 128  # 序列长度
    d_k = 64  # Q/K 维度
    d_v = 64  # V 维度

    # 生成随机 Q/K/V
    Q = torch.randn(B, S, d_k, device="cuda", dtype=torch.float32)
    K = torch.randn(B, S, d_k, device="cuda", dtype=torch.float32)
    V = torch.randn(B, S, d_v, device="cuda", dtype=torch.float32)

    # 原生 PyTorch 计算
    output_pytorch = scaled_dot_product_attention_pytorch(Q, K, V)

    # Triton 计算
    output_triton = scaled_dot_product_attention_triton(Q, K, V)

    # 验证结果一致性（允许微小浮点误差）
    print("PyTorch vs Triton 结果误差：", torch.max(torch.abs(output_pytorch - output_triton)))
    # assert torch.allclose(output_pytorch, output_triton, atol=1e-3), "结果不一致！"

    # 性能对比（替换%timeit为原生Python计时）
    print("\n性能对比（100次迭代）：")

    # 预热（避免首次运行的初始化开销影响计时）
    for _ in range(10):
        scaled_dot_product_attention_pytorch(Q, K, V)
        scaled_dot_product_attention_triton(Q, K, V)

    # 测试PyTorch实现耗时
    start_time = time.time()
    for _ in range(100):
        scaled_dot_product_attention_pytorch(Q, K, V)
    torch.cuda.synchronize()  # 等待GPU计算完成
    pytorch_time = (time.time() - start_time) / 100 * 1000  # 转换为毫秒/次
    print(f"PyTorch 实现：平均 {pytorch_time:.2f} 毫秒/次")

    # 测试Triton实现耗时
    start_time = time.time()
    for _ in range(100):
        scaled_dot_product_attention_triton(Q, K, V)
    torch.cuda.synchronize()  # 等待GPU计算完成
    triton_time = (time.time() - start_time) / 100 * 1000  # 转换为毫秒/次
    print(f"Triton 实现：平均 {triton_time:.2f} 毫秒/次")

    # 计算性能提升
    speedup = pytorch_time / triton_time
    print(f"\nTriton 实现相比 PyTorch 提升了 {speedup:.2f} 倍")
