"""
Triton 调试与错误处理
核心修复点：
1. 修复tl.device_print的参数格式（避免对constexpr类型使用索引）
2. 适配Triton 3.5.0的API规范
3. 优化错误处理逻辑
"""
import torch
import triton
import triton.language as tl

# 设备配置
device = torch.device("cuda:0")
torch.manual_seed(42)

# 打印Triton版本，方便排查兼容问题
print(f"📌 当前Triton版本：{triton.__version__}")


# 1. 修复后的带调试Kernel（适配Triton 3.5.0）
@triton.jit
def debug_add_kernel(
        x_ptr, y_ptr, z_ptr, n_elements,
        BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    # 调试：打印块索引和偏移（仅第一个块，修复参数格式）
    if pid == 0:
        # 修复：直接使用offsets[0]，而不是对consts使用索引
        tl.device_print("pid=0, block_start=%d, offsets[0]=%d", block_start, offsets[0])

    # 静态断言：编译期检查块大小
    tl.static_assert(BLOCK_SIZE <= 1024, "BLOCK_SIZE must be ≤ 1024 (编译期断言失败)")

    # 掩码：避免指针越界
    mask = offsets < n_elements
    # 加载数据（带越界保护）
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)

    # 静态断言：检查数据类型
    tl.static_assert(x.dtype == tl.float32, "Input dtype must be float32 (编译期断言失败)")

    # 核心计算
    z = x + y
    # 存储结果（带掩码保护）
    tl.store(z_ptr + offsets, z, mask=mask)


# 2. 错误处理封装函数（适配Triton 3.5.0的错误类型）
def safe_add_triton(x, y, block_size=1024):
    try:
        # Python层前置检查（减少Kernel编译错误）
        assert x.shape == y.shape, f"形状不匹配：x={x.shape}, y={y.shape}"
        assert x.is_cuda and y.is_cuda, "输入必须是CUDA张量"
        assert x.dtype == torch.float32, "仅支持float32类型（当前：{}）".format(x.dtype)

        n_elements = x.numel()
        z = torch.empty_like(x)
        BLOCK_SIZE = block_size

        # 计算网格大小
        grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
        # 启动Kernel
        debug_add_kernel[grid](x, y, z, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return z, None

    except triton.compiler.errors.CompilationError as e:
        # 精准捕获编译期错误
        err_str = str(e)
        if "static_assert" in err_str:
            error_msg = "❌ 静态断言失败：BLOCK_SIZE超过1024（编译期检查）"
        elif "dtype" in err_str or "float32" in err_str:
            error_msg = "❌ 数据类型错误：仅支持float32"
        elif "unsupported tensor index" in err_str:
            error_msg = "❌ 索引错误：避免对constexpr类型使用数组索引操作"
        else:
            error_msg = f"❌ 编译期错误：{err_str[:150]}"
        return None, error_msg
    except Exception as e:
        # 捕获其他运行时错误
        error_type = type(e).__name__
        error_msg = f"❌ 运行时错误：{error_type}: {str(e)[:150]}"
        return None, error_msg


# 3. 测试错误处理流程
if __name__ == "__main__":
    # 生成测试数据（1000元素的float32 CUDA张量）
    x = torch.randn(1000, device=device, dtype=torch.float32)
    y = torch.randn(1000, device=device, dtype=torch.float32)

    # 测试1：故意触发BLOCK_SIZE超限（静态断言失败）
    print("\n===== 测试1：触发静态断言错误 =====")
    z, err = safe_add_triton(x, y, block_size=2048)  # 故意设置超过1024
    print(err)

    # 测试2：正常运行（验证调试和计算）
    print("\n===== 测试2：正常运行 =====")
    z, err = safe_add_triton(x, y, block_size=1024)  # 正确设置
    if err:
        print(err)
    else:
        # 验证结果一致性
        assert torch.allclose(z, x + y, rtol=1e-5, atol=1e-6), "结果不一致！"
        print(f"✅ 正常运行成功：输出均值={z.mean().item():.4f}")
        print(f"   最大绝对误差：{(z - (x + y)).abs().max().item():.6f}")

    # 4. Triton 3.x调试技巧总结
    print("\n===== Triton 3.x 调试与错误处理核心技巧 =====")
    print("  1. 调试打印：tl.device_print(\"fmt\", arg1, arg2) - 避免对constexpr使用索引")
    print("  2. 静态断言：tl.static_assert(条件, 提示语) - 编译期检查")
    print("  3. 掩码保护：所有内存操作必须加mask参数")
    print("  4. 分层检查：Python层验证形状/设备/类型")
    print("  5. 版本适配：Triton 3.x使用tl.device_print，注意constexpr索引限制")
    print("  6. 小批量测试：先用小张量验证，再放大规模")
