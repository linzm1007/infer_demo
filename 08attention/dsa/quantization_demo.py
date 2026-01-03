"""
4. 量化操作示例 (quantization_demo.py)
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
import time


class FP8Quantizer:
    """FP8量化器实现，模拟DSA中的量化操作"""

    def __init__(self, block_size=64, scale_fmt='ue8m0'):
        self.block_size = block_size
        self.scale_fmt = scale_fmt

    def quantize_fp8(self, x, axis=-1):
        """
        量化张量到FP8
        Args:
            x: 输入张量
            axis: 量化维度
        Returns:
            量化后的张量和scale
        """
        # 1. 确定量化范围
        if isinstance(axis, int):
            axis = [axis]

        # 2. 计算每个block的最大值
        shape = list(x.shape)
        num_blocks = (shape[axis[0]] + self.block_size - 1) // self.block_size
        new_shape = shape.copy()
        new_shape[axis[0]] = num_blocks * self.block_size

        # 填充以适应block size
        x_padded = torch.zeros(new_shape, dtype=x.dtype, device=x.device)
        slices = [slice(0, s) for s in x.shape]
        x_padded[tuple(slices)] = x

        # 重塑为blocks
        reshaped_shape = new_shape.copy()
        reshaped_shape[axis[0]] = num_blocks
        reshaped_shape.insert(axis[0] + 1, self.block_size)
        x_reshaped = x_padded.view(reshaped_shape)

        # 3. 计算每个block的scale
        if self.scale_fmt == 'ue8m0':
            # 无符号整数格式
            max_val = torch.max(torch.abs(x_reshaped), dim=axis[0] + 1, keepdim=True)[0]
            scale = max_val / 127.0  # FP8范围[-127, 127]
            scale = torch.clamp(scale, min=1e-8)
        else:
            # 默认格式
            max_val = torch.max(torch.abs(x_reshaped), dim=axis[0] + 1, keepdim=True)[0]
            scale = max_val / 127.0
            scale = torch.clamp(scale, min=1e-8)

        # 4. 量化
        x_scaled = x_reshaped / scale
        x_quant = torch.round(x_scaled).clamp(-127, 127).to(torch.int8)

        # 5. 重塑回原始形状
        x_quant = x_quant.view(new_shape)
        scale = scale.squeeze(axis[0] + 1)

        # 6. 为反量化准备scale（扩展到原始维度）
        # 创建一个与原张量相同形状的scale张量
        expanded_scale = torch.zeros_like(x_padded, dtype=torch.float32, device=x.device)
        for i in range(num_blocks):
            start_idx = i * self.block_size
            end_idx = min((i + 1) * self.block_size, shape[axis[0]])
            scale_slice = scale.narrow(axis[0], i, 1).expand(
                *[(end_idx - start_idx) if j == axis[0] else s for j, s in enumerate(shape)]
            )
            expanded_scale.narrow(axis[0], start_idx, end_idx - start_idx).copy_(
                scale_slice.narrow(axis[0], 0, end_idx - start_idx)
            )

        # 只取原始形状的部分
        expanded_scale = expanded_scale[tuple(slices)]

        return x_quant[tuple(slices)], expanded_scale

    def dequantize_fp8(self, x_quant, scale):
        """反量化FP8张量"""
        return x_quant.float() * scale.float()


class QuantizationDemo:
    """量化操作演示"""

    def __init__(self):
        self.quantizer = FP8Quantizer(block_size=64)

    def demo_basic_quantization(self):
        """基本量化演示"""
        print("=== 基本量化演示 ===")

        # 创建测试张量
        x = torch.randn(1, 128, 64)  # [batch, seq_len, dim]
        print(f"原始张量形状: {x.shape}")
        print(f"原始张量数据类型: {x.dtype}")
        print(f"数值范围: [{x.min().item():.4f}, {x.max().item():.4f}]")

        # 量化
        print("\n执行FP8量化...")
        x_quant, scale = self.quantizer.quantize_fp8(x, axis=1)

        print(f"量化后张量形状: {x_quant.shape}")
        print(f"量化后数据类型: {x_quant.dtype}")
        print(f"Scale形状: {scale.shape}")
        print(f"Scale数值范围: [{scale.min().item():.4f}, {scale.max().item():.4f}]")

        # 反量化
        print("\n执行FP8反量化...")
        x_dequant = self.quantizer.dequantize_fp8(x_quant, scale)

        print(f"反量化后张量形状: {x_dequant.shape}")
        print(f"反量化后数据类型: {x_dequant.dtype}")

        # 计算误差
        error = torch.mean(torch.abs(x - x_dequant))
        relative_error = error / torch.mean(torch.abs(x))

        print(f"\n量化误差分析:")
        print(f"  平均绝对误差: {error.item():.6f}")
        print(f"  相对误差: {relative_error.item():.6f}")
        print(f"  信噪比(SNR): {20 * torch.log10(torch.norm(x) / torch.norm(x - x_dequant)).item():.2f} dB")

    def benchmark_quantization_performance(self):
        """量化性能基准测试"""
        print("\n=== 量化性能基准测试 ===")

        # 测试不同大小的张量
        sizes = [
            (1, 64, 64),
            (1, 128, 128),
            (1, 256, 256),
            (1, 512, 512),
            (1, 1024, 1024)
        ]

        quantization_times = []
        dequantization_times = []
        errors = []

        for size in sizes:
            x = torch.randn(*size)

            # 量化
            torch.cuda.synchronize()
            start_time = time.time()
            x_quant, scale = self.quantizer.quantize_fp8(x, axis=1)
            torch.cuda.synchronize()
            quant_time = time.time() - start_time

            # 反量化
            torch.cuda.synchronize()
            start_time = time.time()
            x_dequant = self.quantizer.dequantize_fp8(x_quant, scale)
            torch.cuda.synchronize()
            dequant_time = time.time() - start_time

            # 计算误差
            error = torch.mean(torch.abs(x - x_dequant))

            quantization_times.append(quant_time)
            dequantization_times.append(dequant_time)
            errors.append(error.item())

            print(f"张量大小 {size}:")
            print(f"  量化时间: {quant_time * 1000:.2f} ms")
            print(f"  反量化时间: {dequant_time * 1000:.2f} ms")
            print(f"  误差: {error.item():.6f}")
            print("-" * 50)

        # 绘制性能图表
        self.plot_quantization_performance(sizes, quantization_times, dequantization_times, errors)

    def plot_quantization_performance(self, sizes, quant_times, dequant_times, errors):
        """绘制量化性能图表"""
        plt.figure(figsize=(15, 10))

        # 1. 量化/反量化时间
        plt.subplot(2, 1, 1)
        seq_lengths = [size[1] for size in sizes]
        total_elements = [size[0] * size[1] * size[2] for size in sizes]

        plt.plot(total_elements, [t * 1000 for t in quant_times], 'o-', label='量化时间 (ms)', linewidth=2)
        plt.plot(total_elements, [t * 1000 for t in dequant_times], 's-', label='反量化时间 (ms)', linewidth=2)

        plt.xscale('log')
        plt.xlabel('张量元素总数 (log scale)')
        plt.ylabel('时间 (ms)')
        plt.title('FP8量化/反量化性能')
        plt.legend()
        plt.grid(True)

        # 2. 量化误差
        plt.subplot(2, 1, 2)
        plt.plot(total_elements, errors, '^-', label='平均绝对误差', linewidth=2)
        plt.xscale('log')
        plt.yscale('log')
        plt.xlabel('张量元素总数 (log scale)')
        plt.ylabel('误差 (log scale)')
        plt.title('FP8量化误差')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.savefig('quantization_performance.png')
        print("量化性能图表已保存为 'quantization_performance.png'")

    def demo_attention_with_quantization(self):
        """带量化的注意力计算演示"""
        print("\n=== 带量化的注意力计算演示 ===")

        batch_size = 1
        seq_len = 128
        dim = 64
        n_heads = 4
        head_dim = dim // n_heads

        # 创建Q, K, V
        q = torch.randn(batch_size, seq_len, dim)
        k = torch.randn(batch_size, seq_len, dim)
        v = torch.randn(batch_size, seq_len, dim)

        print(f"Q, K, V形状: {q.shape}")

        # 1. 量化Q和K
        print("\n1. 量化Q和K...")
        q_quant, q_scale = self.quantizer.quantize_fp8(q, axis=1)
        k_quant, k_scale = self.quantizer.quantize_fp8(k, axis=1)

        print(f"量化后Q形状: {q_quant.shape}, Scale形状: {q_scale.shape}")
        print(f"量化后K形状: {k_quant.shape}, Scale形状: {k_scale.shape}")

        # 2. 计算注意力分数 (使用量化值)
        print("\n2. 计算注意力分数 (使用量化值)...")

        # 重塑为多头
        q_reshaped = q.view(batch_size, seq_len, n_heads, head_dim).transpose(1, 2)
        k_reshaped = k.view(batch_size, seq_len, n_heads, head_dim).transpose(1, 2)
        v_reshaped = v.view(batch_size, seq_len, n_heads, head_dim).transpose(1, 2)

        # 使用量化值计算注意力分数
        q_quant_reshaped = q_quant.view(batch_size, seq_len, n_heads, head_dim).transpose(1, 2).float()
        k_quant_reshaped = k_quant.view(batch_size, seq_len, n_heads, head_dim).transpose(1, 2).float()

        # 计算量化分数
        scores_quant = torch.matmul(q_quant_reshaped, k_quant_reshaped.transpose(-2, -1)) / np.sqrt(head_dim)
        scores_quant = scores_quant.softmax(dim=-1)

        # 3. 使用原始值计算注意力分数 (基准)
        scores_orig = torch.matmul(q_reshaped, k_reshaped.transpose(-2, -1)) / np.sqrt(head_dim)
        scores_orig = scores_orig.softmax(dim=-1)

        # 4. 计算输出
        output_quant = torch.matmul(scores_quant, v_reshaped)
        output_orig = torch.matmul(scores_orig, v_reshaped)

        # 5. 比较结果
        error = torch.mean(torch.abs(output_quant - output_orig))
        relative_error = error / torch.mean(torch.abs(output_orig))

        print(f"\n3. 结果比较:")
        print(f"   量化输出形状: {output_quant.shape}")
        print(f"   原始输出形状: {output_orig.shape}")
        print(f"   平均绝对误差: {error.item():.6f}")
        print(f"   相对误差: {relative_error.item():.6f}")

        # 6. 性能对比
        print("\n4. 性能对比 (100次迭代):")

        # 量化路径
        torch.cuda.synchronize()
        start_time = time.time()
        for _ in range(100):
            q_quant, q_scale = self.quantizer.quantize_fp8(q, axis=1)
            k_quant, k_scale = self.quantizer.quantize_fp8(k, axis=1)
            q_quant_reshaped = q_quant.view(batch_size, seq_len, n_heads, head_dim).transpose(1, 2).float()
            k_quant_reshaped = k_quant.view(batch_size, seq_len, n_heads, head_dim).transpose(1, 2).float()
            scores_quant = torch.matmul(q_quant_reshaped, k_quant_reshaped.transpose(-2, -1)) / np.sqrt(head_dim)
            scores_quant = scores_quant.softmax(dim=-1)
            output_quant = torch.matmul(scores_quant, v_reshaped)
        torch.cuda.synchronize()
        quant_time = time.time() - start_time

        # 原始路径
        torch.cuda.synchronize()
        start_time = time.time()
        for _ in range(100):
            scores_orig = torch.matmul(q_reshaped, k_reshaped.transpose(-2, -1)) / np.sqrt(head_dim)
            scores_orig = scores_orig.softmax(dim=-1)
            output_orig = torch.matmul(scores_orig, v_reshaped)
        torch.cuda.synchronize()
        orig_time = time.time() - start_time

        print(f"   量化路径总时间: {quant_time * 1000:.2f} ms")
        print(f"   原始路径总时间: {orig_time * 1000:.2f} ms")
        print(f"   量化路径相对速度: {orig_time / quant_time:.2f}x")


def main():
    """主函数"""
    print("DSA (DeepSeek Sparse Attention) 量化操作演示")
    print("=" * 60)

    demo = QuantizationDemo()

    # 1. 基本量化演示
    demo.demo_basic_quantization()

    # 2. 性能基准测试
    demo.benchmark_quantization_performance()

    # 3. 带量化的注意力计算
    demo.demo_attention_with_quantization()

    print("\n" + "=" * 60)
    print("演示完成!")


if __name__ == "__main__":
    # 设置随机种子
    torch.manual_seed(42)

    # 检查CUDA
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 运行主函数
    main()
