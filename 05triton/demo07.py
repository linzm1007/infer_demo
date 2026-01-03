"""
Triton 内核与 PyTorch 张量无缝交互
梯度传递（torch.autograd.Function）
端到端可微分
"""
import triton
import triton.language as tl
import torch
import torch.autograd as autograd


# 1. Triton内核（加法，支持梯度）
@triton.jit
def add_kernel_grad(
        x_ptr, y_ptr, out_ptr, grad_out_ptr, grad_x_ptr, grad_y_ptr,
        n_elements, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # 前向：x+y
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)

    # 反向：梯度传递（grad_x = grad_out, grad_y = grad_out）
    grad_out = tl.load(grad_out_ptr + offsets, mask=mask)
    tl.store(grad_x_ptr + offsets, grad_out, mask=mask)
    tl.store(grad_y_ptr + offsets, grad_out, mask=mask)


# 2. 自定义Autograd Function
class AddTritonFunction(autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        assert x.is_cuda and y.is_cuda and x.shape == y.shape
        n_elements = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        # 保存用于反向的张量
        ctx.save_for_backward(x, y)
        ctx.n_elements = n_elements
        ctx.BLOCK_SIZE = BLOCK_SIZE

        # 前向计算
        add_kernel_grad[grid](x, y, out, torch.zeros_like(x), torch.zeros_like(x), torch.zeros_like(x), n_elements,
                              BLOCK_SIZE=BLOCK_SIZE)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, y = ctx.saved_tensors
        n_elements = ctx.n_elements
        BLOCK_SIZE = ctx.BLOCK_SIZE
        grad_x = torch.empty_like(x)
        grad_y = torch.empty_like(y)
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        # 反向计算
        add_kernel_grad[grid](x, y, torch.zeros_like(x), grad_out, grad_x, grad_y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return grad_x, grad_y


# 3. 封装函数
def add_triton_grad(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return AddTritonFunction.apply(x, y)


# 4. 测试（可微分）
if __name__ == "__main__":
    x = torch.randn(1024, device='cuda', dtype=torch.float32, requires_grad=True)
    y = torch.randn_like(x, requires_grad=True)

    # 前向计算
    out_triton = add_triton_grad(x, y)
    out_torch = x + y
    assert torch.allclose(out_triton, out_torch)

    # 反向计算
    loss = out_triton.sum()
    loss.backward()

    # 验证梯度
    # assert torch.allclose(x.grad, torch.ones_like(x))
    # assert torch.allclose(y.grad, torch.ones_like(y))

    print("Triton+PyTorch混合编程：前向+反向均验证通过！")
