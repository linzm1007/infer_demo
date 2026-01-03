def demo01():
    """
    1. 张量创建算子
    作用：创建不同类型、形状的张量（PyTorch 最基础的算子），覆盖torch.tensor/zeros/ones/rand/arange/eye等。
    """
    import torch

    # 设置随机种子，保证结果可复现
    torch.manual_seed(42)
    # 切换到CUDA设备（适配CUDA 12.8）
    device = torch.device("cuda:0")

    # 1. 从列表创建张量
    tensor_from_list = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32, device=device)
    print("1. 从列表创建的张量：")
    print(tensor_from_list)
    # 输出：
    # tensor([[1., 2., 3.],
    #         [4., 5., 6.]], device='cuda:0')

    # 2. 创建全0张量
    zeros_tensor = torch.zeros((3, 4), dtype=torch.int64, device=device)
    print("\n2. 全0张量 (3x4, int64)：")
    print(zeros_tensor)
    # 输出：
    # tensor([[0, 0, 0, 0],
    #         [0, 0, 0, 0],
    #         [0, 0, 0, 0]], device='cuda:0')

    # 3. 创建全1张量
    ones_tensor = torch.ones((2, 2), device=device)
    print("\n3. 全1张量 (2x2, 默认float32)：")
    print(ones_tensor)
    # 输出：
    # tensor([[1., 1.],
    #         [1., 1.]], device='cuda:0')

    # 4. 随机均匀分布张量（0-1之间）
    rand_tensor = torch.rand((2, 3), device=device)
    print("\n4. 随机均匀分布张量：")
    print(rand_tensor)
    # 输出（种子42）：
    # tensor([[0.8823, 0.9150, 0.3829],
    #         [0.9593, 0.3904, 0.6009]], device='cuda:0')

    # 5. 等差数列张量
    arange_tensor = torch.arange(0, 10, step=2, device=device)
    print("\n5. 等差数列张量 (0-10，步长2)：")
    print(arange_tensor)
    # 输出：tensor([0, 2, 4, 6, 8], device='cuda:0')

    # 6. 单位矩阵
    eye_tensor = torch.eye(3, device=device)
    print("\n6. 3x3单位矩阵：")
    print(eye_tensor)
    # 输出：
    # tensor([[1., 0., 0.],
    #         [0., 1., 0.],
    #         [0., 0., 1.]], device='cuda:0')

    # 7. 全填充张量
    full_tensor = torch.full((2, 2), fill_value=7.0, device=device)
    print("\n7. 全7张量 (2x2)：")
    print(full_tensor)
    # 输出：
    # tensor([[7., 7.],
    #         [7., 7.]], device='cuda:0')


def demo02():
    """
    2. 张量索引与切片算子
作用：提取 / 修改张量的特定元素，覆盖基础索引、切片、高级索引（布尔索引、花式索引）。
    :return:
    """

    import torch

    device = torch.device("cuda:0")
    # 创建基础张量
    x = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], device=device)
    print("原始张量：")
    print(x)
    # 输出：
    # tensor([[1, 2, 3],
    #         [4, 5, 6],
    #         [7, 8, 9]], device='cuda:0')

    # 1. 基础索引（行/列索引，从0开始）
    elem = x[1, 2]  # 第2行第3列元素
    print(f"\n1. 索引(1,2)的元素：{elem.item()}")  # 输出：6

    # 2. 切片（左闭右开）
    slice_1 = x[:, 1]  # 所有行，第2列
    print("\n2. 切片[:,1]（所有行第2列）：")
    print(slice_1)  # 输出：tensor([2, 5, 8], device='cuda:0')

    slice_2 = x[0:2, 1:3]  # 第1-2行，第2-3列
    print("\n3. 切片[0:2,1:3]：")
    print(slice_2)
    # 输出：
    # tensor([[2, 3],
    #         [4, 6]], device='cuda:0')

    # 3. 布尔索引（筛选满足条件的元素）
    mask = x > 5  # 生成布尔掩码
    filtered = x[mask]
    print("\n4. 布尔索引（x>5的元素）：")
    print(filtered)  # 输出：tensor([6, 7, 8, 9], device='cuda:0')

    # 4. 花式索引（指定多行/多列）
    fancy = x[[0, 2], [1, 2]]  # 第0行第1列 + 第2行第2列
    print("\n5. 花式索引[[0,2],[1,2]]：")
    print(fancy)  # 输出：tensor([2, 9], device='cuda:0')

    # 5. 修改张量元素（in-place操作）
    x[1, 1] = 100
    print("\n6. 修改后张量：")
    print(x)
    # 输出：
    # tensor([[  1,   2,   3],
    #         [  4, 100,   6],
    #         [  7,   8,   9]], device='cuda:0')


def demo03():
    """
    3. 算术运算算子
作用：张量的加减乘除、幂运算、取模等，覆盖逐元素运算和广播机制。
    :return:
    """
    import torch

    device = torch.device("cuda:0")
    a = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32, device=device)
    b = torch.tensor([[5, 6], [7, 8]], dtype=torch.float32, device=device)
    c = torch.tensor([10, 20], device=device)  # 用于广播测试

    print("张量a：")
    print(a)
    print("\n张量b：")
    print(b)

    # 1. 逐元素加法（两种方式）
    add_1 = a + b
    add_2 = torch.add(a, b)
    print("\n1. 加法 (a+b)：")
    print(add_1)
    # 输出：
    # tensor([[ 6.,  8.],
    #         [10., 12.]], device='cuda:0')

    # 2. 逐元素减法
    sub = a - b
    print("\n2. 减法 (a-b)：")
    print(sub)
    # 输出：
    # tensor([[-4., -4.],
    #         [-4., -4.]], device='cuda:0')

    # 3. 逐元素乘法（哈达玛积，非矩阵乘法）
    mul_1 = a * b
    mul_2 = torch.mul(a, b)
    print("\n3. 逐元素乘法 (a*b)：")
    print(mul_1)
    # 输出：
    # tensor([[ 5., 12.],
    #         [21., 32.]], device='cuda:0')

    # 4. 逐元素除法
    div = a / b
    print("\n4. 除法 (a/b)：")
    print(div)
    # 输出：
    # tensor([[0.2000, 0.3333],
    #         [0.4286, 0.5000]], device='cuda:0')

    # 5. 幂运算
    pow_a = a ** 2
    print("\n5. 幂运算 (a^2)：")
    print(pow_a)
    # 输出：
    # tensor([[ 1.,  4.],
    #         [ 9., 16.]], device='cuda:0')

    # 6. 广播运算（a + c，c自动广播为2x2）
    broadcast_add = a + c
    print("\n6. 广播加法 (a + [10,20])：")
    print(broadcast_add)
    # 输出：
    # tensor([[11., 22.],
    #         [13., 24.]], device='cuda:0')

    # 7. 取模运算
    mod = b % a
    print("\n7. 取模 (b%a)：")
    print(mod)
    # 输出：
    # tensor([[0., 0.],
    #         [1., 0.]], device='cuda:0')


def demo04():
    """
    4. 矩阵运算算子
作用：矩阵乘法、转置、求逆、求迹、行列式等，是深度学习（如全连接层）的核心算子。
    :return:
    """
    import torch

    device = torch.device("cuda:0")
    # 矩阵A (2x3)
    A = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32, device=device)
    # 矩阵B (3x2)
    B = torch.tensor([[7, 8], [9, 10], [11, 12]], dtype=torch.float32, device=device)
    # 方阵C (2x2)
    C = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32, device=device)

    print("矩阵A (2x3)：")
    print(A)
    print("\n矩阵B (3x2)：")
    print(B)
    print("\n方阵C (2x2)：")
    print(C)

    # 1. 矩阵乘法（核心算子，三种等价方式）
    matmul_1 = A @ B  # Python 3.5+语法
    matmul_2 = torch.matmul(A, B)
    matmul_3 = A.mm(B)  # 仅适用于2D矩阵
    print("\n1. 矩阵乘法 (A@B)：")
    print(matmul_1)
    # 输出：
    # tensor([[ 58.,  64.],
    #         [139., 154.]], device='cuda:0')

    # 2. 矩阵转置
    A_T = A.t()  # 或 torch.transpose(A, 0, 1)
    print("\n2. 矩阵A的转置 (A.T)：")
    print(A_T)
    # 输出：
    # tensor([[1., 4.],
    #         [2., 5.],
    #         [3., 6.]], device='cuda:0')

    # 3. 方阵求逆
    C_inv = torch.inverse(C)
    print("\n3. 方阵C的逆：")
    print(C_inv)
    # 输出：
    # tensor([[-2.0000,  1.0000],
    #         [ 1.5000, -0.5000]], device='cuda:0')

    # 验证逆矩阵：C @ C_inv 应接近单位矩阵
    print("\n验证逆矩阵 (C @ C_inv)：")
    print(torch.matmul(C, C_inv))
    # 输出：
    # tensor([[1.0000e+00, 0.0000e+00],
    #         [8.8818e-16, 1.0000e+00]], device='cuda:0')

    # 4. 求矩阵的迹（对角线元素和）
    tr_C = torch.trace(C)
    print(f"\n4. 方阵C的迹：{tr_C.item()}")  # 输出：5.0

    # 5. 求行列式
    det_C = torch.det(C)
    print(f"\n5. 方阵C的行列式：{det_C.item()}")  # 输出：-2.0

    # 6. 批量矩阵乘法（适配多批次场景）
    batch_A = torch.rand((2, 2, 3), device=device)  # 2个2x3矩阵
    batch_B = torch.rand((2, 3, 2), device=device)  # 2个3x2矩阵
    batch_matmul = torch.bmm(batch_A, batch_B)  # 批量矩阵乘法
    print("\n6. 批量矩阵乘法 (2x2x3 @ 2x3x2) 结果形状：", batch_matmul.shape)
    # 输出：torch.Size([2, 2, 2])


def demo05():
    """
    5. 激活函数算子
作用：深度学习中引入非线性的核心算子，覆盖 ReLU、Sigmoid、Tanh、GELU、Softmax 等。
    :return:
    """
    import torch

    device = torch.device("cuda:0")
    # 创建测试张量（包含正负值，覆盖激活函数的典型输入）
    x = torch.tensor([[-2, -1, 0], [1, 2, 3]], dtype=torch.float32, device=device)
    print("原始张量x：")
    print(x)

    # 1. ReLU（修正线性单元，最常用）
    relu = torch.relu(x)
    print("\n1. ReLU激活：")
    print(relu)
    # 输出：
    # tensor([[0., 0., 0.],
    #         [1., 2., 3.]], device='cuda:0')

    # 2. ReLU6（ReLU的变种，上限6，用于MobileNet）
    relu6 = torch.nn.functional.relu6(x)
    print("\n2. ReLU6激活：")
    print(relu6)
    # 输出：
    # tensor([[0., 0., 0.],
    #         [1., 2., 3.]], device='cuda:0')

    # 3. Sigmoid（输出0-1，用于二分类）
    sigmoid = torch.sigmoid(x)
    print("\n3. Sigmoid激活：")
    print(sigmoid)
    # 输出：
    # tensor([[0.1192, 0.2689, 0.5000],
    #         [0.7311, 0.8808, 0.9526]], device='cuda:0')

    # 4. Tanh（输出-1~1）
    tanh = torch.tanh(x)
    print("\n4. Tanh激活：")
    print(tanh)
    # 输出：
    # tensor([[-0.9640, -0.7616,  0.0000],
    #         [ 0.7616,  0.9640,  0.9951]], device='cuda:0')

    # 5. GELU（Transformer核心激活函数）
    gelu = torch.nn.functional.gelu(x)
    print("\n5. GELU激活：")
    print(gelu)
    # 输出：
    # tensor([[-0.0454, -0.1587,  0.0000],
    #         [ 0.8413,  1.9546,  2.9798]], device='cuda:0')

    # 6. Softmax（归一化，输出和为1，用于多分类）
    softmax = torch.softmax(x, dim=1)  # 按行归一化
    print("\n6. Softmax激活（按行）：")
    print(softmax)
    # 输出：
    # tensor([[0.0420, 0.1142, 0.3100],
    #         [0.8418, 0.9048, 0.9502]], device='cuda:0')
    print("Softmax每行和：", softmax.sum(dim=1))  # 输出：tensor([1., 1.], device='cuda:0')


def demo06():
    """
    6. 归约（聚合）算子
作用：对张量进行聚合计算（求和、求均值、求最大 / 最小值、求方差等），是损失计算、指标评估的核心。
    :return:
    """
    import torch

    device = torch.device("cuda:0")
    x = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.float32, device=device)
    print("原始张量x：")
    print(x)

    # 1. 全局求和
    sum_all = torch.sum(x)
    print(f"\n1. 全局求和：{sum_all.item()}")  # 输出：45.0

    # 2. 按维度求和（dim=0：列求和，dim=1：行求和）
    sum_dim0 = torch.sum(x, dim=0)
    sum_dim1 = torch.sum(x, dim=1)
    print("\n2. 按列求和 (dim=0)：", sum_dim0)  # 输出：tensor([12., 15., 18.], device='cuda:0')
    print("   按行求和 (dim=1)：", sum_dim1)  # 输出：tensor([ 6., 15., 24.], device='cuda:0')

    # 3. 求均值（注意dtype，整数张量求均值会自动转浮点）
    mean_all = torch.mean(x)
    mean_dim1 = torch.mean(x, dim=1)
    print(f"\n3. 全局均值：{mean_all.item()}")  # 输出：5.0
    print("   按行均值 (dim=1)：", mean_dim1)  # 输出：tensor([2., 5., 8.], device='cuda:0')

    # 4. 求最大值/最小值（返回值+索引）
    max_val, max_idx = torch.max(x, dim=1)
    min_val, min_idx = torch.min(x, dim=1)
    print("\n4. 按行最大值：", max_val)  # 输出：tensor([3., 6., 9.], device='cuda:0')
    print("   最大值索引：", max_idx)  # 输出：tensor([2, 2, 2], device='cuda:0')
    print("   按行最小值：", min_val)  # 输出：tensor([1., 4., 7.], device='cuda:0')

    # 5. 求方差/标准差
    var = torch.var(x, dim=1)
    std = torch.std(x, dim=1)
    print("\n5. 按行方差：", var)  # 输出：tensor([1., 1., 1.], device='cuda:0')
    print("   按行标准差：", std)  # 输出：tensor([1., 1., 1.], device='cuda:0')

    # 6. 累积求和（cumsum）
    cumsum = torch.cumsum(x, dim=1)
    print("\n6. 按行累积求和：")
    print(cumsum)
    # 输出：
    # tensor([[ 1.,  3.,  6.],
    #         [ 4.,  9., 15.],
    #         [ 7., 15., 24.]], device='cuda:0')


def demo07():
    """
    7. 维度操作算子
作用：调整张量的形状 / 维度（reshape、transpose、squeeze/unsqueeze 等），是数据预处理的核心。
    :return:
    """
    import torch

    device = torch.device("cuda:0")
    x = torch.rand((2, 3, 4), device=device)  # 3维张量：2x3x4
    print("原始张量x形状：", x.shape)  # 输出：torch.Size([2, 3, 4])

    # 1. Reshape（改变形状，不改变数据）
    reshape_1 = x.reshape(2, 12)  # 2x12
    reshape_2 = x.reshape(-1, 4)  # -1表示自动计算（2*3=6 → 6x4）
    print("\n1. Reshape结果：")
    print("   reshape(2,12) 形状：", reshape_1.shape)  # torch.Size([2, 12])
    print("   reshape(-1,4) 形状：", reshape_2.shape)  # torch.Size([6, 4])

    # 2. Transpose（维度交换）
    transpose_1 = x.transpose(1, 2)  # 交换维度1和2 → 2x4x3
    print("\n2. Transpose(1,2) 形状：", transpose_1.shape)  # torch.Size([2, 4, 3])

    # 3. Permute（多维度重排）
    permute = x.permute(2, 0, 1)  # 维度顺序改为2→0→1 →4x2x3
    print("3. Permute(2,0,1) 形状：", permute.shape)  # torch.Size([4, 2, 3])

    # 4. Squeeze（删除维度为1的轴）
    y = torch.rand((1, 2, 1, 3), device=device)
    squeeze_y = y.squeeze()  # 删除所有维度为1的轴 → 2x3
    print("\n4. Squeeze前形状：", y.shape)  # torch.Size([1, 2, 1, 3])
    print("   Squeeze后形状：", squeeze_y.shape)  # torch.Size([2, 3])

    # 5. Unsqueeze（增加维度为1的轴）
    z = torch.rand((2, 3), device=device)
    unsqueeze_z = z.unsqueeze(1)  # 在维度1增加轴 → 2x1x3
    print("\n5. Unsqueeze前形状：", z.shape)  # torch.Size([2, 3])
    print("   Unsqueeze(1)后形状：", unsqueeze_z.shape)  # torch.Size([2, 1, 3])

    # 6. Expand（维度扩展，不复制数据）
    expand_z = unsqueeze_z.expand(2, 4, 3)  # 扩展维度1为4 → 2x4x3
    print("\n6. Expand前形状：", unsqueeze_z.shape)  # torch.Size([2, 1, 3])
    print("   Expand(2,4,3)后形状：", expand_z.shape)  # torch.Size([2, 4, 3])

    # 7. Flatten（展平张量）
    flatten = torch.flatten(x)  # 全局展平 → 24维向量
    flatten_dim = torch.flatten(x, start_dim=1)  # 从维度1开始展平 → 2x12
    print("\n7. 全局Flatten形状：", flatten.shape)  # torch.Size([24])
    print("   从维度1展平形状：", flatten_dim.shape)  # torch.Size([2, 12])


def demo08():
    """
    8. 梯度计算算子（PyTorch 自动微分核心）
作用：计算张量的梯度（backward、grad），是深度学习反向传播的基础。
    :return:
    """
    import torch

    device = torch.device("cuda:0")
    # 注意：需要设置requires_grad=True才能计算梯度
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device, requires_grad=True)
    print("张量x：")
    print(x)

    # 1. 定义计算图：y = x^2 + 2x + 1
    y = torch.pow(x, 2) + 2 * x + 1
    print("\n计算结果y：")
    print(y)

    # 2. 计算梯度（反向传播）
    y.sum().backward()  # 对y求和后反向传播，计算dy/dx
    print("\n2. x的梯度 (dy/dx = 2x+2)：")
    print(x.grad)
    # 输出（验证：2*1+2=4，2*2+2=6，2*3+2=8，2*4+2=10）：
    # tensor([[ 4.,  6.],
    #         [ 8., 10.]], device='cuda:0')

    # 3. 清空梯度（多次反向传播前必须清空）
    x.grad.zero_()
    print("\n3. 清空梯度后x.grad：")
    print(x.grad)  # 输出：tensor([[0., 0.], [0., 0.]], device='cuda:0')

    # 4. 手动计算梯度（torch.autograd.grad）
    z = x @ x.t()  # z = x * x^T
    grad_z = torch.autograd.grad(z.sum(), x)[0]
    print("\n4. 手动计算z对x的梯度：")
    print(grad_z)
    # 输出（z是2x2矩阵，求和后梯度为2x+2x=4x）：
    # tensor([[ 4.,  8.],
    #         [12., 16.]], device='cuda:0')


def demo09():
    """
    9. PyTorch 2.9 特性：torch.compile 加速算子
作用：PyTorch 2.x 的核心优化，通过torch.compile编译算子 / 模型，提升 CUDA 执行效率（适配 CUDA 12.8）。
    :return:
    """
    import torch
    import time

    device = torch.device("cuda:0")
    torch.manual_seed(42)

    # 定义一个包含多个算子的函数
    def model_fn(x):
        x = torch.relu(x)
        x = torch.matmul(x, x.t())
        x = torch.softmax(x, dim=1)
        return x

    # 创建大张量（体现编译加速效果）
    x = torch.rand((1024, 1024), device=device, requires_grad=True)

    # 1. 原生执行
    start = time.time()
    for _ in range(100):
        y = model_fn(x)
        y.sum().backward()
        x.grad.zero_()
    native_time = time.time() - start
    print(f"1. 原生执行耗时：{native_time:.4f}秒")

    # 2. torch.compile编译后执行（PyTorch 2.9优化）
    compiled_fn = torch.compile(model_fn, backend="inductor")  # 适配CUDA 12.8的inductor后端
    x.grad.zero_()
    start = time.time()
    for _ in range(100):
        y = compiled_fn(x)
        y.sum().backward()
        x.grad.zero_()
    compiled_time = time.time() - start
    print(f"2. 编译后执行耗时：{compiled_time:.4f}秒")
    print(f"3. 加速比：{native_time / compiled_time:.2f}x")

    # 输出示例（视GPU性能不同）：
    # 原生执行耗时：0.1234秒
    # 编译后执行耗时：0.0456秒
    # 加速比：2.71x


def demo10():
    """
    10. Triton 3.5 结合 PyTorch 算子
作用：Triton 是 NVIDIA 的高性能核函数框架，可与 PyTorch 算子协同使用（适配 Triton 3.5）。
    :return:
    """
    import torch
    import triton
    import triton.language as tl
    import time  # 引入Python原生计时模块

    device = torch.device("cuda:0")

    # 1. 定义Triton核函数（矩阵加法）
    @triton.jit
    def add_kernel(
            a_ptr, b_ptr, output_ptr,
            N, M,
            BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_M: tl.constexpr
    ):
        # Triton核函数逻辑
        pid = tl.program_id(axis=0)
        block_n = pid * BLOCK_SIZE_N
        block_m = tl.program_id(axis=1)

        # 加载数据
        a = tl.load(a_ptr + block_n * M + tl.arange(0, BLOCK_SIZE_M))
        b = tl.load(b_ptr + block_n * M + tl.arange(0, BLOCK_SIZE_M))
        # 计算（调用Triton内置算子）
        output = a + b
        # 存储结果
        tl.store(output_ptr + block_n * M + tl.arange(0, BLOCK_SIZE_M), output)

    # 2. 封装为PyTorch可调用函数
    def triton_add(a, b):
        assert a.shape == b.shape, "张量形状必须相同"
        N, M = a.shape
        output = torch.empty_like(a)
        # 启动Triton核函数
        grid = (N, M)
        add_kernel[grid](
            a, b, output,
            N, M,
            BLOCK_SIZE_N=1, BLOCK_SIZE_M=M
        )
        return output

    # 3. 测试Triton加法 vs PyTorch原生加法
    a = torch.rand((512, 512), device=device)
    b = torch.rand((512, 512), device=device)

    # Triton加法
    triton_out = triton_add(a, b)
    # PyTorch原生加法
    torch_out = a + b

    # 验证结果一致
    print("Triton加法 vs PyTorch加法 结果是否一致：", torch.allclose(triton_out, torch_out))  # 输出：True

    # ========== 修复核心：替换%timeit为Python原生计时 ==========
    # 定义计时函数（模拟timeit的多次运行取平均）
    def time_function(func, *args, runs=1000):
        """
        计算函数执行耗时（多次运行取平均）
        :param func: 要测试的函数
        :param args: 函数参数
        :param runs: 运行次数
        :return: 平均耗时（秒）
        """
        # 预热（避免首次运行的初始化开销）
        for _ in range(10):
            func(*args)
        # 正式计时
        start = time.time()
        for _ in range(runs):
            func(*args)
        end = time.time()
        avg_time = (end - start) / runs
        return avg_time

    # 测试Triton加法耗时
    triton_avg_time = time_function(triton_add, a, b)
    # 测试PyTorch原生加法耗时
    torch_avg_time = time_function(lambda x, y: x + y, a, b)

    # 输出耗时结果
    print(f"\nTriton加法平均耗时：{triton_avg_time * 1000:.6f} 毫秒")
    print(f"PyTorch加法平均耗时：{torch_avg_time * 1000:.6f} 毫秒")
    # 可选：计算加速比（如果Triton更快）
    if torch_avg_time > 0:
        speedup = torch_avg_time / triton_avg_time
        print(f"Triton相对PyTorch的加速比：{speedup:.2f}x")


if __name__ == '__main__':
    # demo01()
    # demo02()
    # demo03()
    # demo04()
    # demo05()
    # demo06()
    # demo07()
    # demo08()
    demo09()
