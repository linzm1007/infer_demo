"""
CUDA Graphs 错误处理：捕获/重放中的异常处理
知识点：
1. 捕获时：避免CPU操作、张量形状不匹配
2. 重放时：检查张量内存地址是否变化、设备是否一致
"""
import torch
import torch.cuda as cuda

# 前置检查
assert torch.cuda.is_available(), "需要CUDA环境运行"
device = torch.device("cuda:0")


# ====================== 场景1：捕获时包含CPU操作（禁止） ======================
def bad_func1():
    a = torch.randn(100, 100, device=device)
    b = a.cpu()  # CPU操作：CUDA Graph仅能捕获Device端操作，CPU操作会导致捕获失败
    c = b.cuda()


try:
    graph1 = cuda.CUDAGraph()
    with cuda.graph(graph1):
        bad_func1()
except Exception as e:
    # 简化错误信息，聚焦核心原因
    err_msg = str(e).split("\n")[0] if "\n" in str(e) else str(e)
    print(f"✅ 场景1 - 捕获CPU操作异常：{type(e).__name__}: {err_msg}")

# ====================== 场景2：重放时张量内存地址变化（形状/设备变化） ======================
# 步骤1：捕获前创建固定内存地址的占位符（规范做法）
a_placeholder = torch.empty(100, 100, device=device)


def good_func2():
    return a_placeholder + a_placeholder  # 使用外部占位符


# 正确捕获图
graph2 = cuda.CUDAGraph()
with cuda.graph(graph2):
    good_func2()

# 错误操作：修改张量内存地址（重新赋值=新张量，内存地址不同）
a_placeholder = torch.empty(200, 200, device=device)  # 形状变化→内存地址变化
try:
    graph2.replay()
except Exception as e:
    err_msg = str(e).split("\n")[0] if "\n" in str(e) else str(e)
    print(f"✅ 场景2 - 张量形状变化异常：{type(e).__name__}: {err_msg}")

# ====================== 场景3：重放时张量设备不一致（新增关键场景） ======================
# 重新创建正确的占位符和Graph
a_device = torch.empty(100, 100, device=device)
graph3 = cuda.CUDAGraph()
with cuda.graph(graph3):
    a_device + a_device

# 错误操作：将张量移到CPU（设备不一致）
a_device = a_device.cpu()
try:
    graph3.replay()
except Exception as e:
    err_msg = str(e).split("\n")[0] if "\n" in str(e) else str(e)
    print(f"✅ 场景3 - 张量设备不一致异常：{type(e).__name__}: {err_msg}")


# ====================== 正确的安全捕获/重放工具函数 ======================
def safe_capture_graph(func, *args, **kwargs):
    """
    安全捕获CUDA Graph，包含完整异常处理
    Args:
        func: 要捕获的函数（仅包含Device端操作，使用外部占位符）
        *args/kwargs: 函数参数
    Returns:
        tuple: (graph实例/None, 错误信息/None)
    """
    try:
        # 1. 预热：确保函数能正常执行
        func(*args, **kwargs)
        # 2. 创建空Graph实例
        graph = cuda.CUDAGraph()
        # 3. 上下文管理器捕获（核心：正确的捕获方式）
        with cuda.graph(graph):
            func(*args, **kwargs)
        return graph, None
    except Exception as e:
        err_type = type(e).__name__
        err_detail = str(e)[:150]  # 截断过长的错误信息
        return None, f"捕获失败 [{err_type}]: {err_detail}"


def safe_replay_graph(graph, check_tensor=None):
    """
    安全重放CUDA Graph，包含前置检查
    Args:
        graph: 已捕获的Graph实例
        check_tensor: 要检查的占位符张量（验证内存/设备）
    Returns:
        tuple: (是否成功, 错误信息/None)
    """
    # 前置检查1：Graph是否有效
    if graph is None:
        return False, "重放失败：Graph实例为空（未成功捕获）"

    # 前置检查2：张量设备是否一致（可选）
    if check_tensor is not None:
        if check_tensor.device != device:
            return False, f"重放失败：张量设备不一致（当前{check_tensor.device}，期望{device}）"

    try:
        graph.replay()
        return True, None
    except Exception as e:
        err_type = type(e).__name__
        err_detail = str(e)[:150]
        return False, f"重放失败 [{err_type}]: {err_detail}"


# ====================== 测试安全捕获/重放 ======================
# 步骤1：创建规范的占位符（捕获前创建，固定内存/设备）
safe_a = torch.empty(100, 100, device=device)
safe_b = torch.empty(100, 100, device=device)


# 步骤2：定义正确的捕获函数（仅Device操作，使用外部占位符）
def correct_func():
    safe_a.copy_(torch.ones_like(safe_a))
    safe_b.copy_(torch.ones_like(safe_b))
    return safe_a + safe_b


# 测试1：安全捕获
graph_safe, capture_err = safe_capture_graph(correct_func)
if capture_err:
    print(f"❌ {capture_err}")
else:
    # 测试2：安全重放（带张量检查）
    replay_ok, replay_err = safe_replay_graph(graph_safe, check_tensor=safe_a)
    if replay_ok:
        print("✅ 场景4 - 安全捕获+重放成功")
    else:
        print(f"❌ {replay_err}")

# 测试3：修改张量后重放（验证重放检查）
safe_a = safe_a.cpu()  # 故意移到CPU
replay_ok, replay_err = safe_replay_graph(graph_safe, check_tensor=safe_a)
print(f"✅ 场景5 - 重放前检查异常：{replay_err}")
