### 1 安装依赖
conda create -n torch_demo python=3.12 -y
先手动安装下面两个依赖，这个两个依赖容易出问题
pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
pip install flash_attn-2.8.1+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl # github官网下载
pip install -r requirements.txt
### 主要内容
#### 1 torch 官网相关demo 01 02 03 目录
https://docs.pytorch.ac.cn/tutorials/
https://docs.pytorch.ac.cn/tutorials/beginner/introyt/tensors_deeper_tutorial.html#creating-tensors
https://docs.pytorch.ac.cn/tutorials/recipes/regional_aot.html
https://docs.pytorch.ac.cn/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
https://docs.pytorch.ac.cn/tutorials/recipes/torch_logs.html
#### 2 CUDAGraph
https://docs.pytorch.ac.cn/tutorials/recipes/regional_aot.html
#### 3 triton
* 1 Triton 基础：编写简单加法Kernel
* 2 Triton 自动向量化：动态块大小 + 向量化运算
* 3 Triton 共享内存读写
* 4 Triton 动态形状：适配任意尺寸的ReLU激活
* 5 Triton 矩阵乘法：优化版MatMul
* 6 Triton 算子融合：ReLU + 加法 + 缩放
* 7 Triton 内核与 PyTorch 张量无缝交互
* 8 Triton 调试与错误处理
* 11 Softmax 计算
* 12 Triton & 原生 PyTorch 实现 Scaled Dot-Product Attention 

#### 4 torch相关算子

* 1 张量创建算子
* 2 张量索引与切片算子
* 3 算术运算算子
* 4 矩阵运算算子
* 5 激活函数算子，覆盖 ReLU、Sigmoid、Tanh、GELU、Softmax 等
* 6 归约（聚合）算子
* 7 维度操作算子
* 8 梯度计算算子（PyTorch 自动微分核心）
* 9 torch.compile 加速算子
* 10 Triton
* 11 推理模式（inference_mode）与 no_grad
* 12 KV Cache 算子（大模型推理核心）
* 13 量化推理算子（INT8/FP8，低显存高吞吐）
* 14 融合算子（Op Fusion），手动融合（自定义融合算子）
* 15 SDPA（Scaled Dot-Product Attention），FlashAttention

#### 5 自定义算子
https://zhuanlan.zhihu.com/p/1892966682634473987
https://github.com/xlite-dev/LeetCUDA/blob/main/kernels/openai-triton/merge-attn-states/README.md
#### 6 Attention
mla mha flash_attention dsa
#### 7 mooncake
wsl环境模拟demo
#### 8 pytorch vista
https://github.com/CalvinXKY/InfraTech/blob/main/pytorch_vista/pytorch_vista_deepseekV3.ipynb