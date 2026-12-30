# XL · NVFP4 混合精度与显存验收

[首页](../README.md) · [配置](../configs/xl.json) · [架构](architecture.md) · [研发计划](roadmap.md)

目标平台为单张 RTX 5090 32GB 训练、RTX 5060 Ti 16GB 推理。以下为设计约束和复现实验的方法，尚无硬件跑分。

## 训练精度

主干从第一个优化步骤就使用 NVFP4 混合精度。保留高精度主权重以累计更新，保存训练检查点和导出部署权重分别处理。

| 运算 | 目标精度 |
| --- | --- |
| 双流 QKV、输出投影、SwiGLU 线性层 | 支持的前向及反向 GEMM 使用 NVFP4 分块量化 |
| 全局注意力 | BF16 融合 SDPA，保留整段双向可见性 |
| RMSNorm、RoPE、残差、解码器 | BF16，敏感归约使用 FP32 |
| BCE、Dice、AdamW 状态与主权重 | FP32 |

两款 GPU 的[计算能力均为 12.0](https://developer.nvidia.com/cuda/gpus)。[Transformer Engine 支持矩阵](https://docs.nvidia.com/deeplearning/transformer-engine/support_matrix.html)将 SM 12.x 列为部分支持。按该矩阵关闭随机 Hadamard 变换及随机舍入。[NVFP4 专题页](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html)的训练设备列表更窄，实际支持范围须在选定版本上核验。

```python
from transformer_engine.common.recipe import NVFP4BlockScaling

recipe = NVFP4BlockScaling(
    disable_rht=True,
    disable_stochastic_rounding=True,
)
```

这是精度配置片段。实现时需使用支持该配方的线性层并在训练上下文中显式启用。检查前向、输入梯度及权重梯度的实际内核，分别记录回退路径。若有对齐要求，只在投影阶段临时补行并于投影后裁回，避免额外 Token 改变全局 softmax。

## 显存预算

- **训练**　按 1.13B 参数、BF16 权重与梯度各 2 字节、FP32 主权重 4 字节和两个 FP32 AdamW 状态共 8 字节，每参数 16 字节，约 16.84 GiB。额外一份全量 4 位数据约 0.53 GiB。量化尺度、转置副本、激活、编码器和工作区另计。冻结编码器可离线缓存，缓存必须与 RGB 旁路和标注使用同一组时空变换。
- **推理**　对 batch=1、81 帧 720p，早期粗估 6～10 GB，置信度低。假设轻量文本编码器、融合注意力、空间解码分批且不常驻完整高精度副本。部署验收上限为 15 GiB。GB 按十进制，GiB 按 2 的 30 次方字节计算。
- **关键风险**　仅一份显式 BF16 注意力分数矩阵就约 14.09 GiB。必须先确认实际后端没有退回显式全矩阵实现。融合计算仍有二次方的计算量。分批解码只能切分独立的空间解码步骤，不能拆开主干的时空联合注意力。

## 目标卡验证流程

1. 固定配置、输入、随机种子和软件版本。在 5090 上用小张量测试线性层前向、反向和 AdamW 更新，记录非有限梯度和更新范数。用相同初始化的 BF16 路径做短程质量对照。
2. 从 17 帧开始逐档放大。用 profiler 检查 NVFP4 GEMM 和融合注意力内核，记录实际 padding、训练步耗时和峰值。不能仅凭配置字段判断低精度已生效。
3. 5060 Ti 上单独记录冷启动与稳态。完整路径包含文本编码、VAE、主干、RGB 旁路、解码、掩码回映与导出。先预热 3 次，再测 10 次。每次计时前后同步 GPU，重置峰值统计并记录 allocated、reserved 和进程显存。分阶段峰值不可直接相加。
4. 对照相同视频下的文本切换、缺席误检、边界 F1 和 mIoU。报告低精度带来的变化以及延迟中位数。若未通过，记录失败形状及后端，保留实测数据。

| 设备 | 测试项 | 实测峰值 | 结果 |
| --- | --- | --- | --- |
| RTX 5090 32GB | 单步训练含参数更新 | 待测 | 待验证 |
| RTX 5060 Ti 16GB | 81 帧 720p 端到端推理 | 待测 | 待验证 |
