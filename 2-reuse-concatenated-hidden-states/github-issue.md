# Draft Issue for verl-SpeCo

## English

### Title

Reuse concatenated hidden states for DSpark context projection

### Problem

The DSpark training batch already contains the selected target layers as a single tensor shaped `[batch, context_tokens, feature_width]`. `DSparkTrainerBackend.compute_loss` splits that tensor by layer, and `DFlashDraftModel.extract_context_feature` concatenates the same views in the same order before the linear projection. The concatenation allocates a new tensor whose size grows with context length and the number of target layers. The GLM-5.3 standalone DSpark recipe on Ascend uses this training path. [DSpark training entry](https://github.com/verl-project/verl-SpeCo/blob/bad93cf865255f8f8f34ae6bf869cf46d2ae64c1/verl_speco/backends/dspark_trainer_backend.py#L2312-L2316) · [DFlash context projector](https://github.com/verl-project/verl-SpeCo/blob/bad93cf865255f8f8f34ae6bf869cf46d2ae64c1/verl_speco/models/dflash/modeling_dflash.py#L356-L364)

### Proposal

Allow the shared context projector to accept an already concatenated tensor alongside the existing list of layer tensors. Pass the batch tensor through the normal DSpark training forward call, preserving the existing dtype conversion, linear projection, and normalization. Validate the feature width against the projection's input width. Retain the list path for callers with separately collected layers, and cover DSV4-DSpark in regression tests because it inherits the DSpark training entry.

DeepSpec's DSpark trainer provides a training-side precedent. It passes the concatenated batch tensor directly to the draft model, which projects and normalizes it. [DeepSpec trainer](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/trainer/dspark_trainer.py#L24-L31) · [DeepSpec context projection](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/qwen3/modeling.py#L361-L374)

### Expected impact and validation

For a contiguous BF16 input with batch size 1 and feature width 20,480, the extra concatenation buffer is 320 MiB at 8,192 tokens and 1.25 GiB at 32,768 tokens. These are allocation sizes. Whole-step NPU peak memory and latency require measurement.

An isolated CPU prototype using SpeCo's projection helper and RMSNorm matched outputs, input gradients, and projection and normalization parameter gradients for BF16 features with BF16 and FP32 projection weights. On `[1, 256, 20480]`, the profiler reported a 10 MiB `aten::cat` allocation in the current path and no `aten::cat` allocation in the direct path.

- Verify the tensor and list paths, invalid widths, mixed dtypes, and non-contiguous inputs.
- On Ascend, replay identical 8K and 32K saved-feature batches. Inspect the context projection trace for the full-feature concatenation or an equivalent copy and report its time and memory separately from the whole-step results. Compare supervision counts, loss, and optimizer progress.

### Related work

The first change targets DSpark's context projection input. The adjacent work covers NPU attention and backbone operator fusion, vocabulary loss, online window sampling, and sequence parallelism. The shared projector may also be useful for the DFlash family after its training entry points are covered. [#173](https://github.com/verl-project/verl-SpeCo/issues/173) · [#174](https://github.com/verl-project/verl-SpeCo/pull/174) · [#183](https://github.com/verl-project/verl-SpeCo/pull/183) · [#185](https://github.com/verl-project/verl-SpeCo/issues/185)

## 中文审阅稿

### 标题

在 DSpark 上下文投影中复用已拼接的 hidden states

### 问题

DSpark 训练 batch 已经把目标模型各辅助层特征拼成 `[batch, context_tokens, feature_width]`。训练后端按层拆分，模型投影前又按照原顺序把同一块数据拼回去。重复拼接分配的缓冲区会随上下文长度和特征宽度增大。GLM-5.3 在 Ascend 上独立训练 DSpark 时会经过这段代码。 [DSpark 训练入口](https://github.com/verl-project/verl-SpeCo/blob/bad93cf865255f8f8f34ae6bf869cf46d2ae64c1/verl_speco/backends/dspark_trainer_backend.py#L2312-L2316) · [公共投影](https://github.com/verl-project/verl-SpeCo/blob/bad93cf865255f8f8f34ae6bf869cf46d2ae64c1/verl_speco/models/dflash/modeling_dflash.py#L356-L364)

### 方案

公共投影同时支持已经拼好的张量和现有逐层张量列表。DSpark 的常规训练入口直接向模型传入 batch 张量，校验特征宽度后复用原来的 dtype 转换、线性投影和归一化。保留逐层列表入口，并针对继承该训练路径的 DSV4-DSpark 加入回归覆盖。DeepSpec 的 DSpark 训练已经采用直接投影拼接张量的做法。 [DeepSpec 训练入口](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/trainer/dspark_trainer.py#L24-L31) · [DeepSpec 模型投影](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/qwen3/modeling.py#L361-L374)

### 收益和验收

按 BF16、batch size 1、特征宽度 20,480 估算，8K 可以消除一次 320 MiB 分配，32K 可以消除一次 1.25 GiB 分配。CPU 原型用 BF16 输入和两种投影权重 dtype 验证，输出、输入梯度以及线性层和归一化参数梯度精确一致。昇腾验收使用同一批 8K 和 32K 特征进行 A/B，确认投影前的整张量拼接或等价拷贝消失，并分别报告投影阶段与整步的显存和耗时。训练侧比较监督 token 数、loss 和 optimizer step。

首个改动聚焦 DSpark 常规训练入口。相关讨论分别覆盖昇腾 backbone 算子融合、词表 loss、在线窗口和序列并行。 [#173](https://github.com/verl-project/verl-SpeCo/issues/173) · [#174](https://github.com/verl-project/verl-SpeCo/pull/174) · [#183](https://github.com/verl-project/verl-SpeCo/pull/183) · [#185](https://github.com/verl-project/verl-SpeCo/issues/185)
