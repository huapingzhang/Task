# 已拼接 hidden states 直接投影的开源参考

## DeepSpec 的 DSpark 训练

DeepSpec 提供最接近 SpeCo 任务的参考。缓存生成先从若干目标层收集特征，再沿最后一维拼接。训练入口读取 batch 的 `target_hidden_states` 后直接传给草稿模型。Qwen3 和 Gemma4 的 DSpark backbone 都对这一张量做线性投影和归一化。 [缓存生成](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/scripts/data/prepare_target_cache.py#L122-L132) · [DSpark 训练入口](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/trainer/dspark_trainer.py#L24-L31) · [Qwen3 投影](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/qwen3/modeling.py#L361-L374) · [Gemma4 投影](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/gemma4/modeling.py#L419-L431)

可借鉴的是 **从训练 batch 到投影都沿用已拼接 Tensor**。在 SpeCo 中，复用 `batch["hidden_states"]` 即可走这条路径。数据侧仍按原契约提供层顺序，投影侧检查 `fc.in_features`，模型继续用已有 Linear 与 RMSNorm。

## SGLang 和 vLLM 的 DFlash 推理

SGLang 的 `project_target_hidden` 接收预先拼接的目标层特征，校验最后一维，再送入 `fc` 和归一化。vLLM 的 `combine_hidden_states` 同样接收单个张量，校验拼接宽度并按投影权重 dtype 转换。两者可作为**输入校验和接口设计**的参考。 [SGLang 投影](https://github.com/sgl-project/sglang/blob/0a5c2c25a50e821e37a163a50e835006c84fdd08/python/sglang/srt/models/dflash.py#L1374-L1400) · [vLLM 投影](https://github.com/vllm-project/vllm/blob/2dab11399a5f302f93101fc696284640974564d0/vllm/model_executor/models/qwen3_dflash.py#L982-L1003)

SpeCo 的训练输入需保留 `[B, S, F]`，并通过训练 wrapper 调用。在 NPU 上用投影前后的 profiler trace 判断并行线性层或布局转换是否额外分配整块张量。

## TorchSpec 中需要逐层处理的情形

TorchSpec 的 DFlash trainer 在前向前把 concat 张量拆成逐层列表。模型随后可以先对各层执行独立归一化，再把结果拼起来投影。独立的逐层运算具有计算语义。SpeCo 常规 DSpark 路径的对应位置只有按原顺序拆拼，可以直接复用输入张量。 [TorchSpec 训练拆分](https://github.com/lightseekorg/TorchSpec/blob/f4ec25db16a660b162aa9a659a1931075a1cbf9b/torchspec/training/dflash_trainer.py#L265-L273) · [TorchSpec 投影与逐层归一化](https://github.com/lightseekorg/TorchSpec/blob/f4ec25db16a660b162aa9a659a1931075a1cbf9b/torchspec/models/draft/dflash.py#L417-L433)

## 复用检查

1. 从当前 batch 确认辅助层数量、层顺序、Tensor shape 及 dtype。若缓存带独立的最后一层 hidden state，保留它原有的 target loss 路径。
2. 用同一输入分别跑当前逐层列表入口和新 Tensor 入口。用相同参数及上游梯度比较输出与梯度，区分 dtype 转换和布局整理的分配。
3. Ascend 端用 `[1, 8192, F]`、`[1, 32768, F]` 做清晰的 A/B。保留 trace 里对应 `aten::cat`、layout copy 和 projection 的记录。端到端报告还应给出 train step 的显存、耗时与有效监督 token 数。

引用范围以现存源代码为准。DeepSpec 证明这一输入接口用于开源 DSpark 训练，SGLang 和 vLLM 提供推理实现旁证。专门删除 `split → cat` 的独立优化 PR 和对应 Ascend 量化结果仍待公开证据，SpeCo 的性能结论使用自身 A/B 数据。
