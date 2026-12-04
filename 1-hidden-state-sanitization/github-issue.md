# GitHub Issue draft

## English

### Title

Reduce temporary memory in hidden-state sanitization for long-sequence drafter training

### Problem

With hidden-state clipping enabled, `DrafterBaseTrainer._sanitize_sequence_tensor` casts an entire feature tensor to FP32 and materializes its absolute values to find out-of-range token rows. It then allocates another feature-sized buffer to clamp the sanitized values. Temporary allocations grow with sequence length and feature width. GLM-5.3 DSpark standalone training on Ascend uses this shared drafter preprocessing path.

### Proposed change

Use `torch.aminmax` along the feature dimension in the input dtype, cast the per-row extrema to FP32 for the existing threshold comparisons, and clamp the new buffer produced by `torch.nan_to_num` in place. This removes the explicit full-size FP32 cast and absolute-value allocations and avoids a second output allocation for clipping. The NaN and infinity handling, clipping threshold, invalid-row masks, and source tensors retain their existing behavior. No new configuration is needed.

The patch applies independently to the current base revision. The related proposals cover hidden-state capture and prefetch, online DSpark window sampling, vocabulary loss, and sequence parallelism. [#157](https://github.com/verl-project/verl-SpeCo/pull/157) · [#183](https://github.com/verl-project/verl-SpeCo/pull/183) · [#174](https://github.com/verl-project/verl-SpeCo/pull/174) · [#185](https://github.com/verl-project/verl-SpeCo/issues/185)

### Initial evidence

A CPU microbenchmark ran one timed call after warm-up with a contiguous BF16 tensor of shape `[1, sequence_length, 20480]`, clipping at `1e4`, using the same input in separate baseline and patched processes.

| Sequence length | Baseline peak process RSS | Patched peak process RSS | Baseline time | Patched time |
| --- | ---: | ---: | ---: | ---: |
| 8,192 | 2.12 GiB | 1.34 GiB | 0.99 s | 0.64 s |
| 32,768 | 7.74 GiB | 4.62 GiB | 3.99 s | 2.54 s |

These are CPU process results for the sanitizer. Ascend device-memory use and training-step performance remain to be measured.

The patch applies cleanly to `bad93cf865255f8f8f34ae6bf869cf46d2ae64c1`. Running `python -m pytest -q -ra --disable-warnings tests/unit/test_step_overhead.py tests/unit/test_standalone_final_norm.py tests/unit/test_standalone_batch_prepare.py` on the isolated patched checkout gave 329 passes and 4 accelerator-dependent skips, including the two Ascend cases.

### Ascend acceptance criteria

- On the target PyTorch, torch_npu, and CANN versions, compare BF16 outputs and invalid-row masks exactly against the existing algorithm. Cover contiguous and strided layouts, clipping enabled and disabled, and NaN, positive and negative infinity, and threshold boundaries.
- Compare peak NPU allocated memory and synchronized sanitizer latency for 8K and 32K tokens at the captured feature width. Check profiler traces for host fallback or an unexpected full-size copy.
- Replay the same saved GLM-5.3 features with DSpark on the baseline and patched revisions. Compare supervision masks and counts, loss, optimizer progress, peak device allocation, and step latency. Record the first failing phase if a long run hits OOM.

## 中文审阅稿

### 标题

降低长序列草稿模型训练中 hidden-state 清洗的临时显存占用

### 当前问题

开启裁剪时，`DrafterBaseTrainer._sanitize_sequence_tensor` 会把整块 hidden-state 转成 FP32，再生成一份绝对值张量来筛出越界 token 行。随后裁剪还会分配一份与特征同尺寸的输出。序列越长、拼接的特征越宽，模型前向之前的这部分临时分配就越大。GLM-5.3 DSpark 在昇腾上的独立训练也走这段公共逻辑。

### 修改方案

在输入 dtype 中对每个 token 行执行 `torch.aminmax`，只把行最小值和最大值转成 FP32 进行阈值比较。直接在 `torch.nan_to_num` 生成的新缓冲区上原地裁剪。这样可以去掉两块整张量级的 FP32 中间缓冲和一次裁剪输出分配，保留原有的 NaN / Inf 处理、裁剪阈值、异常行掩码和调用方持有的原始张量。无需增加配置项。

补丁可在当前基线上独立应用。相关工作分别覆盖特征抓取和预取、在线 DSpark 窗口采样、词表损失以及序列并行。 [#157](https://github.com/verl-project/verl-SpeCo/pull/157) · [#183](https://github.com/verl-project/verl-SpeCo/pull/183) · [#174](https://github.com/verl-project/verl-SpeCo/pull/174) · [#185](https://github.com/verl-project/verl-SpeCo/issues/185)

### 初步数据

CPU 微基准使用连续 BF16 输入 `[1, 序列长度, 20480]`，阈值为 `1e4`。基线和补丁分别在独立进程中预热后计时一次。

| 序列长度 | 基线进程 RSS 峰值 | 补丁进程 RSS 峰值 | 基线耗时 | 补丁耗时 |
| --- | ---: | ---: | ---: | ---: |
| 8,192 | 2.12 GiB | 1.34 GiB | 0.99 s | 0.64 s |
| 32,768 | 7.74 GiB | 4.62 GiB | 3.99 s | 2.54 s |

表中数据只反映 CPU 清洗阶段。昇腾显存和训练 step 收益待实测。补丁已在 `bad93cf` 的独立检出验证，CPU 环境回归共 329 项通过、4 项因缺少设备而跳过，其中包含 2 项 NPU 用例。

### 昇腾验收

- 在目标 PyTorch、torch_npu 和 CANN 版本上，对比 BF16 清洗输出和异常行 mask，要求与原实现精确一致。覆盖连续和非连续布局、开启和关闭裁剪、NaN、正负 Inf 及阈值边界。
- 用实际捕获的特征宽度测量 8K 和 32K 输入的 NPU 清洗峰值显存和同步耗时，通过 profiler 检查是否回退到 CPU 或产生意外的整张量拷贝。
- 在两边回放相同的 GLM-5.3 hidden states 训练 DSpark，比较监督 mask 和 token 数、loss、优化器进度、训练显存峰值以及 step 耗时。出现 OOM 时记录最先失败的阶段。
