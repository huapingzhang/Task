# Hidden-state sanitization PR 待办

目标是减少长序列 drafter 训练中 sanitizer 的临时显存。Ascend A3 的 64K BF16 微基准记录了约 80% 的 sanitizer 临时显存降幅。[补丁](patches/hidden-state-sanitization.patch) · [PR 草稿](pr.md)

## 1. 确认真实训练 A/B 命中优化分支

- [ ] 先查现有 Qwen3-8B DSpark 20 步 A/B 的日志或 profiler。记录实际进入 sanitizer 的张量名称、shape、dtype、展平后的特征宽度，以及 clipping 是否启用。用记录确认至少一次分支命中，有完整日志时汇总命中次数和总调用次数。
- [ ] 逐次调用按同一条件判断。Clipping 已启用，dtype 为 BF16/FP16，元素数严格大于 `8,388,608`，展平特征宽度至少为 `4096`。以宽度 `24,576` 为例，同一次调用至少需要 `342` 个 token 行，其中行数为 `batch × sequence`。
- [ ] 如果现有日志足以确认命中，把证据补进 PR 草稿。如果日志缺失或原运行未命中，就用符合条件的长序列 batch 回放。保持旧版和新版的输入、配置及随机种子一致，比较 loss、监督 token 数和权重，同时记录 sanitizer 与训练整步的峰值显存。
- [ ] 优先复用现有 Qwen3-8B 回放。若它无法覆盖目标长序列形状，再考虑 GLM-5.3 captured-feature 回放。

## 2. 补 CUDA 对照和阈值依据

- [ ] 这段代码对符合条件的 CUDA 和 NPU 张量启用同一分支。用同一 CUDA 环境对比上游基线和补丁，在 BF16/FP16 上测元素数门槛两侧、宽度门槛两侧，以及一个真实长序列训练形状。
- [ ] 记录 GPU 型号、PyTorch/CUDA 版本、shape、layout、预热与同步方法、p50 延迟和 sanitizer 额外峰值显存。根据结果说明两个门槛的选择依据。若 CUDA 出现可复现的回退，再决定是否调整条件或限制启用范围。

## 3. 修正裁剪梯度回归测试

- [ ] 将大张量梯度测试中的 `±10000.5` 替换成各 dtype 可表示的真实越界值。用 `torch.nextafter` 从 `10000` 在目标 dtype 中的表示向正无穷取相邻值，再取其负值覆盖另一侧。
- [ ] 显式断言正负越界位置的梯度为零，并保留正常值的梯度检查、与旧实现的精确对照及 bad-row mask 对照。
- [ ] 将“NaN 位模式不变”的草稿表述改成测试实际验证的范围，或增加存储位模式对照。`equal_nan=True` 只能确认 NaN 位置一致。

## 4. 更新 PR 草稿

- [ ] 标题使用 `[trainer] perf: reduce peak temporary memory in hidden-state sanitization`。摘要写清 Ascend 数据是 sanitizer 峰值，把真实训练的整步显存和耗时实测列出来。
- [ ] 补齐可复现的基准和测试命令、测试结果、重复工作检查及 AI 协助声明。发起上游 PR 前，由提交者复核改动并运行相关测试。
