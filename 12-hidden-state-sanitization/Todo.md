# Hidden-state sanitization PR 待办

目标是减少长序列 drafter 训练中 sanitizer 的临时显存。Ascend A3 的 64K BF16 微基准记录了约 80% 的 sanitizer 临时显存降幅。[补丁](patches/hidden-state-sanitization.patch) · [PR 草稿](pr.md)

## 1. 确认真实训练 A/B 命中优化分支

- [x] 扫描完整 198 个 Qwen3-8B DSpark saved-feature 样本：`157` 个 `hidden_states` 超过 8M 元素门槛。
- [x] 在物理 NPU 14 完成 20 步真实回放并逐次记录 Shape、Dtype、宽度和 Clip；`hidden_states` 命中 `16/20`，`target_last_hidden_states` 命中 `1/20`。
- [x] 首个命中调用为 `(1, 496, 20480)`、BF16、`10,158,080` 元素、宽度 `20,480`，同时满足两个门槛。
- [x] 证据已补入 PR，并保存于 [evidence/branch-hit.md](evidence/branch-hit.md)。

## 2. 修正裁剪梯度回归测试

- [x] 大张量梯度测试改用 `torch.nextafter` 生成 BF16/FP16 均可表示的严格越界值；`±10000.5` 已被证实分别舍入为 `9984.0` 或 `10000.0`，无法测试裁剪。
- [x] 显式断言正负越界位置梯度为零，并保留正常值梯度、旧实现精确对照和 bad-row mask 对照。
- [x] 新增 BF16/FP16 NaN 存储位模式测试，直接比较 `uint16` 视图，不再依赖 `equal_nan=True`。
- [x] 在物理 NPU 6/7 复验大张量优化分支、FP32 fallback、精确值/mask 和调用方输入不变；复验记录见 [evidence/current-revalidation.md](evidence/current-revalidation.md)。

## 3. 更新 PR 草稿

- [x] PR 明确 Ascend 数据是 sanitizer 峰值；真实训练整步耗时列出，整步内存与端到端加速不作为收益声明。
- [x] 使用规定标题，补齐分支命中、测试命令、回归结果、重复工作检查及 AI 协助声明。
- [ ] 发起上游 PR 前，由人类提交者逐行复核并重跑相关测试。
