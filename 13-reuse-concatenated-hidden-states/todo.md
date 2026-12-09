# DSpark 上下文投影 PR 待办

**提交前需要补齐测试断言、测试命令和性能复现材料。只有现有记录不足以复现主结果时，才补跑一组 Ascend 实验。**

## 提交前

- [ ] 只提交 `patches/0001-perf-dspark-reuse-concatenated-context-features.patch`。将 `0002` 留作采样工具。
- [ ] 在 Tensor／列表等价性测试里，保存列表路径的 `fc.weight.grad` 和 `hidden_norm.weight.grad`，再与 Tensor 路径精确比较。让现有 DSV4 训练测试用拼接 Tensor 经过 `compute_loss` 和反传。
- [ ] 在最新上游 `main` 上重新应用补丁，亲自跑下面的相关测试，并将实际命令和结果写进 PR。
- [ ] 在 `pr.md` 中标明 `2,560.0 → 28.3 MiB` 是 32K 投影前向的额外峰值，同时注明现有 Qwen3-8B A/B 的整步峰值两组均为 `26,539.7 MiB`。区分 BF16 单次 `cat` 的理论分配量（1.25 GiB）与实测的投影阶段峰值差。
- [ ] 附上 Ascend benchmark 脚本或命令、基线 commit、设备及软件版本、batch 与输入形状、输入和权重 dtype、预热和同步设置、额外峰值的采样口径，以及 A/B 原始日志或 profiler 摘要。先查现有记录。
- [ ] 提交前复查上游开放 PR，并写明本改动与 [#173](https://github.com/verl-project/verl-SpeCo/issues/173) 和 [#162](https://github.com/verl-project/verl-SpeCo/pull/162) 的区别。保留 AI 协助披露，由提交者审阅变更并确认测试结果。 [贡献指南](https://github.com/verl-project/verl-SpeCo/blob/main/AGENTS.md)

## 何时需要重跑实验

- **已有脚本和原始记录足以复现 32K 主结果**。直接引用现有数据，CPU 测试按更新后的补丁复跑。
- **脚本、参数或原始记录不足，或投影实现发生变化**。在同一张 Ascend 卡上补做一组投影前向 A/B。固定 batch 1、32,768 token、宽度 20,480、连续 BF16 输入，保持两组的权重 dtype、预热、迭代次数和同步方式一致。记录 p50、额外分配峰值及 `ConcatD`／`aclnnCat` 次数，用新结果更新 PR。
- **双卡 FSDP2、8K 和真实 GLM-5.3 特征回放**。现有双卡和 8K 结果可直接引用。真实 GLM-5.3 回放留待后续，除非 reviewer 明确要求或 PR 要主张该生产路径的整步收益。

## 已验证

主补丁可干净应用到上游 `d40bfdc`。本次 CPU 复核为 **279 通过、2 项硬件测试跳过**。独立验证确认 CPU profiler 中 `aten::cat` 消失，投影层和归一化层参数梯度精确一致，DSV4 的 `compute_loss` 可完成反传。Ascend 性能和双卡 FSDP2 数据来自现有草稿。

```bash
python -m pytest -q -rs \
  tests/integration/test_dspark_trainer_backend.py \
  tests/integration/test_dsv4_dspark_trainer_backend.py \
  tests/integration/test_dflash2_backend_contract.py \
  tests/integration/test_domino_backend_contract.py \
  tests/integration/test_specopd_forward.py \
  tests/unit/test_dspark_hidden_layout.py \
  tests/unit/test_dflash_flex_attention.py
```
