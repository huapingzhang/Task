# DSpark 上下文投影 PR 待办

**提交前需要补齐测试断言、测试命令和性能复现材料。只有现有记录不足以复现主结果时，才补跑一组 Ascend 实验。**

## 提交前

- [x] 只提交 `patches/0001-perf-dspark-reuse-concatenated-context-features.patch`。将 `0002` 留作采样工具。
- [x] 在 Tensor／列表等价性测试里，保存列表路径的 `fc.weight.grad` 和 `hidden_norm.weight.grad`，再与 Tensor 路径精确比较。让现有 DSV4 训练测试用拼接 Tensor 经过 `compute_loss` 和反传。
- [x] 在最新本地上游 `main` (`199729ad`) 上重新生成并应用补丁，跑相关测试，并将实际命令和结果写进 PR。
- [x] 在 `pr.md` 中标明 `2,560.0 → 28.3 MiB` 是 32K 投影前向的额外峰值，同时注明现有 Qwen3-8B A/B 的整步峰值两组均为 `26,539.7 MiB`。区分 BF16 单次 `cat` 的理论分配量（1.25 GiB）与实测的投影阶段峰值差。
- [x] 附上 Ascend benchmark 脚本或命令、基线 commit、设备及软件版本、batch 与输入形状、输入和权重 dtype、预热和同步设置、额外峰值的采样口径，以及 A/B 原始日志或 profiler 摘要。
- [x] 按现有审计记录写明本改动与 [#173](https://github.com/verl-project/verl-SpeCo/issues/173) 和 [#162](https://github.com/verl-project/verl-SpeCo/pull/162) 的区别。保留 AI 协助披露，由提交者审阅变更并确认测试结果。

2026-12-09 已通过环境配置的公司代理实时复查 GitHub：#162 是 GLM-5.3 MLA
draft attention backbone，#173 是融合词表 loss、DDP 通信和 NPU backbone
算子优化；两者都不处理这里重复的 context-feature `split -> cat`。当时共有
33 个开放 PR，未发现本项重叠实现。提交者仍应在提交前按贡献指南再跑一次搜索，
因为开放 PR 集合会变化。

## 何时需要重跑实验

- **已有脚本和原始记录足以复现 32K 主结果**。直接引用现有数据，CPU 测试按更新后的补丁复跑。
- **脚本、参数或原始记录不足，或投影实现发生变化**。在同一张 Ascend 卡上补做一组投影前向 A/B。固定 batch 1、32,768 token、宽度 20,480、连续 BF16 输入，保持两组的权重 dtype、预热、迭代次数和同步方式一致。记录 p50、额外分配峰值及 `ConcatD`／`aclnnCat` 次数，用新结果更新 PR。
- **双卡 FSDP2、8K 和真实 GLM-5.3 特征回放**。现有双卡和 8K 结果可直接引用。真实 GLM-5.3 回放留待后续，除非 reviewer 明确要求或 PR 要主张该生产路径的整步收益。

## 已验证

最终主补丁 SHA-256 为
`40b82accf1adf0ebc334d2d800292cada7f95b713a0ee63188571b663b81986a`，
可干净应用到本地最新上游 `main` (`199729ad`)。

最终补丁在独立干净检出中复跑相关测试为 **214 通过、1 项 CUDA/Triton 测试跳过**；新增聚焦测试为 **12 通过**。独立验证确认 Tensor 路径不调用 `torch.cat`，投影层和归一化层参数梯度精确一致，DSpark 和 DSV4-DSpark 的 `compute_loss` 可完成反传。Ascend 性能和双卡 FSDP2 数据来自现有原始记录。

```bash
python -m pytest -q -rs \
  tests/integration/test_dspark_trainer_backend.py \
  tests/integration/test_dsv4_dspark_trainer_backend.py \
  tests/integration/test_dflash2_backend_contract.py \
  tests/integration/test_domino_backend_contract.py \
  tests/unit/test_dspark_hidden_layout.py \
  tests/unit/test_dflash_flex_attention.py
```

当前容器没有 `tensordict` 和 `peft`，且无法访问 PyPI；上述 CPU 测试使用临时
`sitecustomize` 导入桩完成。桩只存在于 `/tmp`，未进入补丁，也不影响改动后的生产
路径。提交者应在正常依赖环境中复跑。
