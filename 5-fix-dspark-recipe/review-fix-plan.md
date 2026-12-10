# PR #198 社区复审修复建议

本计划对应 PR 当前提交 `01919fd` 后的社区复审，目标是让 DSpark 系列 checkpoint 在直接导出和 standalone 导出时，对 confidence head 拓扑和 loss 系数给出一致的记录。 [复审留言](https://github.com/verl-project/verl-SpeCo/pull/198#issuecomment-7578642863) · [当前提交](https://github.com/huapingzhang/verl-SpeCo/commit/01919fd8e436a150369d8a4366c00de82134157d)

## 已复现的行为

- 源 checkpoint 中 `enable_confidence_head=false`，训练配置启用 head 后，直接保存的配置和 standalone 训练 sidecar 顶层均为 `true`，最终运行时 `config.json` 顶层仍为 `false`。基线 `bad93cf` 也会复现。vLLM 集成优先读取该标志，因此旧值可能阻止注册和加载已经训练的 head。 [运行时导出](https://github.com/huapingzhang/verl-SpeCo/blob/01919fd8e436a150369d8a4366c00de82134157d/verl_speco/trainer/draft_training_loop.py#L3902-L3941) · [vLLM 判断逻辑](https://github.com/huapingzhang/verl-SpeCo/blob/01919fd8e436a150369d8a4366c00de82134157d/verl_speco/integration/vllm_runtime.py#L2412-L2430)
- 源配置的 `dspark_config` 已含旧的 confidence 字段时，直接保存更新了顶层，但嵌套对象仍保留旧值。源 `dflash_config` 只有 gamma 时，直接导出继续省略 L1、CE，standalone 导出则新增两项。 [直接序列化](https://github.com/huapingzhang/verl-SpeCo/blob/01919fd8e436a150369d8a4366c00de82134157d/verl_speco/models/dspark/configuration_dspark.py#L103-L137)

## 修复方案

### 1. 从已保存的训练配置同步 confidence 拓扑

在 `DSparkConfig.to_dict()` 合并源配置后，用当前配置对象上的 `enable_confidence_head`、`confidence_head_with_markov` 和 `confidence_head_alpha` 更新顶层及已有的 DSpark 变体对象。DSV4-DSpark 继承这条序列化路径，对应的变体对象是 `dsv4_dspark_config`。

在 `_rewrite_standalone_block_runtime_config()` 中，以刚保存的训练配置为字段来源，在写 sidecar 前同步已有的变体对象，在构建运行时配置时同步顶层和对应变体对象。按键是否存在决定是否覆盖，确保 `false` 和 `0.0` 能覆盖旧值。训练 wrapper 上的 `confidence_head_alpha` 用于 loss 加权，不能替代模型配置中的 head 拓扑。

### 2. 统一 `dflash_config` 的 loss 字段规则

DSpark 和 DSV4-DSpark 的顶层和专用变体对象记录完整配方。对于兼容的 `dflash_config`，直接序列化和 standalone 导出采用同一策略：

- 同步 `loss_decay_gamma`。
- `l1_loss_alpha` 和 `ce_loss_alpha` 已存在时更新其值，缺失时继续省略。
- 保留其余键，包括 `target_layer_ids`。Domino 和 DFlash2 的兼容对象继续只同步其实际使用的 gamma。

将规则放在两条导出路径都能调用的代码中。共用 loss 字段定义时，保留普通 alias 的缺失回填行为，以及从训练模型得到完整配方时的覆盖行为。同步修正两个导出函数的 docstring，明确区分 loss 系数和 confidence 拓扑。

## 回归测试

| 场景 | 预期 |
| --- | --- |
| DSpark 和 DSV4-DSpark 从旧 checkpoint 调用 `build_model()`，应用 launcher override，然后直接调用 `save_pretrained()` | 保存的顶层和已有变体对象记录实际系数 |
| 同一模型执行 standalone 导出，源 checkpoint 原先关闭 confidence head，训练配置将其启用 | 运行时配置与训练 sidecar 的顶层和变体对象都记录开启状态和实际配置值 |
| 源配置含旧的嵌套 confidence 字段，或训练配置显式提供 `false`、`0.0` | 导出以训练配置为准，保留明确的关闭和零值 |
| 源 `dflash_config` 分别包含和省略 L1、CE | 两种导出都更新已有别名、保留缺失状态，且其他键保持原值 |
| Domino 和 DFlash2 使用旧 gamma 的 checkpoint | 现有 standalone 和直接导出的回归继续通过 |

测试比较各路径的相关字段。Standalone 导出仍可按现有规则补齐运行时专用别名。
