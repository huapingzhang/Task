# DSpark 上下文投影复用已拼接特征的实现与验证方案

基线为 verl-SpeCo `bad93cf865255f8f8f34ae6bf869cf46d2ae64c1`。首个改动覆盖 DSpark 的常规训练入口和继承该入口的 DSV4-DSpark。CPU 已验证投影原型等价，仓库集成和 Ascend 实测待做。

## 当前数据流

```text
batch["hidden_states"]  [B, S, F]
    → 按目标层 split
    → 将同一批视图按原顺序 cat 回 [B, S, F]
    → 转换为投影权重 dtype
    → Linear
    → RMSNorm
```

`split` 返回原张量的视图。实际的大块分配发生在 `cat`。这里的 `F` 是投影输入特征宽度，即训练所用辅助层的总宽度。原始 target last hidden state 单独传给 loss 路径。 [DSpark 训练入口](https://github.com/verl-project/verl-SpeCo/blob/bad93cf865255f8f8f34ae6bf869cf46d2ae64c1/verl_speco/backends/dspark_trainer_backend.py#L2312-L2326) · [投影实现](https://github.com/verl-project/verl-SpeCo/blob/bad93cf865255f8f8f34ae6bf869cf46d2ae64c1/verl_speco/models/dflash/modeling_dflash.py#L356-L364)

## 代码改动

1. **公共投影接收两种输入**。在 `DFlashDraftModel.extract_context_feature` 增加 Tensor 分支，验证输入为三维且最后一维等于 `self.fc.in_features`。非连续输入通过 `contiguous()` 整理布局，已连续输入复用原存储。逐层列表分支沿用现有层数检查和拼接。两条路径共用最后的 dtype 转换、Linear 和 RMSNorm。
2. **常规 DSpark 训练直接传 batch 张量**。在 `DSparkTrainerBackend.compute_loss` 删除按层拆分，将 `batch["hidden_states"]` 传入原 `model(...)` 调用。保留训练包装器的已有关键字 `hidden_states_list`，扩展接受类型。投影继续在包装后的 forward 内执行，正常走 FSDP2 的参数收集路径。
3. **回归覆盖继承入口**。DSV4-DSpark 复用 DSpark 训练 wrapper 和公共投影。覆盖 DSV4 的宽度及常规训练调用。SpecOPD 有独立 proposal path，首个改动继续沿用它的逐层调用。后续迁移 DFlash 常规训练入口时，连同继承该入口的 DFlash2 和 Domino 验证实际训练调用。 [DSV4 模型](https://github.com/verl-project/verl-SpeCo/blob/bad93cf865255f8f8f34ae6bf869cf46d2ae64c1/verl_speco/models/dsv4_dspark/modeling_dsv4_dspark.py#L30-L50) · [SpecOPD 入口](https://github.com/verl-project/verl-SpeCo/blob/bad93cf865255f8f8f34ae6bf869cf46d2ae64c1/verl_speco/backends/specopd_forward.py#L45-L55)

投影的拟议实现如下。

```python
def extract_context_feature(
    self, all_hidden_states: torch.Tensor | list[torch.Tensor]
) -> torch.Tensor:
    if isinstance(all_hidden_states, torch.Tensor):
        if all_hidden_states.ndim != 3 or all_hidden_states.shape[-1] != self.fc.in_features:
            raise ValueError(
                "Expected concatenated auxiliary hidden states with shape "
                f"[batch, context_tokens, {self.fc.in_features}], "
                f"got {tuple(all_hidden_states.shape)}"
            )
        features = all_hidden_states.contiguous()
    else:
        if len(all_hidden_states) != self.num_context_layers:
            raise ValueError(
                f"DFlash expected {self.num_context_layers} hidden-state tensors, "
                f"got {len(all_hidden_states)}"
            )
        features = torch.cat(all_hidden_states, dim=-1)
    return self.hidden_norm(self.fc(features.to(self.fc.weight.dtype)))
```

对照时保留现有目标层顺序、标签对齐和监督 mask。训练样本可能带一个没有对应 hidden-state 行的尾部标签，因此投影只校验 Tensor 的 rank 和特征维。建议先用默认输入路径验证这一项改动。锚点采样、attention kernel、词表 loss 和 checkpoint 格式沿用运行的原配置。

## 预期收益和适用条件

单次 `cat` 的分配量为 `B × S × F × element_size`。这块内存是否出现在整步峰值，取决于存储的生命周期，以及 attention、loss 和 backward 的分配量。若输入张量需要 dtype 转换，转换分配仍存在。若输入为 strided 布局，整理成连续布局仍可能产生同尺寸拷贝。

| BF16 输入形状 | 可以消除的拼接分配 |
| --- | ---: |
| `[1, 8192, 20480]` | 320 MiB |
| `[1, 32768, 20480]` | 1.25 GiB |
| `[1, 65536, 20480]` | 2.50 GiB |

CPU 原型在 `[1, 256, 20480]` 上对比基线的生产投影函数和直接投影，分别测试 BF16、FP32 投影权重和连续、非连续布局。各组的输出、输入梯度、投影权重和 RMSNorm 参数梯度均精确一致。前向的 `aten::cat` 自身分配从 10 MiB 降至 0。这里的宽度是合成参数，复跑时记录 GLM-5.3 实际批次的 `F`。

## 验证步骤

### CPU 回归

| 用例 | 核对项 |
| --- | --- |
| 连续拼接张量与逐层列表 | 同一输入、相同权重和上游梯度下比较输出、输入梯度、Linear 与 RMSNorm 参数梯度 |
| 非连续张量与不同权重 dtype | 对照现有 split/cat 的输出和梯度，覆盖 BF16 输入配 BF16 / FP32 权重 |
| 错误 rank、错误宽度、错误层数 | 调用失败并指出期望形状或层数 |
| DSpark 和 DSV4-DSpark 真实 `compute_loss` | 确认常规入口传了 Tensor，固定 anchors，比较 loss、有效监督数和一次 optimizer update |
| 逐层入口、raw target final norm 和 SpecOPD | 跑既有回归用例，保留各分支的调用协议 |

集成代码完成后，从同一基线拆出两个干净检出，分别运行。

```bash
python -m pytest -q -ra \
    tests/integration/test_dspark_trainer_backend.py \
    tests/integration/test_dsv4_dspark_trainer_backend.py \
    tests/integration/test_specopd_forward.py \
    tests/unit/test_draft_swa.py
```

### Ascend NPU 验收

1. **投影阶段 A/B**。用实际 `F` 构造连续 BF16 8K 和 32K 输入，补一组实测 strided 布局和混合 dtype。基线和候选分别在同一空闲卡运行，同步前后计时，预热后重置峰值分配计数。先做前向，再单列前向加反向。用 Ascend profiler 检查投影前的 `cat`、`copy_` 和 contiguous materialization，记录输入 shape、stride、dtype、投影耗时及 NPU allocated 峰值。把 profiler 和稳态计时分开运行。
2. **端到端 A/B**。用相同的 GLM-5.3 `saved_hidden` 特征、初始权重、样本顺序和训练配置跑 DSpark。保持 FSDP2、loss 配置和 anchor 预算一致。核对进入模型的真实序列长度依次覆盖 8K 和 32K。每组预热后测至少 20 个 optimizer step，记录 loss、有效监督 token 数、optimizer 进度、显存峰值的最大 rank、step 中位数和 p95、有效监督 token/s。
3. **通过标准**。同输入的投影和训练结果在对应 dtype 的误差范围内一致。连续输入的投影 trace 中，整块特征拼接消失，且没有等价的全尺寸布局拷贝。复测 8K 和 32K 的训练耗时，确认无稳定回退。整步峰值是否下降按实测单列。若 OOM，记录首个失败阶段。需要测 64K 时复用同一口径记录能稳定运行的长度和结果。

## 提交顺序

首个 PR 建议修改公共 projector、DSpark 常规调用点和对应测试。测得昇腾数据后，在 Issue 中填实际输入 shape、投影分配变化及 whole-step 结果。DFlash 家族和 SpecOPD 的调用迁移视各自测试覆盖另行评估。#183 与 DSpark 位于同一后端文件，提交前检查合并冲突。#173 的 backbone 计划也涉及 DFlash 模型文件，评审时注明本项变更位于其输入投影边界。 [#183](https://github.com/verl-project/verl-SpeCo/pull/183) · [#173](https://github.com/verl-project/verl-SpeCo/issues/173)
