# 长序列 hidden-state 清洗优化的昇腾 NPU 验证

状态 **待 NPU 验证**。验收分为 BF16 正确性、清洗阶段显存和耗时、GLM-5.3 DSpark 端到端训练三部分。每组保留环境、运行命令、原始日志和结果。

## 1. 准备基线和补丁

在已激活的昇腾训练环境中，从 `verl-SpeCo` 仓库运行。两组使用同一套训练依赖，同一型号和数量的 NPU。记录 Python、PyTorch、torch_npu、CANN、驱动版本和卡型。在线验证时额外记录 vLLM 与 vLLM-Ascend 版本。

将 `patch_file` 改为 NPU 机器上补丁的绝对路径。两组从同一提交运行。

```bash
repo_root=$(git rev-parse --show-toplevel)
base=bad93cf865255f8f8f34ae6bf869cf46d2ae64c1
patch_file=/path/to/hidden-state-sanitization.patch
validation_root=$(mktemp -d /tmp/verl-speco-sanitize-npu.XXXXXX)

git -C "$repo_root" worktree add --detach "$validation_root/baseline" "$base"
git -C "$repo_root" worktree add --detach "$validation_root/patched" "$base"
git -C "$validation_root/patched" apply --check "$patch_file"
git -C "$validation_root/patched" apply "$patch_file"
```

## 2. BF16 算子正确性

```bash
(
    cd "$validation_root/patched"
    PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python -m pytest -q -ra \
        tests/unit/test_step_overhead.py -k 'hidden_row_sanitization and npu'
)
```

- 两个用例须在 NPU 上实际通过。设备不可用或缺少 `torch_npu` 导致的跳过仍记为待验证。
- 用例逐项比较输出和异常行 mask。覆盖非连续 BF16 特征、正负越界值、阈值附近、NaN、正负 Inf、开关裁剪和原始输入保持原值。
- 第 3 节补测连续三维 BF16 特征和生产默认阈值 `1e4`。如果部署使用多种昇腾卡型或运行栈，分别记录目标组合的结果。CANN 提供原生归约接口，实际设备执行路径以本机 trace 为准。[CANN aclnnAminmaxDim 文档](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/aolapi/context/ops-math/aclnnAminmaxDim.md)

## 3. 清洗阶段峰值显存和耗时

在同一张空闲卡上分进程运行基线和补丁。微基准通过仓库测试中的方法加载器执行各检出内的清洗函数。先用示例宽度跑通，再把 `NPU_HIDDEN_WIDTH` 设为真实样本 `hidden_states` 的特征宽度。32K 表示 32,768 个输入 token 行。每组预热 3 次、同步测量 10 次，交换基线和补丁的运行顺序复测一轮。

```bash
cat > "$validation_root/benchmark_sanitizer.py" <<'PY'
import json
import math
import os
import runpy
import statistics
import time

import torch
import torch_npu

assert torch.npu.is_available(), "Ascend NPU unavailable"
torch.npu.set_device("npu:0")
length = int(os.environ["NPU_SEQ_LEN"])
width = int(os.environ["NPU_HIDDEN_WIDTH"])
features = torch.ones((1, length, width), device="npu:0", dtype=torch.bfloat16)
features[0, 0, 0] = float("nan")
features[0, 1, 0] = float("inf")
features[0, 2, 0] = -20000.0
trainer, _ = runpy.run_path("tests/unit/test_step_overhead.py")["_trainer"]()
trainer.rank = 0

def sanitize():
    return trainer._sanitize_sequence_tensor(features, "hidden_states", 1.0e4)

for _ in range(3):
    sanitize()
torch.npu.synchronize()

latencies, peaks, extra_peaks = [], [], []
for _ in range(10):
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    initial_bytes = torch.npu.memory_allocated()
    started = time.perf_counter()
    result, bad_rows = sanitize()
    torch.npu.synchronize()
    latencies.append((time.perf_counter() - started) * 1000)
    peak_bytes = torch.npu.max_memory_allocated()
    peaks.append(peak_bytes)
    extra_peaks.append(peak_bytes - initial_bytes)
    assert bad_rows[0].nonzero().flatten().cpu().tolist() == [0, 1, 2]
    expected = torch.tensor([0, 0, -1.0e4, 1], dtype=torch.bfloat16)
    torch.testing.assert_close(result[0, :4, 0].cpu(), expected, atol=0, rtol=0)
    del result, bad_rows

mib = 1024 ** 2
print(json.dumps({
    "shape": list(features.shape),
    "dtype": str(features.dtype),
    "torch": torch.__version__,
    "torch_npu": torch_npu.__version__,
    "median_ms": statistics.median(latencies),
    "p95_ms": sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1],
    "max_allocated_mib": max(peaks) / mib,
    "max_extra_allocated_mib": max(extra_peaks) / mib,
    "all_ms": latencies,
}))
PY

(
    set -euo pipefail
    NPU_HIDDEN_WIDTH=${NPU_HIDDEN_WIDTH:-20480}
    for seq_len in 8192 32768; do
        for variant in baseline patched; do
            (
                cd "$validation_root/$variant"
                PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
                    NPU_SEQ_LEN="$seq_len" NPU_HIDDEN_WIDTH="$NPU_HIDDEN_WIDTH" \
                    python "$validation_root/benchmark_sanitizer.py"
            ) 2>&1 | tee "$validation_root/$variant-$seq_len.log"
        done
    done
)
```

- 比较同一形状的 `max_allocated_mib` 和 `max_extra_allocated_mib`。后者扣除调用前分配量，包括输入张量所占的内存。两项均采用 PyTorch NPU allocator 口径。
- 比较同步耗时的中位数和 p95。若 32K 峰值未重复下降，或 8K / 32K 耗时出现可复现回退，用 Ascend profiler 另跑一次，检查 `aminmax` 的设备执行、CPU 回退或设备到主机拷贝，以及是否有整张量连续化或额外工作区。正式耗时与 profiler 采样分开记录。
- 记录发生 OOM 的输入形状、失败端和算子。若只有补丁能完成该形状，报告该边界，并用双方均可运行的最大长度对比显存与耗时。

## 4. GLM-5.3 DSpark 端到端训练

### 输入与训练配置

先使用 `DATA_SOURCE=saved_hidden` 回放同一批 GLM-5.3 的 `standalone_raw_hidden` 特征。目录应含 `metadata.json` 和 `manifest.jsonl`。在两个检出的 `examples/glm53-train/run_glm53_drafter_dspark_separate_training.sh` 中填入相同的模型、初始草稿权重、特征目录和设备设置，分别配置独立的日志与训练输出路径。该脚本的 `TRAIN_FILE` 等变量在脚本内赋值。将相同的 Python 环境传给 `PYTHON_BIN`，并在两个检出根目录分别运行。

```bash
run_tag=8k-r1
for variant in baseline patched; do
    (
        cd "$validation_root/$variant"
        export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
        export DATA_SOURCE=saved_hidden
        export PYTHON_BIN
        PYTHON_BIN=$(command -v python)
        bash examples/glm53-train/run_glm53_drafter_dspark_separate_training.sh \
            actor_rollout_ref.rollout.drafter.training.max_steps=25 \
            actor_rollout_ref.rollout.drafter.training.save_final_checkpoint=false
    ) > "$validation_root/$variant-$run_tag-training.log" 2>&1
done
```

为每个长度组指定对应的特征目录，每次复跑更新 `run_tag`。固定样本顺序、随机种子、batch size、packing、prefetch、DSpark anchor 配置、loss 路径和 FSDP2 设置。保留 `DSPARK_MAX_WINDOW=0`，核对 Consumer 实际送到清洗函数的序列长度及 dtype。记录样本 ID、prompt / response token 数、`hidden_states.shape` 及清洗后的有效监督 token 数。

| 组别 | 输入 | 目的 |
| --- | --- | --- |
| 短序列对照 | 实际输入约 8K | 检查常用长度正确性和吞吐回退 |
| 长上下文 | 实际输入约 32K，长 prompt 加短 response | 测量长 hidden states 清洗和训练影响 |
| 长输出 | 实际输入约 32K，有较长 response | 区分清洗、DSpark attention 和 vocabulary loss 的峰值 |
| 长度上界 | 有 64K 业务需求及可用特征时追加 | 测试容量边界并记录首个 OOM 阶段 |

### 正确性和训练收益

- **行为一致性**。在单独的正确性复跑中，取一批正常特征和一批带已知异常行的特征。对同一 batch 比较清洗后的 `hidden_states`、可用的 target hidden states、`attention_mask`、`loss_mask` 及有效监督 token 数，要求精确一致。若有 raw target last hidden state，确认原始值及 final norm 路径一致。临时观测只在正确性复跑中开启。
- **训练可用性**。记录前几个相同 batch 的 loss、梯度范数和优化器步数。要求 loss / grad 有限，无新增跳步，数值差异落在同一运行栈基线复跑的波动范围内。若有差异，先核对样本、监督 token 和 anchor 顺序。
- **容量与性能**。每组预热 5 个 optimizer step 后测至少 20 个 step，并重复跑。汇报各 rank 的峰值 allocated / reserved 及最大 rank 值、`perf/step_time` 中位数和 p95、每秒有效监督 token 数、能稳定完成的最大实测序列长度。吞吐使用测量区间内的全局有效监督 token 总数除以区间总秒数。同一 token 在不同 rank 上的副本只计一次。遇到 OOM 记录 rank、shape 和首个失败阶段，区分 batch 清洗、attention、vocabulary loss 和 backward。
- **在线链路冒烟**。若实际任务要在线采集，完成固定特征 A/B 后，用项目的 GLM-5.3 在线采集脚本跑一组长序列。核对服务上下文上限、Producer 长度上限、实际特征长度、队列传输和 optimizer 步数。在线采集耗时单列。
- **验收判定**。NPU 两个等价用例实际通过，真实训练行为一致，32K 清洗阶段峰值分配可重复下降，8K / 32K 没有可复现的训练吞吐或尾延迟回退。端到端显存收益按实测填报。如果整步峰值仍由 attention 或词表损失主导，将收益表述为清洗阶段显存下降。

## 结果记录

| 项目 | 基线 | 补丁 | 结论或日志 |
| --- | --- | --- | --- |
| BF16 算子等价性 | 旧算法参考 | 待填写 | 实际通过数 |
| 8K 清洗峰值与中位数 / p95 | 待填写 | 待填写 | 输入形状及 profiler 结果 |
| 32K 清洗峰值与中位数 / p95 | 待填写 | 待填写 | 输入形状及 profiler 结果 |
| 8K 和 32K 训练 | 待填写 | 待填写 | 每组 mask、loss、最大 rank 峰值、step 中位数 / p95、监督 token/s |
| 最大可运行长度和 OOM 阶段 | 待填写 | 待填写 | 实际输入长度和失败 rank |
| 在线采集冒烟（如适用） | 待填写 | 待填写 | 实际特征长度和 optimizer 步数 |
