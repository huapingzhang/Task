# [Bug][Standalone] token-budget packed batches are resampled by sample count

## 环境

- 仓库：`verl-project/verl-SpeCo`
- 公开基线：`bad93cf865255f8f8f34ae6bf869cf46d2ae64c1`
- Python 3.12，CPU 即可复现；不需要 NPU、GPU 或模型权重

## 问题是什么

standalone feature loader 在 token-budget 模式下可能一次返回多个样本，它们已经按
padded token 总数组成一个 packed batch。

随后 `DrafterBaseTrainer.prepare_training_batch_from_samples()` 又把同一个
list 当成候选池，按 `batch_size_per_gpu` 再随机采样一次。

例如：

```text
loader 已选好 3 个样本，总 padded length 未超过预算
trainer batch_size_per_gpu = 1
最终只向 optimizer 交付 1 个样本
```

另外 2 个有效样本静默消失，没有异常，也没有 dropped-sample 指标。

## 最小复现

```bash
git clone https://github.com/verl-project/verl-SpeCo.git
cd verl-SpeCo
git checkout bad93cf865255f8f8f34ae6bf869cf46d2ae64c1
PYTHONPATH="$PWD:$PWD/tests/integration" python - <<'PY'
import test_dspark_trainer_backend as t

trainer = t._label_packing_trainer()
trainer.batch_size = 1
samples = [t._feature_sample(4, 4) for _ in range(3)]
for index, sample in enumerate(samples):
    sample.input_ids[0] = index + 1

batch = trainer.prepare_training_batch_from_samples(samples, step=0)
print("sample_count", int(batch["_speco_sample_count"]))
print("ids", batch["input_ids"].tolist())
PY
```

基线实际输出：

```text
sample_count 1
ids [[2, 2, 3, 4]]
```

预期应保留全部 3 个样本。

## 根因

当前公开 main 的 file-store loader 只支持 fixed-sample batching，尚未暴露
token-budget 配置；因此默认 standalone 路径不会主动生成 packed batch。

但 trainer 已有入口 `prepare_training_batch_from_samples()`，并且无条件使用
`effective_batch_size = self.batch_size` 对传入样本进行二次采样。该入口没有
“输入已由 loader 按 token budget 打包”的语义表达。

如果只在上层增加 token-budget loader，而不修这个入口，就会出现两套 batching
契约同时生效：

```text
loader：这个 list 是一个完整的 packed row
trainer：这个 list 是候选池，还要按 sample count 再采样
```

## 影响

- 一个 packed row 在 optimizer step 前丢失有效样本。
- 实际 token 暴露量低于配置的 token budget。
- loss 与 step 数看起来正常，无法发现样本丢失。
- 不同 batch_size 配置下，名义 epoch 与真实样本曝光量不一致。
- 多 rank 下会进一步放大各 rank 实际数据量偏差。

## 修复方向

1. 在 file-store loader 增加显式 `token_budget` 和 `token_block_size`。
2. 按 materialized feature window 的 padded length 组成 packed row。
3. 单个样本超过预算时 fail closed。
4. 各 rank 同步 batch 数。
5. `prepare_training_batch_from_samples(..., use_all_samples=True)` 时直接使用
   loader 已经选好的全部样本，不再按 sample count 重采样。
6. `token_budget=0` 保持历史行为完全不变。

## 验收

```bash
PYTHONPATH="$PWD:$PWD/tests/integration" python -m pytest -q \
  tests/unit/test_draft_feature_loader_filters.py \
  tests/integration/test_dspark_trainer_backend.py
```

修复后：

- 3 个已打包样本全部保留；
- 超预算样本显式报错；
- fixed-sample 默认路径不变；
- 143 个相关测试通过。
