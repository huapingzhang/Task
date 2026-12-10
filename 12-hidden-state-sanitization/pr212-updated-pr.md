# PR #212 信息更新

## 标题

```text
[trainer] perf: reduce peak temporary memory in hidden-state sanitization
```

## 正文

```markdown
Fixes #213

## Summary

Implements the shared-trainer optimization discussed in RFC #213. Hidden-state
clipping currently converts the entire tensor to FP32 and materializes an
absolute-value tensor before checking for out-of-range rows.

For BF16/FP16 inputs with clipping enabled, more than **8M elements**
(`8 * 1024 * 1024`), and at least **4,096 features per token**, this change
computes per-token extrema in the input dtype with `torch.aminmax` for
contiguous buffers and 3-D inputs, or with `torch.amin` and `torch.amax` for
non-contiguous buffers with multiple feature dimensions. It casts only the
extrema to FP32 for threshold comparisons and clips the buffer allocated by
`torch.nan_to_num` in place. Other inputs follow the existing implementation.
The gates reflect the gain region observed on Ascend.

## Measured benefit

Previously measured on Ascend A3 (`Ascend910_9382`, CANN 9.2.0, PyTorch
2.10.0, torch_npu 2.10.0.post7), with BF16, batch size 1, 24,576 features per
token, and a clipping threshold of `1e4`.

| Sequence length | Extra sanitizer peak, before → after | Sanitizer p50, before → after |
|---:|---:|---:|
| 8,192 | 1,920.0 → 384.1 MiB (−80.0%) | 7.76 → 5.45 ms (−29.9%) |
| 32,768 | 7,680.0 → 1,536.3 MiB (−80.0%) | 30.01 → 22.70 ms (−24.8%) |
| 65,536 | 15,360.1 → 3,072.7 MiB (−80.0%) | 59.40 → 43.08 ms (−27.5%) |

The 64K BF16 case saved approximately **12 GiB** of sanitizer temporary memory
and reproduced on a second physical NPU. The 32K strided case saved 60%. At
8K × 24,576, FP16 saved 1,535.9 MiB and reduced sanitizer p50 by 34.6%.

The traced replay used a 198-sample saved-feature store, batch size 1, 512
anchors, block size 7, and a clip value of `1e4`. The primary hidden-state
tensor took the optimized path in 16 of 20 steps. One observed call had shape
`[1, 496, 20480]`, BF16, and 10,158,080 elements. The fixed-seed A/B used the
same sample order, masks, anchors, and FSDP2 setup. Per-step losses,
supervised-token counts, and all 63 exported model tensors matched exactly.
Whole-step p50 was **0.209 → 0.210 s**. Whole-step peak memory was not
measured.

## Validation

- On this branch with Python 3.12 and PyTorch 2.10 CPU, `python -m pytest -q
  tests/unit/test_step_overhead.py tests/unit/test_standalone_final_norm.py`
  passed with **104 passed, 1 skipped**.
- On Ascend910 with torch_npu 2.10.0.post7, the full
  `tests/unit/test_step_overhead.py` module passed **61 tests**. The targeted
  sanitizer selection passed **46 tests, 15 deselected**.
- The combined relevant CPU suite
  (`test_step_overhead.py`, `test_standalone_final_norm.py`,
  `test_standalone_batch_prepare.py`) passed **370 tests, 2 skipped**.
- `ruff format --check verl_speco/trainer/base_trainer.py` and
  `git diff --check` passed; the changed lines introduce no additional lint
  findings.
- The regression tests check exact sanitized values, invalid-row masks, and
  gradients. They cover positive and negative clipping, both size gates,
  caller-owned NaN bit patterns on the optimized path, and a feature-transposed
  input that would require a flatten copy on the tested CPU runtime.
- A BF16 input of shape `[1, 2050, 4096]` took the optimized path, and an FP32
  input above the same size gates took the legacy path. Both matched the legacy
  values and invalid-row masks and preserved caller-owned input.

  ```bash
  python -m pytest -q tests/unit/test_step_overhead.py \
    -k 'hidden_row_sanitization or large_tensor_sanitization or nan_bit_patterns' \
    --disable-warnings
  ```

## Contribution notes

I checked the RFC discussion and searched open upstream PRs for the RFC
reference and for hidden-state sanitization, `aminmax`, and sanitizer. No PR
covering this optimization surfaced.
```
