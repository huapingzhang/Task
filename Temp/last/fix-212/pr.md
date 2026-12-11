Fixes #213.

## Summary

Hidden-state clipping currently converts the entire tensor to FP32 and
materializes an absolute-value tensor before checking for out-of-range rows.

For BF16/FP16 inputs with clipping enabled, more than 8M elements
(`8 * 1024 * 1024`), and at least 4,096 features per token, this change:

- computes per-token extrema in the input dtype;
- uses `torch.aminmax` for contiguous buffers and 3-D inputs;
- uses `torch.amin` and `torch.amax` for non-contiguous buffers with multiple
  feature dimensions;
- casts only the extrema to FP32 for threshold comparisons;
- clips the buffer allocated by `torch.nan_to_num` in place. `nan_to_num` is
  documented and verified out-of-place on both CPU and Ascend NPU, so clipping
  it cannot modify caller-owned storage.

Other inputs follow the existing implementation. The gates reflect the gain
region observed on Ascend.

## Measured benefit

Measured on Ascend A3 (`Ascend910_9382`, CANN 9.2.0, PyTorch 2.10.0,
torch_npu 2.10.0.post7), with BF16, batch size 1, 24,576 features per token,
and a clipping threshold of `1e4`:

| Sequence length | Extra sanitizer peak, before -> after | Sanitizer p50, before -> after |
|---:|---:|---:|
| 8,192 | 1,920.0 -> 384.1 MiB (-80.0%) | 7.76 -> 5.45 ms (-29.9%) |
| 32,768 | 7,680.0 -> 1,536.3 MiB (-80.0%) | 30.01 -> 22.70 ms (-24.8%) |
| 65,536 | 15,360.1 -> 3,072.7 MiB (-80.0%) | 59.40 -> 43.08 ms (-27.5%) |

The 64K BF16 case saved approximately 12 GiB of sanitizer temporary memory and
reproduced on a second physical NPU. At 32K, the strided case saved 60%. At
8K x 24,576, FP16 saved 1,535.9 MiB and reduced sanitizer p50 by 34.6%.

The 8K and 32K BF16 rows were independently reproduced on Ascend A3 during
audit (extra peak `1,920.0 -> 384.1 MiB` and `7,680.0 -> 1,536.3 MiB`).

The traced replay used a 198-sample saved-feature store, batch size 1, 512
anchors, block size 7, and a clip value of `1e4`. The primary hidden-state
tensor took the optimized path in 16 of 20 steps. One observed call had shape
`[1, 496, 20480]`, BF16, and 10,158,080 elements. The fixed-seed A/B used the
same sample order, masks, anchors, and FSDP2 setup. Per-step losses,
supervised-token counts, and all 63 exported model tensors matched exactly.
Whole-step p50 was `0.209 -> 0.210 s`. Whole-step peak memory was not measured.

## Validation

- On a CPU-only build (Python 3.10, PyTorch 2.14.1+cpu):

  ```bash
  python -m pytest -q \
    tests/unit/test_step_overhead.py \
    tests/unit/test_standalone_final_norm.py
  # 94 passed, 11 hardware-specific skips
  ```

- On Ascend A3 with Python 3.12, PyTorch 2.10.0+cpu, and
  `torch_npu 2.10.0.post7`, the full `tests/unit/test_step_overhead.py` module
  passed `61` tests. The combined two-file command above passed `104` tests
  with `1` skip.
- Independent differential probes compared the optimized path against the
  previous implementation: 480 CPU and 600 NPU cases across contiguous,
  transposed, permuted, sliced, flipped, and expanded layouts, with NaN,
  +/-Inf, and values on both sides of `1e4`, `100.25`, `4096`, `1.0`, and
  `0.5` clips. There were no value or bad-row mismatches.
- Exhaustive checks over all 65,536 FP16 encodings and all 65,536 BF16
  encodings found no threshold-mask difference for seven clip values.
- CPU and NPU gradient checks are exactly equal for BF16 and FP16, including
  the feature-transposed layout and clipped positions.
- `ruff format --check verl_speco/trainer/base_trainer.py` and
  `git diff --check` pass.
- Regression tests check exact sanitized values, invalid-row masks, and
  gradients. They cover positive and negative clipping, both size gates,
  caller-owned NaN bit patterns on the optimized path, and a feature-transposed
  input. The reduction branch is derived from the sanitized buffer's
  contiguity rather than from an allocator-specific flatten-copy assumption.
- A BF16 input of shape `[1, 2050, 4096]` took the optimized path, and an FP32
  input above the same size gates took the legacy path. Both matched legacy
  values and invalid-row masks and preserved caller-owned input.

## Scope and risks

- The benefit is sanitizer temporary memory and latency, not a guaranteed
  whole-step peak reduction; attention and vocabulary loss can dominate.
- Non-contiguous inputs save less because `nan_to_num` still materializes a
  buffer.
- A GLM-5.3 captured-feature replay remains unmeasured.

## Contribution notes

- AI assistance was used to prepare and audit this change. A human submitter
  must review every changed line, rerun the relevant tests, and authorize
  submission.
- Duplicate-work check: the discussion for #213 and open PRs were searched for
  hidden-state sanitization, `aminmax`, and sanitizer; no PR covering this
  optimization was found. Once the refreshed metadata is applied to the remote
  PR, re-run the search against the final head before merge.
