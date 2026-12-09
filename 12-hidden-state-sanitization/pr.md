# [trainer] perf: reduce peak temporary memory in hidden-state sanitization

### What does this PR do?

Reduces BF16/FP16 hidden-state sanitizer temporary HBM by 60-80% for long
sequences on Ascend while preserving exact values, masks, gradients, and the
existing fallback behavior.

## Summary

For BF16/FP16 tensors above 8M elements and with a flattened feature width of
at least 4096:

- compute per-token extrema with `torch.aminmax` in the input dtype;
- cast only the `[batch, sequence]` extrema to FP32 for threshold comparison;
- clamp the buffer already allocated by `torch.nan_to_num` in place.

The original implementation remains active for smaller tensors, narrow feature
layouts, FP32/FP64, and every other dtype. The two gates are scalar shape
checks and do not change numerical semantics.

## Measured benefit

Environment: A3 / `Ascend910_9382`, CANN 9.2.0, torch 2.10.0,
torch_npu 2.10.0.post7, physical NPU 4/5, BF16, feature width 24,576,
clip value `1e4`.

| Seq | Metric | Before | After | Change |
|---:|---|---:|---:|---:|
| 8,192 | extra peak | 1,920.0 MiB | 384.1 MiB | -80.0% |
| 8,192 | p50 latency | 7.76 ms | 5.45 ms | -29.9% |
| 32,768 | extra peak | 7,680.0 MiB | 1,536.3 MiB | -80.0% |
| 32,768 | p50 latency | 30.01 ms | 22.70 ms | -24.8% |
| 65,536 | extra peak | 15,360.1 MiB | 3,072.7 MiB | -80.0% |
| 65,536 | p50 latency | 59.40 ms | 43.08 ms | -27.5% |

The 32K strided case reduces temporary memory by 60%. At
`8,192 x 24,576`, FP16 also improves: p50 by 34.6% and extra peak by
1,535.9 MiB.

Profiler evidence shows the full-sized `Cast` and `Abs` kernels disappear.
`ReduceMin`/`ReduceMax` execute on NPU and `ClipByValueV2` remains on device.
No CPU fallback or unexpected full-sized copy was observed.

## Correctness and compatibility

- Exact equality (`atol=0`, `rtol=0`) for sanitized values and bad-row masks.
- BF16/FP16 coverage on CPU and NPU, including both sides of the 8M gate and a
  dtype-representable value immediately above the clip threshold.
- Contiguous, transposed, sliced, expanded, clipping-disabled, and three clip
  thresholds are covered.
- FP32/FP64 and narrow feature widths retain the original path.
- The caller's input storage remains unchanged. BF16/FP16 NaN payloads are
  compared through a `uint16` storage view.
- Exact gradient parity is covered for BF16 and FP16 above the gate, using
  dtype-representable values immediately outside the clip boundary. The tests
  explicitly check zero gradients at those clipped positions.

Commands and results:

```bash
# Physical NPU 4 and 5
ASCEND_RT_VISIBLE_DEVICES=4,5 python -m pytest -q \
  tests/unit/test_step_overhead.py \
  -k 'hidden_row_sanitization or large_tensor_sanitization or nan_bit_patterns' \
  --disable-warnings
# 46 passed, 11 deselected

python -m pytest -q \
  tests/unit/test_step_overhead.py \
  tests/unit/test_standalone_final_norm.py \
  tests/unit/test_standalone_batch_prepare.py \
  --disable-warnings
# 370 passed, 2 CUDA-only skips
```

The prior full-unit run on the implementation before the added NaN storage
test passed `3458` tests with 8 environment or optional-dependency skips. A
fresh full-unit run after adding that test produced `3457 passed, 5 skipped,
6 failed`; all six failures were Gloo multiprocessing TCPStore port collisions
or resulting timeouts. Each failed case passed when rerun alone from the same
patched tree. Sanitizer tests did not fail. Details are in
`evidence/test-results.md`.

## Real DSpark A/B

Matched fixed-RNG 20-step runs used the same Qwen3-8B target, DSpark drafter,
198-sample saved-feature store, sample order, masks, anchors, and FSDP2 setup.

- Every per-step loss and supervised-token count matched.
- The exported 63 model tensors matched exactly.
- Both model files had SHA-256
  `88064958914a48abb14a5f9651d582d222b4d2876bcd8c4d97df72fe41d2d197`.
- Step p50 was `0.209 -> 0.210 s`; train-only p50 was `0.203 s` in both runs.

No end-to-end speedup is claimed. The verified benefit is reduced sanitizer
temporary memory and latency.

## Scope and risks

- The benefit does not guarantee a lower whole-step peak when attention or
  vocabulary loss dominates.
- Non-contiguous inputs save less because `nan_to_num` still produces a
  contiguous output.
- GLM-5.3 captured-feature replay remains unmeasured.
- AI assistance was used. A human submitter must review every changed line,
  rerun the tests, and perform the final duplicate-work check.

## Branch-hit evidence

The complete 198-sample Qwen3-8B DSpark saved-feature store was scanned:
157 hidden-state samples exceed the 8M-element gate. A traced real-weight
20-step replay on physical NPU 14 observed `hidden_states` hit the optimized
branch on 16/20 steps; `target_last_hidden_states` hit it on 1/20. The first
observed hit was `(1, 496, 20480)`, BF16, `10,158,080` elements.

Detailed evidence is in `evidence/branch-hit.md`.

## Checklist

- [x] Added regression tests.
- [x] Verified CPU and NPU semantics.
- [x] Verified real saved-feature DSpark A/B.
- [x] Checked profiler behavior and fallback paths.
- [x] Checked relevant and full unit regressions.
- [ ] Human final review and submission authorization.
