# Reduce temporary memory in hidden-state sanitization for long-sequence drafter training

## Problem

When hidden-state clipping is enabled,
`DrafterBaseTrainer._sanitize_sequence_tensor` casts the complete feature
tensor to FP32, materializes a same-sized absolute-value tensor for row maxima,
and allocates another same-sized output for clipping.

The temporary memory therefore grows as `batch * sequence_length *
feature_width`. Long-context DSpark training reaches this path immediately
before the drafter forward and can fail or become capacity-limited because of
these intermediate buffers.

## Proposed change

For large BF16/FP16 feature tensors:

- reduce row minimum and maximum with `torch.aminmax` in the input dtype;
- cast only `[batch, sequence]` extrema to FP32 for threshold comparison;
- clamp the independent buffer returned by `torch.nan_to_num` in place.

The optimized path requires more than 8M elements and a flattened feature
width of at least 4096. Smaller, narrow, FP32, FP64, and other dtype inputs
retain the original implementation because measurements showed either fixed
kernel overhead or no repeatable benefit.

NaN/Inf handling, clipping values, the invalid-row mask, the caller-owned input,
and gradients remain unchanged. No configuration is added.

## Requested review

- Confirm that the shape and dtype gates are acceptable hardening for a shared
  trainer utility.
- Review the exact-equality and gate-boundary tests.
- Review the dtype-representable clipped-gradient and NaN storage-bit tests.
- Decide whether another captured GLM-5.3 replay is required in addition to
  the available Qwen3-8B DSpark saved-feature A/B.

## Evidence

On A3 `Ascend910_9382`, BF16, feature width 24,576, and clip value `1e4`:

| Sequence | Extra peak before | After | Reduction |
|---:|---:|---:|---:|
| 8,192 | 1,920.0 MiB | 384.1 MiB | 80.0% |
| 32,768 | 7,680.0 MiB | 1,536.3 MiB | 80.0% |
| 65,536 | 15,360.1 MiB | 3,072.7 MiB | 80.0% |

The 64K result reproduced on a second physical NPU. Profiling confirmed that
the full-sized `Cast` and `Abs` kernels disappear, reductions execute on NPU,
and no host fallback or full-sized copy is introduced.

All 198 real saved-feature samples were scanned: 157 exceed the 8M-element
gate. In a real 20-step replay, the production `hidden_states` tensor used the
optimized branch on 16/20 steps.
