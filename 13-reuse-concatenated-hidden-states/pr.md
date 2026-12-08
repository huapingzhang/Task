# perf(dspark): reuse concatenated context features

### What does this PR do?

Removes a redundant `split -> concatenate` around the DSpark context projector
and lowers the projector forward peak by up to 98.9% for contiguous long
sequences on Ascend.

## Summary

The DSpark batch already contains selected target layers as:

```text
[batch, context_tokens, feature_width]
```

The existing path split that tensor by layer and immediately concatenated the
same views back before the projector.

This change:

- extends `DFlashDraftModel.extract_context_feature` to accept either a
  pre-concatenated tensor or the existing layer list;
- passes the DSpark batch tensor directly;
- validates rank and `fc.in_features`;
- preserves the dtype cast, Linear, RMSNorm, FSDP2 execution, masks, losses,
  anchors, and checkpoint format.

The list path remains for SpecOPD and callers with separate layers.

## Measured benefit

Environment: A3 / `Ascend910_9382`, physical NPU 7 and 8, BF16, isolated
processes, three warmups and 20 synchronized iterations.

### Main projector width 20,480

| Sequence | Direction | p50 before | p50 after | Change | Extra peak before | Extra peak after | Peak change |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8,192 | forward | 1.60 ms | 0.46 ms | -71.2% | 640.0 MiB | 8.1 MiB | -98.7% |
| 32,768 | forward | 5.73 ms | 1.33 ms | -76.8% | 2,560.0 MiB | 28.3 MiB | -98.9% |
| 32,768 | forward+backward | 12.91 ms | 4.26 ms | -67.0% | 3,846.5 MiB | 1,310.5 MiB | -65.9% |

The rounded results reproduce on both cards and with reversed execution order.

### GLM-5.3 projector width 30,720

| Sequence | Metric | Before | After | Change |
|---:|---|---:|---:|---:|
| 8,192 | forward peak | 960.0 MiB | 310.0 MiB | -67.7% |
| 32,768 | forward p50 | 8.62 ms | 1.91 ms | -77.8% |
| 32,768 | forward peak | 3,840.0 MiB | 28.3 MiB | -99.3% |
| 32,768 | forward+backward p50 | 19.26 ms | 6.02 ms | -68.7% |
| 32,768 | forward+backward peak | 5,767.8 MiB | 1,951.8 MiB | -66.2% |

### Profiler

| Variant | `ConcatD` | `aclnnCat` | `Cast` |
|---|---:|---:|---:|
| baseline | 4 | 2 | 9 |
| patched | 0 | 0 | 9 |

The full feature concatenation disappears without adding a dtype/layout copy
for the contiguous production input.

## Training validation

Matched 20-step single-rank A/B:

- every logged loss, supervision count, top-1/top-5 metric matched exactly;
- exported model SHA-256 matched exactly;
- step p50 was `0.167 -> 0.164 s` and p95 `0.172 -> 0.169 s`.

A real two-rank FSDP2 mesh on physical NPU 7 and 8 completed 20 steps per arm.
Supervision patterns matched; numerical differences stayed within the larger
variation measured between two independent baseline runs.

No whole-step memory reduction is claimed: matched allocator sampling showed
`26,539.7 MiB` for both variants because model and optimizer state dominate.

## Tests

Core related suites: `250 passed`.

Broader regression: `535 passed, 1 CUDA-only skip`.

Coverage includes output equality, input and parameter gradients, BF16/FP16/
FP32 inputs, BF16/FP32 weights, contiguous and non-contiguous inputs, invalid
rank/width, the real DSpark entry point, DSV4-DSpark inheritance, and the
retained per-layer path.

## Scope and risks

- Benefit is scoped to the DSpark-family context projection.
- DFlash, DFlash2, Domino, and SpecOPD still use their existing list call
  sites.
- Strided inputs retain a layout copy and save less: 48.9% peak reduction at
  32K width 20,480.
- Captured GLM-5.3 replay remains unmeasured; the training A/B uses the
  available real Qwen3-8B DSpark saved-feature store.
- AI assistance was used. A human submitter must review every changed line,
  rerun tests, and recheck duplicate work before submission.
