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

Environment: A3 / `Ascend910_9382`, physical NPU 7 and 8, Python 3.12.13,
PyTorch 2.10.0, torch_npu 2.10.0.post7, CANN through `npu-smi` 26.1.1.
Measurements used isolated processes, batch 1, three warmups and 20
synchronized iterations. The projector weights and features are BF16 in the
main matrix; each input has five context layers.

The measurement isolates `DFlashDraftModel.extract_context_feature` on a
64-hidden-size test projector. It excludes the target model, losses, attention
and optimizer. The baseline calls `split` and then the existing list path; the
patched arm passes the same contiguous tensor directly.

The `Extra peak` column is the per-iteration process allocator extra peak:
`max_memory_allocated` after the measured call minus `memory_allocated` after
peak reset and synchronization, sampled by
`scripts/benchmark_projection.py`. It is not the allocator's absolute resident
memory and it is not whole-step training peak. For the 32K forward row,
`2,560.0 -> 28.3 MiB` is exactly the projector-forward extra peak. The removed
contiguous BF16 `cat` buffer alone is `1 x 32,768 x 20,480 x 2 = 1.25 GiB`.
The measured baseline extra peak is larger than that single `cat` because the
stage also creates the BF16-to-projection-dtype output and projection temporary
buffers; the `2,531.75 MiB` peak difference therefore must not be described as
only the size of `torch.cat`.

### Main projector width 20,480

| Sequence | Direction | p50 before | p50 after | Change | Extra peak before | Extra peak after | Peak change |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8,192 | forward | 1.60 ms | 0.46 ms | -71.2% | 640.0 MiB | 8.1 MiB | -98.7% |
| 32,768 | forward | 5.73 ms | 1.33 ms | -76.8% | 2,560.0 MiB | 28.3 MiB | -98.9% |
| 32,768 | forward+backward | 12.91 ms | 4.26 ms | -67.0% | 3,846.5 MiB | 1,310.5 MiB | -65.9% |

The rounded results reproduce on both cards and with reversed execution order.
The measurements do not add profiler overhead: profiler traces were collected
in separate 8K runs.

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
That figure is the maximum rank-local per-step training peak observed in the
two-rank Qwen3-8B DSpark A/B. It is separate from the isolated projector
measurement and must not be presented as a whole-step gain.

## Reproduction

Base revision: `199729adfd28c73aa5249fc15f9729c59801753b`.

The final patch SHA-256 is
`40b82accf1adf0ebc334d2d800292cada7f95b713a0ee63188571b663b81986a`.
It applies with `git am` to that revision. Ascend measurements were
initially collected on `bad93cf865255f8f8f34ae6bf869cf46d2ae64c1`; the
projector implementation is unchanged by the later upstream training changes.

The main 32K projector row can be reproduced with:

```bash
ASCEND_RT_VISIBLE_DEVICES=7 PYTHONPATH="$PWD" \
  python scripts/benchmark_projection.py \
  --repo "$PWD" --physical-npu 7 --variant baseline \
  --seq-len 32768 --width 20480 --hidden-size 64 \
  --num-context-layers 5 --dtype bf16 --weight-dtype bf16 \
  --layout contiguous --direction forward \
  --warmup 3 --iterations 20 --output baseline.json

# Apply the patch in a second clean checkout, then run with --variant patched.
```

Raw paired measurements, ordered A/B runs and both physical devices are under
`results/raw/`; the aggregation is `results/projection-summary.json` and
`.csv`. The profiler command is `scripts/run_profiler.sh`; its compact result is
`results/profiler/evidence-summary.json`. Training commands, device limits and
exact 20-step configuration are in `scripts/run_training_ab.sh` and
`scripts/run_training_memory_ab.sh`. Raw logs are under `results/training/` and
`results/training-memory-matched/`.

The baseline 8K profiler trace has four `ConcatD` kernels over five
`[1,8192,4096]` BF16 inputs and two `aclnnCat` entries. The patched trace has
zero of each; `Cast` remains nine in both.

## Tests

Final CPU-related suites:
`214 passed, 1 skipped` in a clean checkout with the final patch applied. The
skip is
`test_dflash_flex_attention.py::test_logged_short_gqa_shape_forward_and_backward`,
which
requires CUDA/Triton. Command:

```bash
python -m pytest -q -rs \
  tests/integration/test_dspark_trainer_backend.py \
  tests/integration/test_dsv4_dspark_trainer_backend.py \
  tests/integration/test_dflash2_backend_contract.py \
  tests/integration/test_domino_backend_contract.py \
  tests/unit/test_dspark_hidden_layout.py \
  tests/unit/test_dflash_flex_attention.py
```

The focused new tests are `12 passed`; they cover BF16/FP16/FP32 inputs,
BF16/FP32 weights, Tensor/list output, input gradients, exact `fc.weight.grad`
and `hidden_norm.weight.grad`, and a Tensor path that fails if `torch.cat` is
called. DSpark and DSV4-DSpark `compute_loss` receive the original concatenated
batch tensor and complete backward. Invalid rank and width fail with the
expected projector shape.

Local verification used temporary `sitecustomize` stubs for optional
`tensordict` and `peft` imports because this CPU container could not reach
PyPI. The stubs affect only test imports; neither package is imported by the
changed production path. A submitter should rerun these commands in the normal
dependency environment.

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

## Duplicate-work check

The last successful open-PR audit was on 2026-12-04. It inspected all 21 then-open
PRs and found no implementation of this DSpark projector-input reuse.

[#173](https://github.com/verl-project/verl-SpeCo/issues/173) tracks DSpark
backbone/NPU work, not this redundant `split -> cat` input boundary.
The 2026-12-04 audit recorded
[#162](https://github.com/verl-project/verl-SpeCo/pull/162) as limited to
`extract_context_feature` in a separate candidate-lattice backend, not this
DSpark training input path. Its current title and contents could not be
refreshed here. This patch changes no candidate generation, attention,
backbone kernels, or losses; it only accepts the batch's already concatenated
context features and retains the list contract.

The current container cannot reach GitHub, so an immediate live recheck of open
PRs was not possible on 2026-12-09. The human submitter must repeat the
open-PR and issue searches from the contribution guide immediately before
submission.
