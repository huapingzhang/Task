# fix(dflash): keep per-token loss assignment dtype-safe on Ascend NPU

## Summary

On Ascend NPU with BF16 model weights and BF16 inputs, calling the production
`DFlashTrainingModel.forward` without an externally active BF16 autocast
context fails while assigning the per-token CE result into the loss grid:

```text
loss_per_token[active_mask] = active_loss
RuntimeError: _index_put_impl_: aclnnIndexPutImpl failed
Tensor selfRef expected dtype is DT_BFLOAT16 but found DT_FLOAT.
```

The current production trainer wraps its model call in
`torch.amp.autocast(device_type=device_name, dtype=torch.bfloat16)`, so the
standard trainer path can mask the mismatch. Direct model calls, integration
tests, profiling harnesses, or future non-autocast backends can fail.

This issue is independent from loss-recompute execution and RoPE/context
feature reuse.

## Reproduction

Observed on the current machine (`A3-syn-35`), Ascend 910B / 910_9382,
`torch_npu 2.10.0.post7`, CANN 9.2:

- DFlash2 weights: `/mnt/weight/Qwen3.8-27B-DFlash2`
- DFlash2 target head: `/mnt/weight/Qwen3.8-27B`
- BF16 model and BF16 synthetic target features
- selected anchors supplied explicitly
- no outer autocast
- `DFlashTrainingModel.forward(...)` invoked directly

The failure occurred at:

```text
verl_speco/backends/dflash_trainer_backend.py:935
loss_per_token[active_mask] = active_loss
```

Actual stack:

```text
dflash_trainer_backend.py:935 in forward
_index_put_impl_
aclnnIndexPutImpl
Tensor selfRef expected dtype is DT_BFLOAT16 but found DT_FLOAT.
```

The same path succeeded under the trainer-equivalent BF16 autocast context,
which is why the issue has not blocked the current standalone trainer.

## Current bad code

```python
flat_weights = weight_mask.view(-1)
loss_per_token = torch.zeros_like(flat_weights)

# ...

active_logits = F.linear(active_hidden, lm_head_weight)
active_loss = F.cross_entropy(
    active_logits, ce_targets, reduction="none"
)

loss_per_token[active_mask] = active_loss
```

Relevant source locations:

- `verl_speco/backends/dflash_trainer_backend.py`
  - `loss_per_token = torch.zeros_like(flat_weights)`: line 877 in the replay
    branch; line 847 in the PR215 base.
  - `active_loss = F.cross_entropy(...)`: line 917 / 998 in the replay branch;
    line 917 in the PR215 base.
  - `loss_per_token[active_mask] = active_loss`: line 1042 in the replay
    branch; line 935 in the PR215 base.

The same pattern also exists in:

- `verl_speco/backends/dspark_trainer_backend.py`, around
  `loss_per_token = torch.zeros_like(flat_weights)` and
  `loss_per_token[active_mask] = active_loss`;
- `verl_speco/backends/domino_trainer_backend.py`, assigning `final_ce` into
  `loss_per_token`.

Those paths should be checked with the same non-autocast BF16 NPU contract
before changing them, because DSpark and Domino may enter through different
eligibility branches.

## Root cause

The indexed destination and source have different inferred dtypes:

- `loss_per_token` follows the training weight mask (BF16 here);
- `F.cross_entropy(..., reduction="none")` may return FP32 on the effective
  NPU path;
- CPU/CUDA index assignment converts the source implicitly;
- current NPU `aclnnIndexPutImpl` requires the exact destination/source dtype.

The correctness contract of the loss grid is not explicit today. Relying on
autocast's incidental dtype behavior leaves direct and future integrations
vulnerable.

## Minimal fix to evaluate

Make the loss-grid contract explicit. Prefer either:

```python
loss_per_token = torch.zeros_like(flat_weights, dtype=torch.float32)
loss_per_token[active_mask] = active_loss.float()
```

or, if BF16 diagnostics are required for capacity:

```python
loss_per_token[active_mask] = active_loss.to(loss_per_token.dtype)
```

The FP32 grid is safer for CE, D-PACE, per-position loss sums, and metrics;
the BF16 grid preserves less precision but avoids a larger diagnostic tensor.
Choose one contract and apply it consistently at all sources that write the
grid.

## Required validation

1. CPU, CUDA, and Ascend NPU with BF16 model and BF16 inputs.
2. Both with and without an outer BF16 autocast.
3. DFlash and DFlash2 full-vocabulary CE.
4. D-PACE enabled and disabled.
5. Restricted and sampled CE.
6. Loss, top-1/top-5 diagnostics, per-position loss and denominator parity
   against the current trainer path.
7. Regression proving an indexed destination and source have the same dtype
   before assignment.

## Community status

No open PR or RFC found for this exact DFlash NPU dtype mismatch. #181 changes
DFlash/DFlash2 TV and the auxiliary-loss call contract but retains the indexed
loss-grid assignment. #207/#208 modify LK and denominator semantics, not this
dtype boundary. The current loss-replay branch also retains the assignment and
should be fixed on its final rebased base.

## Why this is a real bug, not only a benchmark problem

The default trainer currently masks it with autocast, but:

- model-level callers and integration tests do not necessarily use autocast;
- autocast policy can change by device/backend;
- the code has no explicit FP32/BF16 loss-grid invariant;
- the same assignment pattern exists in DFlash-family sibling backends.

The bug should remain independently documented even after the profiling script
is adjusted to use the trainer's exact autocast context.
