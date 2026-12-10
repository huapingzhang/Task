# DFlash and DFlash2 can fail on BF16 cross-entropy assignment outside autocast

## Summary

`DFlashTrainingModel.forward` writes the per-token cross-entropy (CE) tensor
into a loss grid with a boolean mask. The grid inherits the dtype of the
per-token training weight mask, while the CE result follows the backend's
autocast and operator behavior. PyTorch indexed assignment requires both
tensors to have the same dtype. DFlash2 inherits this CE path.

The standalone trainer wraps the model call in BF16 autocast. Direct model
calls can hit the mismatch without that context.

## Confirmed CPU reproduction

On PyTorch 2.10.0+cpu, the following reproduces the dtype flow at the failing
assignment using BF16 hidden states and output-head weights. Run it as written
to see the error, then set `enabled=True` to see the original assignment
succeed.

```python
import torch
import torch.nn.functional as F

hidden = torch.ones((3, 8), dtype=torch.bfloat16)
head = torch.ones((16, 8), dtype=torch.bfloat16)
label_mask = torch.ones(3, dtype=torch.bfloat16)

with torch.autocast("cpu", dtype=torch.bfloat16, enabled=False):
    flat_weights = torch.tensor([True, False, True]).float() * label_mask
    active_mask = flat_weights > 0
    loss_per_token = torch.zeros_like(flat_weights)
    active_logits = F.linear(hidden[active_mask], head)
    active_loss = F.cross_entropy(
        active_logits, torch.tensor([1, 2]), reduction="none"
    )
    active_loss = torch.where(
        torch.isfinite(active_loss), active_loss, torch.zeros_like(active_loss)
    )
    loss_per_token[active_mask] = active_loss
```

| CPU autocast | Destination dtype | CE dtype | Assignment |
| --- | --- | --- | --- |
| Disabled | FP32 | BF16 | `Index put requires the source and destination dtypes match` |
| Enabled | FP32 | FP32 | Succeeds |

On upstream commit `f1edc5f`, the [weight mask starts in FP32 and supplies the
grid dtype](https://github.com/verl-project/verl-SpeCo/blob/f1edc5fc9acaf6c34c8747388ac14eb621c258c6/verl_speco/backends/dflash_trainer_backend.py#L770-L847).
The [CE result is assigned directly into the
grid](https://github.com/verl-project/verl-SpeCo/blob/f1edc5fc9acaf6c34c8747388ac14eb621c258c6/verl_speco/backends/dflash_trainer_backend.py#L917-L947).

## Reported Ascend failure

A direct DFlash2 training-model call on `A3-syn-35` (Ascend
`910_9382`, `torch_npu 2.10.0.post7`, CANN 9.2) used Qwen3.8-27B-DFlash2
weights, a Qwen3.8-27B target head, BF16 synthetic target features, and
preselected anchors. The run without autocast reported this error at the same
assignment. The run with trainer-equivalent BF16 autocast succeeded.

```text
loss_per_token[active_mask] = active_loss
RuntimeError: _index_put_impl_: aclnnIndexPutImpl failed
Tensor selfRef expected dtype is DT_BFLOAT16 but found DT_FLOAT.
```

The error reports the reverse dtype pairing from the CPU reproduction. The
exact commit and the dtypes of `flat_weights`, `active_logits`,
`loss_per_token`, and `active_loss` immediately before the NPU assignment
still need to be captured to explain that result.

## Proposed fix and validation

Cast the diagnostic values at the write site. Keep `active_loss` in its
original dtype for the weighted training loss.

```python
loss_per_token[active_mask] = active_loss.to(loss_per_token.dtype)
```

The explicit cast passed the CPU operator-level check with and without
autocast, including backward. Add a model-level regression with BF16 inputs
and weights that checks the training loss, per-position loss sums and counts,
and backward. Cover full-vocabulary CE for DFlash and DFlash2, restricted and
sampled CE for DFlash, and D-PACE where supported. Repeat the BF16 runs with
and without autocast on Ascend and CUDA. DSpark and Domino have similar writes
in separate forward implementations and need their own dtype checks.
