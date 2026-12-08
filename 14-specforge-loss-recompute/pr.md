# feat(drafter): support SpecForge-style loss recomputation

### What does this PR do?

Adds opt-in chunked vocabulary-projection and loss recomputation for
DFlash-family drafters, reducing real Qwen3-8B DSpark training-step peak by
3,049.4 MiB (11.9%) for a long-anchor workload on Ascend NPU 14 and 15.

## Summary

Previously the full `[rows, vocabulary]` logits projection and FP32 loss
intermediates stayed live until backward.

This change ports SpecForge's execution model:

- split the vocabulary projection and objective evaluation into row chunks;
- replay each chunk during backward;
- accumulate numerators and denominators across chunks;
- restore fixed whole-set denominators, D-PACE, and adaptive-LK statistics
  exactly once;
- preserve accuracy and selector diagnostics without retaining the full
  differentiable logits tensor;
- apply to DFlash, DFlash2, DSpark, and DSV4-DSpark;
- optionally checkpoint DFlash-family decoder layers independently.

The default remains the original full-loss path.

## Configuration

```yaml
actor_rollout_ref:
  rollout:
    drafter:
      training:
        loss_recompute: true
        loss_chunk_size: 128
        loss_recompute_min_rows: 1792
        enable_drafter_gradient_checkpointing: false
```

`loss_recompute_min_rows` avoids fixed replay-frame overhead on small batches.
For the measured Qwen3-8B vocabulary, 896 rows regressed by 223.6 MiB, while
1,792 rows saved 815.1 MiB.

## Measured benefit

Environment: Qwen3-8B target, local five-layer DSpark checkpoint, real frozen
`torch_shard` features, BF16, one sample with 1,925 supervised tokens,
512 anchors, block size 7, full-vocabulary CE/L1, learning rate 0.

### Real training step

| NPU | Mode | Backward peak | Training time |
|---:|---|---:|---:|
| 14 | full | 25,721.9 MiB | 2.029 s |
| 14 | recompute | 22,672.5 MiB | 2.165 s |
| 15 | full | 25,721.9 MiB | 1.872 s |
| 15 | recompute | 22,672.5 MiB | 2.064 s |

Peak reduction is 3,049.4 MiB (11.9%) on both devices.

All runs reported identical:

```text
loss=2.5694 top1=0.0406 top5=0.1115 accept=1.0539
```

### Vocabulary-projection crossover

Qwen vocabulary 151,936, hidden 4,096, BF16, 128-row chunks:

| NPU | Rows | Full peak | Recompute peak | Reduction |
|---:|---:|---:|---:|---:|
| 14 | 3,584 | 7,094.0 MiB | 2,449.2 MiB | 4,644.8 MiB / 65.5% |
| 15 | 3,584 | 7,094.0 MiB | 2,449.2 MiB | 4,644.8 MiB / 65.5% |
| 14 | 1,792 | 3,264.3 MiB | 2,449.2 MiB | 815.1 MiB |

The 896-row case is below the automatic useful range and is disabled by the
default threshold.

## Correctness

Focused regression:

```text
523 passed, 8 skipped
```

Coverage includes:

- CPU and NPU value/gradient equivalence;
- decoder-layer replay;
- DSpark chunk denominators and adaptive LK;
- L1/confidence behavior;
- DFlash2 selector gradients with chunked no-grad projection;
- DFlash accuracy diagnostics after releasing full logits;
- DSV4-DSpark;
- packed owned-window training;
- config overlays and the default-off contract.

The real one-step A/B was repeated after the final diagnostics fix on both
NPU 14 and 15, with identical peaks and metrics.

## Patch verification

Both deliverables pass `git apply --check` against a clean
`verl-project/verl-SpeCo@bad93cf` worktree. The mailbox patch series also
applies with `git am`.

## Scope and risks

- Benefit is loss-phase memory and long-sequence capacity, not throughput.
- The real A/B is one deterministic optimizer step, not a converged training
  run.
- Multi-rank FSDP2 long-run behavior is not included in the reported A/B.
- Small batches remain on the original path.
- Domino currently retains its specialized whole-block forward and is not
  enabled by this setting.
- AI assistance was used. A human submitter must review every changed line,
  rerun tests, and recheck duplicate work before submission.
