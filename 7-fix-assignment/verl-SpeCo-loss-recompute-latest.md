# feat(drafter): add long-context loss and backbone recomputation

## Summary

DFlash/DFlash2 drafter training retains two large sets of intermediates until
backward: the `[supervised_rows, vocab]` projection/logits and FP32 loss
intermediates, plus the decoder-backbone activation graph.

Long sequences and large anchor counts retain both simultaneously, forcing
smaller batches or context windows and increasing OOM risk. Real DFlash2
profiling at 64k context / 128 anchors showed the draft backbone retaining
about 12.2 GiB and the backward stage peaking at 16,002 MiB. Bounding the
vocabulary loss alone is therefore insufficient.

Public `verl-SpeCo/main` at
`5351d596ae47e42ecbba06abf7dbfb6ceec7715f` has neither loss chunk
recomputation nor a decoder-layer checkpoint API. This proposal adds both for
DFlash and DFlash2, keeping them opt-in and preserving the existing full-loss
path by default.

## Proposal

### Loss chunk replay

- Split vocabulary projection and objective execution into flattened-row
  chunks.
- Recompute each selected chunk during backward.
- Accumulate the original numerators and denominators across chunks.
- Preserve D-PACE, adaptive LK, selector metrics, per-token losses, and
  diagnostics.
- Reproduce top-1/top-5 diagnostics with no-grad projections so releasing the
  differentiable logits does not remove metrics.
- Disable replay below `loss_recompute_min_rows` to avoid fixed checkpoint frame
  overhead on small batches.

DFlash2's selector projection is also chunked. Selector inputs remain detached
from the backbone, preserving its auxiliary-objective gradient contract.

### Backbone activation checkpoint

- Checkpoint every DFlash decoder layer with the non-reentrant API.
- Recompute layer activations during backward.
- Bypass checkpointing in eval or no-grad mode.
- Preserve the original non-checkpoint path as the default and numerical
  reference.

This follows SpecForge's separation between loss-chunk replay and
`DraftBackbone` activation replay. It is a port/adaptation, not a new
checkpointing algorithm.

### Configuration

```yaml
actor_rollout_ref:
  rollout:
    drafter:
      training:
        loss_recompute: true
        loss_chunk_size: 128
        loss_recompute_min_rows: 1792
        enable_drafter_gradient_checkpointing: true
```

Both features remain disabled by default and are independent. The backend does
not infer them from sequence length or free memory. An explicit long-context
preset is a follow-up after production optimizer-step validation.

## Applicability and limitations

Applicable:

- DFlash/DFlash2 full-vocabulary CE, restricted CE, and sampled CE;
- DFlash2 candidate-selector projection;
- training with gradients enabled;
- CPU/CUDA/NPU single-rank execution and later FSDP2/DDP validation.

Not covered:

- Domino's specialized whole-block objective; only a separately validated
  backbone checkpoint may be considered later;
- DSpark and DSV4-DSpark trainer wiring; DSV4-DSpark keeps
  `DSPARK_RECOMPUTE`;
- eval/no-grad memory savings;
- native attention/GQA fusion owned by #173;
- direct BF16 model calls that bypass trainer autocast;
- full 262k capacity: a deterministic 256k / 32-anchor single-card run still
  OOMs, so sequence/context parallelism remains necessary.

## Expected benefit

These are planning estimates from the current real-weight DFlash2 profile, not
throughput promises.

| Context / anchors | Expected peak saving | Relative |
| --- | ---: | ---: |
| 32k / 256 | about 5.5 GiB | before optimizer floor |
| 64k / 128 | about 4.2 GiB | about 22.5% |
| 128k / 64 | about 8.5 GiB | about 25.3% |

After a real 32k AdamW step, parameter, gradient, and optimizer state become the
fixed floor; expected end-to-end saving falls to about 0.4 GiB. At 64k and 128k,
backbone activations remain the binding constraint.

Expected cost is approximately one additional draft-backbone forward spread
through backward:

- 64k: about 0.5-0.7 s per step;
- 128k: about 1.0-1.4 s per step.

Actual cost depends on context/block geometry, cold start, allocator state, and
shared-device contention.

## Correctness

Real-weight 64k / 128 and 128k / 64 tests ran two full arms followed by two
checkpoint arms. Loss was identical across all arms, and same-mode repeated
gradients were bitwise equal.

| Context | Max absolute difference | Relative L2 | Cosine similarity |
| --- | ---: | ---: | ---: |
| 64k | 0.00244140625 | 0.35% | 0.99999410 |
| 128k | 0.015625 | 0.43% | 0.99999078 |

The proposed NPU gate is maximum absolute difference at most `0.015625`,
relative L2 at most `0.5%`, and cosine similarity at least `0.99999`.
CPU/CUDA retain bitwise output and gradient parity requirements.

With non-reentrant `early_stop=True`, replay may invoke pre-hooks again and the
final layer may not run every post-hook. Tests validate this observable
contract rather than requiring identical hook counts.

## Impact

- Default behavior is unchanged while both switches are off.
- The change trades memory for time by adding one backbone-forward equivalent.
- Loss replay and backbone checkpoint can be enabled independently; their peak
  savings are not guaranteed to be additive.
- Existing D-PACE, adaptive LK, selector, confidence, and diagnostic semantics
  remain part of the compatibility contract.
- Explicit long-context presets should not enable the features until
  optimizer-step A/B and convergence checks finish.

## Validation

On public `5351d596`, the candidate head is `db44df9a` and tree is `7af6cb57`.

- Focused loss/backend suite: `46 passed`.
- Full affected regression: `464 passed, 1 skipped`; one Gloo test initially hit
  an occupied dynamic port (`EADDRINUSE`) and passed in isolation.
- Candidate patch `git am` on a clean `5351d596` worktree reproduces tree
  `7af6cb57`.

Before landing, run production optimizer-step A/B at 64k / 128 and 128k / 64
with fixed seeds and anchors. Report per-rank peak, step time, gradient norm,
and first-step/steady-state differences. Cover FSDP2/DDP and packed documents
when claiming production relevance.

## Relationship to existing work

- #174 owns a DSpark fused-loss path; this proposal targets DFlash/DFlash2.
- #181 changes DFlash2 TV/selector and shared auxiliary-loss semantics, so the
  branches require a semantic rebase rather than a textual merge.
- #185 owns block Ulysses/SP and full 262k capacity.
- #215 changes the DFlash context-feature input API; until it lands, both list
  and concatenated-Tensor inputs remain supported.
- No competing open implementation for the same DFlash/DFlash2 recomputation
  contract was found in the checked public state.

## Follow-up plan

1. Keep the combined implementation as one PR because its diff is reviewable in
   one change.
2. Add production optimizer-step A/B and convergence evidence.
3. Rebase over #181 and #215, then rerun combined DFlash2 and context-feature
   regressions.
4. Coordinate attention/mask work with #173.
5. Evaluate Domino backbone checkpoint and DSpark reuse separately.
6. Complete full 262k through #185 and validate checkpoint + SP together.
