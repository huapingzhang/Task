# [RFC] Add opt-in backbone activation checkpointing for block drafters

## Summary


verl-SpeCo currently has opt-in loss replay for DFlash/DFlash2, which bounds
the `[active_rows, vocab]` projection/logit lifetime. Real-weight profiling
shows that at long context the remaining whole-step peak is usually the
draft-backbone activation graph, not the vocabulary projection.

This RFC proposes an opt-in decoder-layer activation checkpoint, modeled on
SpecForge's existing `DraftBackbone` checkpointing and validated on DFlash2.
It is independent of loss replay and of block Ulysses (#185). This RFC does
**not** define a second sequence-parallel algorithm: #185 continues to own
q/kv all-to-all, block ownership, halo handling, and SP loss/metrics semantics.

## Motivation

Real-weight profiling at 64k context / 128 anchors shows:

| Component | Time | Allocator peak role |
| --- | ---: | --- |
| draft backbone | 638 ms | retains ~12.2 GiB |
| backward | 624 ms | step peak ~16.0 GiB |
| context projection | 129 ms | 4.5 GiB transient |
| CE + selector | 114 ms | ~0.7 GiB peak increase |
| attention mask | 50 ms | ~0.26 GiB above context |

Vocabulary replay is therefore not the main whole-step lever at this
anchor/context ratio. Backbone activation lifetime is.

The measured modes separate cleanly:

| Context / anchors | Full | Replay | Backbone checkpoint | Replay + checkpoint |
| --- | ---: | ---: | ---: | ---: |
| 32k / 256 | 15,080 MiB | 12,694 MiB | 9,473 MiB | 9,473 MiB |
| 64k / 128 | 18,996 MiB | 18,996 MiB | 14,716 MiB | 14,716 MiB |
| 128k / 64 | 34,183 MiB | 34,182 MiB | 25,525 MiB | 25,525 MiB |

After a real AdamW step at 32k, optimizer state raises the checkpoint peak to
about 14,682 MiB; at 64k and 128k, backbone activations remain the binding
constraint. This demonstrates that a single "recompute enabled" switch is not
a sufficient long-context contract.

At 256k / 32 anchors, backbone checkpointing still OOMs while allocating
another 8.13 GiB with only 4.25 GiB free. The target model supports 262k
positions, so this is a training-capacity limit, not a model-architecture
limit.

## Proposal

Add a default-off switch on the DFlash-family draft model. The default
configuration does not enable backbone checkpointing:

```yaml
actor_rollout_ref:
  rollout:
    drafter:
      training:
        enable_drafter_gradient_checkpointing: false
```

Operators can opt in explicitly:

```yaml
actor_rollout_ref:
  rollout:
    drafter:
      training:
        enable_drafter_gradient_checkpointing: true
```

The implementation should:

1. Declare `supports_gradient_checkpointing = True` and a model-level
   `gradient_checkpointing` flag on `DFlashDraftModel`.
2. Implement `gradient_checkpointing_enable/disable`, accepting only
   `use_reentrant=False`, matching SpecForge's `DraftPreTrainedModel` contract.
3. Wrap each decoder-layer call in `torch.utils.checkpoint.checkpoint`.
4. Pass module inputs and layer kwargs as positional checkpoint inputs so a
   layer keyword such as `use_reentrant` cannot be consumed by checkpoint.
5. Recompute normally in training with gradients enabled, and bypass
   automatically in evaluation/no-grad mode.
6. Preserve the existing non-checkpoint path as the default and numerical
   reference.

This switch is independent of loss replay. Either mechanism may be enabled
alone or together, and neither silently changes the other's contract.

### Backbone coverage

`DFlash2DraftModel`, `DominoDraftModel`, and `DSparkDraftModel` inherit the
same `DFlashDraftModel.forward` decoder-layer loop. The model-level checkpoint
implementation therefore applies to:

- DFlash;
- DFlash2;
- Domino backbone;
- DSpark backbone.

The replay patch wires the switch in the DFlash, DFlash2, and Domino build
methods. DSpark needs the same enable call in its `build_model`. DSV4-DSpark
does not use this decoder-layer loop: it replaces the backbone in a custom
`forward` and already has a separate `DSPARK_RECOMPUTE` checkpoint gate.

This RFC's measured checkpoint A/B is DFlash2-only. DFlash, Domino, DSpark,
and the existing DSV4-DSpark checkpoint path need separate memory A/B runs;
their measured savings must not be inferred from DFlash2.

DSV4-DSpark currently reads `DSPARK_RECOMPUTE` directly in the model. Its
separate switch should eventually be normalized to the same backend API without
silently changing its default.

Reference implementation scope:

- `verl_speco/models/dflash/modeling_dflash.py`;
- `verl_speco/backends/dflash_trainer_backend.py`;
- optional configuration wiring in the DFlash2, Domino, and DSpark backend
  builders;
- focused unit tests for bitwise output/gradient parity and checkpoint-call
  count;
- no changes to any drafter's loss arithmetic.

The checkpoint feature is not DFlash/DFlash2-only at the model/backbone level.
The existing loss-replay implementation is DFlash/DFlash2-first, and the
DFlash2 measurements below are the concrete validation used for this RFC.
DSpark and Domino need backend wiring plus their own A/B evidence before the
project claims measured savings for those algorithms. DSV4-DSpark already
owns a separate checkpoint switch and must be evaluated independently.

## Non-goals

- Do not define a second block-Ulysses algorithm competing with #185.
- Do not replace #173's NPU native attention/GQA fusion.
- Do not change DFlash/DFlash2 loss arithmetic in this RFC.
- Do not require on-demand RoPE generation for the first implementation.
- Do not claim direct BF16 model invocation without autocast as a supported
  production path.

## Why backbone checkpointing

### Baseline

- Full loss projection/logits retained through backward.
- Full backbone activations retained.
- No context-feature reuse.
- Always available and remains the numerical reference.

### Existing loss replay

- Recompute vocabulary projection and the objective once during backward.
- Expected to help high active-row / high-vocabulary workloads.
- At long context with few active rows, whole-step peak may remain unchanged.
- Must preserve D-PACE denominators, selector gradients, and diagnostics.

### Proposed activation checkpoint

- Recompute decoder-layer activations during backward.
- Measured whole-step savings: 5.48 GiB at 32k, 4.18 GiB at 64k, 8.45 GiB at
  128k before considering the fixed optimizer floor.
- Should remain default-off until production A/B and convergence tests.
- May be combined with loss replay, but the RFC does not promise additive peak
  savings: at larger contexts the checkpointed backbone becomes the bound.
- The savings above are measured on DFlash2. DFlash, Domino, and DSpark inherit
  the same decoder-layer loop but must be benchmarked separately because their
  layer counts, attention variants, and non-backbone losses differ.
  DSV4-DSpark has a custom backbone and its own checkpoint switch.

### Independent optimizations

- Avoid duplicate context-feature concatenation: 1.6 GiB at 32k, 3.2 GiB at
  64k.
- Share one model-level RoPE table: 1.0 GiB fixed resident saving, bitwise
  equal outputs/gradients.
- These are independent, low-risk optimizations and should land on their own
  ownership paths (#215 and a separate RoPE PR).

### Block Ulysses/SP (#185)

- Required for the full 262k training window on one node.
- Owns q/kv all-to-all, head redistribution, block ownership, halo handling,
  and SP loss/metrics semantics.
- Must compose with checkpointing and loss replay, but does not need to reuse
  their implementation.

## Combination contract

The trainer should keep these switches independent:

| Capability | Config | Owner |
| --- | --- | --- |
| loss replay | `loss_recompute`, `loss_chunk_size` | existing replay PR |
| backbone activation checkpoint | `enable_drafter_gradient_checkpointing` | this RFC |
| block Ulysses SP | `ulysses_sequence_parallel_size > 1` | #185 |

A backend that supports checkpointing but not SP must continue to fail closed
when SP > 1. A backend that implements SP must not silently disable
checkpointing. The combinations must be tested explicitly rather than inferred
from one aggregate "long context enabled" flag.

## DFlash/DFlash2 ownership boundaries

### Duplicate-work check

Checked verl-SpeCo on 2026-12-10:

- no open PR or issue was found that implements decoder-layer activation
  checkpointing for the shared block-drafter backbone;
- #185 is an open Ulysses RFC with no implementation PR, and it owns a
  different mechanism;
- #173 is an open NPU attention/fusion plan, whose backbone work is native
  attention/GQA fusion rather than activation replay;
- #181 owns DFlash2 TV/selector contracts and does not implement this feature.

The mechanism already exists in SpecForge, so this RFC is a port/adaptation
rather than a request to invent a new checkpoint algorithm. The public SpeCo
PR should link this duplicate audit and cite the SpecForge implementation.

### Existing SpecForge reference

SpecForge already applies independent loss-chunk replay and backbone
activation checkpointing:

- loss execution uses `checkpoint(...)` per chunk when execution is split;
- `DraftBackbone` checkpoints each decoder layer with
  `use_reentrant=False`;
- the model-level enable/disable methods propagate the switch to all
  `DraftBackbone` submodules.

SpecForge uses `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`
inside `DraftBackbone.run_next_layer`; its `DraftPreTrainedModel` exposes
`supports_gradient_checkpointing`, `gradient_checkpointing_enable`, and
`gradient_checkpointing_disable`. SpeCo adapts that contract to
`DFlashDraftModel`: the private/normal layer call is replayed, and the switch
is guarded by training mode and grad-enabled state. This is adaptation to a
different model-input layout, not a new checkpoint algorithm.

The reference implementation should cite SpecForge directly and avoid claiming
that decoder-layer activation checkpointing itself was invented by SpeCo.

### #173

Owns NPU native attention/GQA and fused projection work. Dense-mask or attention
changes in this RFC remain blocked until #173 defines its interface. This RFC
should only profile and report mask peak/time.

### #181

Owns DFlash2 TV/selector contracts and target-hidden enrichment. Shared
CE/selector/diagnostic projection must wait for #181, because selector
`ce|tv` semantics cannot be frozen independently.

### #185

Owns block Ulysses. This RFC should not implement an alternate SP path.

### #215

Owns Tensor context-feature reuse. The DFlash call-site extension belongs to
#215, not to this RFC.

## Acceptance matrix

Every row must report:

- loss and per-position loss;
- gradients (parity to baseline);
- forward, backward, optimizer time;
- peak allocated HBM after optimizer step;
- CE/LK/TV/selector/confidence diagnostic parity where enabled.

Minimum contexts:

| Context / anchors | Modes | Required comparison |
| --- | --- | --- |
| 8k / 64 | full, replay, checkpoint, replay+checkpoint | loss/grad parity, latency |
| 32k / 256 | same four | optimizer-step peak |
| 64k / 128 | same four | high active-row projection tradeoff |
| 128k / 64 | same four | capacity + latency |
| 262k / 32 | checkpoint vs SP implementation | SP must complete; checkpoint alone is not a 262k claim |

The full-context release gate belongs to #185. This RFC's activation-checkpoint
PR can land earlier once its parity and memory gates pass.

For the first activation-checkpoint PR, the minimum gate is narrower:

- checkpointed and baseline outputs are bitwise equal;
- every parameter gradient is present/absent in the same places and bitwise
  equal where present;
- checkpoint is invoked exactly once per decoder layer;
- registered module forward hooks still run as expected;
- eval/no-grad bypass does not invoke checkpoint;
- backend switch maps to the model-level enable/disable API;
- DFlash2 selector and any enabled auxiliary objective retain their existing
  gradient contract.

## Verification plan

1. Keep the current real-weight/synthetic-input profile as the model-execution
   baseline.
2. Add one real target-hidden feature regression, even if its natural sequence
   is short, to verify data/model contracts.
3. Run a true optimizer-step A/B on the final replay base with:
   - identical effective tokens;
   - fixed seed;
   - one-step and multi-step loss/grad checks;
   - FSDP2 or DDP enabled when claiming production relevance.
4. Repeat SP tests with packed documents and verify no cross-document leakage.
5. Report per-rank peak, not aggregate memory only.

## Rollout order

1. Land current DFlash loss replay after rebasing over #181.
2. Submit context-feature reuse extension on #215.
3. Submit shared RoPE as an independent, bitwise-equivalent PR.
4. Land default-off backbone checkpointing with production optimizer-step
   evidence.
5. Implement #185 block Ulysses using SpecForge's merged design.
6. Profile and integrate #173 attention fusion.
7. Revisit shared CE/selector/diagnostic projection after #181 stabilizes.

The activation-checkpoint RFC can land before #185. Full 262k support should
be tracked separately and must not be blocked on combining both features into
one PR.

## Open questions

1. Should checkpointing be auto-enabled when optimizer-step peak exceeds a
   configured memory budget, or remain strictly opt-in?
2. Should the first SP implementation support only uniform block counts, or
   include zig-zag load balancing immediately?
3. Does the trainer need separate controls for activation checkpointing and
   loss replay when both are enabled, or one combined "long-context profile"?
4. How should validation and best-checkpoint selection interact with SP loss
   reductions?

## Evidence

- `reports/long-sequence-profiling-20261210.md`
- `reports/optimization-priority-after-long-sequence.md`
- `reports/candidate-priority-master.md`
- `reports/ecosystem-and-long-sequence-audit.md`
- SpeCo #173, #181, #185, #215
- SpecForge #1289 (merged block Ulysses), #1332 (open global-head-visibility
  correctness follow-up)
