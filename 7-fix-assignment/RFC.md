# [RFC] Long-context block-drafter training: explicit memory tiers and integration contract

## Summary

verl-SpeCo already has several independently useful memory optimizations for
block drafter training: loss replay, activation checkpointing, context-feature
reuse, and shared RoPE tables. The remaining question is not merely "how do we
make one loss projection smaller?" It is how these mechanisms compose, what
each one is responsible for, and when block sequence parallelism (#185) becomes
mandatory.

This RFC proposes an explicit long-context memory hierarchy for
DFlash/DFlash2, with measurable acceptance gates from 8k through the target
262k limit. It does **not** replace #185: #185 owns the block-level Ulysses
algorithm. This RFC owns the integration contract, capacity boundaries, and
rollout order between checkpointing and SP.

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

## Goals

1. Define which memory optimization owns which resource boundary.
2. Preserve exact loss/gradient semantics for the existing non-SP paths.
3. Make the transition from checkpoint-only to checkpoint+SP explicit rather
   than conflating them under "long-sequence support".
4. Provide an acceptance matrix that uses optimizer-step peak, not only
   forward/backward microbenchmarks.
5. Keep DFlash2 selector/TV work compatible with #181 and keep attention
   changes compatible with #173 ownership.

## Non-goals

- Do not define a second block-Ulysses algorithm competing with #185.
- Do not replace #173's NPU native attention/GQA fusion.
- Do not change DFlash/DFlash2 loss arithmetic in this RFC.
- Do not require on-demand RoPE generation for the first implementation.
- Do not claim direct BF16 model invocation as a supported production path.

## Memory tiers

### Tier 0: baseline

- Full loss projection/logits retained through backward.
- Full backbone activations retained.
- No context-feature reuse.
- Always available and remains the numerical reference.

### Tier 1: loss replay

- Recompute vocabulary projection and the objective once during backward.
- Expected to help high active-row / high-vocabulary workloads.
- At long context with few active rows, whole-step peak may remain unchanged.
- Must preserve D-PACE denominators, selector gradients, and diagnostics.

### Tier 2: activation checkpoint

- Recompute decoder-layer activations during backward.
- Inspiration/source: SpecForge's existing `DraftBackbone` checkpoint path
  (`specforge/modeling/draft/backbone.py`) and its model-level
  `gradient_checkpointing_enable/disable` contract
  (`specforge/modeling/draft/pretrained.py`). Both use
  `use_reentrant=False` and checkpoint the layer call while passing module
  inputs and layer kwargs as positional arguments.
- SpeCo implementation: `verl_speco/models/dflash/modeling_dflash.py` adds the
  same wrapper contract to `DFlashDraftModel`, default-off. The training
  backend enables it through
  `enable_drafter_gradient_checkpointing` / `enable_gradient_checkpointing`.
  This is DFlash-specific adaptation, not a copy of #173's native-attention
  fusion and not part of #185's Ulysses implementation.
- Measured whole-step savings: 5.48 GiB at 32k, 4.18 GiB at 64k, 8.45 GiB at
  128k before considering the fixed optimizer floor.
- Should remain default-off until production A/B and convergence tests.
- May be combined with Tier 1, but the RFC does not promise additive peak
  savings: at larger contexts the checkpointed backbone becomes the bound.

### Tier 3: context-feature reuse and shared RoPE

- Avoid duplicate context-feature concatenation: 1.6 GiB at 32k, 3.2 GiB at
  64k.
- Share one model-level RoPE table: 1.0 GiB fixed resident saving, bitwise
  equal outputs/gradients.
- These are independent, low-risk optimizations and should land on their own
  ownership paths (#215 and a separate RoPE PR).

### Tier 4: block Ulysses/SP (#185)

- Required for the full 262k training window on one node.
- Owns q/kv all-to-all, head redistribution, block ownership, halo handling,
  and SP loss/metrics semantics.
- Must compose with Tiers 1-3, but does not need to reuse their implementation.

## Integration contract with #185

This RFC recommends that #185 expose an explicit backend capability rather
than infer support from `use_ulysses_sp`:

```python
class BlockDrafterLongContextCapability:
    supports_loss_replay: bool
    supports_activation_checkpoint: bool
    supports_block_ulysses: bool
```

The trainer should select capability tiers explicitly. In particular, a
backend that supports checkpointing but not SP must not silently accept
`ulysses_sequence_parallel_size > 1`, and a backend with SP must not silently
disable checkpointing.

## DFlash/DFlash2 ownership boundaries

### Existing SpecForge reference

SpecForge already applies independent loss-chunk replay and backbone
activation checkpointing:

- loss execution uses `checkpoint(...)` per chunk when execution is split;
- `DraftBackbone` checkpoints each decoder layer with
  `use_reentrant=False`;
- the model-level enable/disable methods propagate the switch to all
  `DraftBackbone` submodules.

The SpeCo replay work adapts those existing mechanisms to the DFlash code
layout and NPU behavior. It should cite SpecForge as prior art rather than
describe either mechanism as a new algorithm.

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
| 262k / 32 | checkpoint vs SP implementation | must complete and preserve symbols |

The 262k row is the release gate for claiming full trained-context support.
Until #185 lands, the project should describe support as "up to the measured
single-device boundary" rather than "262k supported."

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
