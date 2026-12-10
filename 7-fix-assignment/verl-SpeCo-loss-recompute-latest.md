# [RFC] Loss and backbone recomputation for long-context DFlash training

## Motivation

DFlash/DFlash2 drafter training retains two large sets of intermediates until
backward:

1. the `[supervised_rows, vocab]` projection, logits, and FP32 loss
   intermediates;
2. decoder-backbone activations for every layer.

This is manageable for short sequences and small batches. Long-context training
with many anchors retains both sets simultaneously, which:

- reduces the feasible batch, anchor count, or context window;
- increases OOM risk;
- forces users to lower effective token count to avoid OOM.

With real DFlash2 weights at 64k context / 128 anchors:

| Component | Time | Allocator peak role |
| --- | ---: | --- |
| draft backbone | 638 ms | retains about 12.2 GiB |
| backward stage | 624 ms | stage peak 16,002 MiB |
| context projection | 129 ms | 4.5 GiB transient |
| CE + selector | 114 ms | about 0.7 GiB peak increase |
| attention mask | 50 ms | about 0.26 GiB above context |

Bounding the vocabulary loss alone is therefore insufficient; backbone
activations are also a major long-context constraint.

## Proposal

Port SpecForge's recomputation approach and expose two independent, opt-in
mechanisms for DFlash/DFlash2:

1. **loss chunk replay**
   - split vocabulary projection and objective execution into row chunks;
   - recompute each chunk during backward and accumulate numerators and
     denominators;
   - preserve D-PACE, adaptive LK, selector, and diagnostics semantics.

2. **decoder-layer activation checkpoint**
   - checkpoint every DFlash decoder layer with the non-reentrant API;
   - recompute layer activations during backward;
   - bypass automatically in eval/no-grad mode.

Configuration to enable:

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

The default configuration remains off and preserves current behavior. The
backend does not infer the switches from sequence length or free memory.

### Scope

This RFC defines recomputation for the DFlash family, covering both mechanisms
above:

- DFlash: loss chunk replay and decoder-layer activation checkpointing,
  including switch wiring, loss/gradient parity, and eval/no-grad bypass;
- DFlash2: the same two mechanisms plus candidate-selector projection chunking
  and preservation of the selector/auxiliary-objective gradient contract;
- the default full-loss and non-checkpoint paths remain available and form the
  numerical reference;
- both mechanisms are independently configurable, so users can enable either or
  both.

Domino's specialized whole-block objective, DSpark/DSV4-DSpark trainer wiring,
and a second sequence-parallel algorithm are outside this RFC. DSV4-DSpark
continues to use its existing `DSPARK_RECOMPUTE` behavior.

## Expected benefit

These are planning estimates from the current real-weight DFlash2 profile, not
throughput promises.

### Memory

| Context / anchors | Expected peak saving | Relative |
| --- | ---: | ---: |
| 32k / 256 | about 5.5 GiB | before optimizer floor |
| 64k / 128 | about 4.2 GiB | about 22.5% |
| 128k / 64 | about 8.5 GiB | about 25.3% |

After a real 32k AdamW step, parameter, gradient, and optimizer state become the
fixed floor; expected end-to-end saving falls to about 0.4 GiB. At 64k and 128k,
backbone activations remain the binding constraint.

### Time

Expected cost is approximately one additional draft-backbone forward:

- 64k: about 0.5-0.7 s/step;
- 128k: about 1.0-1.4 s/step.

The actual cost depends on context/block geometry, cold start, allocator state,
and shared-device contention.

## Impact

### Correctness

Real-weight 64k/128 and 128k/64 tests ran two full arms followed by two
checkpoint arms:

- loss was identical across all arms;
- same-mode repeated gradients were bitwise equal;
- full-vs-checkpoint differences remained at BF16 scale.

| Context | Max absolute | Relative L2 | Cosine similarity |
| --- | ---: | ---: | ---: |
| 64k | 0.00244140625 | 0.35% | 0.99999410 |
| 128k | 0.015625 | 0.43% | 0.99999078 |

Proposed NPU gate:

- maximum absolute difference at most `0.015625`;
- relative L2 at most `0.5%`;
- cosine similarity at least `0.99999`.

CPU/CUDA still require bitwise output and gradient parity.

### Performance and behavior

- Default behavior is unchanged while both switches are off.
- The feature trades memory for time by adding one backbone-forward equivalent.
- Loss replay and backbone checkpoint can be enabled independently; peak savings
  are not guaranteed to be additive.
- The explicit long-context preset should not auto-enable the feature until
  optimizer-step A/B and convergence validation finish.

### Community and compatibility

Latest checked state:

- #173: open DSpark NPU optimization issue, not the same DFlash loss replay;
- #174: open DSpark fused-loss PR with disjoint backend ownership;
- #181: open DFlash2 TV/selector PR; the shared trainer contract needs
  coordination before claiming conflict-free composition;
- #185: open Ulysses SP RFC with no implementation PR, still the owner of full
  262k capacity;
- #215: open context-feature reuse PR; independent, but it changes the DFlash
  context-feature input API.

This RFC does not introduce a competing SP algorithm or replace #173's
attention/GQA fusion. Combining with #181 requires a semantic rebase rather
than a textual merge.
