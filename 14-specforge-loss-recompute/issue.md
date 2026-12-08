# Support SpecForge-style loss recomputation for long-sequence drafter training

## Problem

DFlash-family training retains full `[rows, vocabulary]` logits and FP32 loss
intermediates until backward.

For 512 DSpark anchors with block size 7, training produces 3,584 supervised
rows. With the Qwen3-8B vocabulary of 151,936 tokens, this projection and its
backward graph become the dominant long-sequence loss-phase allocation even
after the decoder backbone is activation-checkpointed.

## Proposal

Port SpecForge's chunked loss execution to verl-SpeCo:

- split vocabulary projection and objective evaluation into row chunks;
- replay each chunk during backward;
- merge numerators and denominators across chunks;
- preserve whole-set reductions, D-PACE, adaptive LK statistics, and metrics;
- cover DFlash, DFlash2, DSpark, and DSV4-DSpark;
- provide an independent decoder-layer activation-replay option.

The feature is opt-in. `loss_recompute=true` requires
`loss_chunk_size > 0`; `loss_recompute_min_rows` bypasses the replay frame on
small batches where its fixed cost outweighs the saved logits buffers.

## Evidence

Real Qwen3-8B DSpark one-step A/B on physical NPU 14 and 15:

| Mode | Backward peak | Training time, NPU 14 | Training time, NPU 15 |
|---|---:|---:|---:|
| full | 25,721.9 MiB | 2.029 s | 1.872 s |
| recompute | 22,672.5 MiB | 2.165 s | 2.064 s |

Peak decreases by 3,049.4 MiB (11.9%) on both cards. Loss, top-1/top-5,
per-position accuracy, and acceptance length are identical.

At the Qwen3-8B vocabulary geometry and 3,584 rows, projection peak falls from
7,094.0 to 2,449.2 MiB, a 65.5% reduction, on both cards.

This is a memory/capacity optimization. The measured short sequence is slower
with recomputation; no throughput improvement is claimed.

## Requested review

- Review the reduction contract and chunk replay boundaries.
- Review the `torch_npu` checkpoint-form selection.
- Review metric preservation after releasing differentiable logits.
- Decide whether a longer multi-step and multi-rank benchmark is required
  before merge.
