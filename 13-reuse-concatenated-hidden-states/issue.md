# Reuse concatenated hidden states in DSpark context projection

## Problem

The DSpark training batch already stores selected target-layer features as one
tensor shaped `[batch, context_tokens, feature_width]`.

`DSparkTrainerBackend.compute_loss` splits this tensor into per-layer views,
then `DFlashDraftModel.extract_context_feature` concatenates the same views in
the same order before the linear projection. The redundant concatenation
allocates a full feature buffer whose size grows with sequence length.

For contiguous BF16 input, batch 1, and width 20,480, the removed allocation is
320 MiB at 8K tokens and 1.25 GiB at 32K tokens.

## Proposal

Allow `DFlashDraftModel.extract_context_feature` to accept either:

- a three-dimensional concatenated tensor whose final dimension equals
  `fc.in_features`; or
- the existing list of per-layer tensors.

Pass the DSpark batch tensor directly from the regular training path. Keep the
dtype conversion, linear projection, RMSNorm, FSDP2 boundary, supervision,
losses, and anchors unchanged.

The list path remains available for SpecOPD and callers with separately
collected layers. DSV4-DSpark inherits the DSpark entry point and has explicit
coverage.

## Current coverage

The first patch covers DSpark and DSV4-DSpark. DFlash, DFlash2, Domino, and
SpecOPD retain their existing list call sites until separately validated.

## Evidence

At 32K BF16 width 20,480, projection forward peak falls from 2,560.0 to
28.3 MiB and p50 from 5.73 to 1.33 ms on physical NPU 7 and 8. Profiling shows
`ConcatD 4 -> 0` and `aclnnCat 2 -> 0`, with the `Cast` count unchanged.

The real two-rank FSDP2 A/B completed 20 steps with matched supervision
patterns. Whole-step peak was unchanged because model and optimizer state
dominated it.

## Requested review

- Confirm that accepting a Tensor at the shared projector boundary is
  appropriate for DSpark-family training.
- Review the focused DSpark and DSV4-DSpark call-site changes.
- Decide whether a captured GLM-5.3 feature replay is required before merge.
