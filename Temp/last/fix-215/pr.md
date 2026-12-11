# [trainer] refactor: reuse concatenated context features in DSpark

### What does this PR do?

Lets regular DSpark training pass the batch's already concatenated context
features straight to the shared DFlash projector instead of splitting them into
per-layer views and concatenating them again.

## Summary

The DSpark training batch already contains selected target-layer features in
projection order. The trainer currently splits the batch into per-layer views
to call the shared DFlash projector, which then concatenates the same views in
the same order. With batch size 1, 32K tokens, and a BF16 feature width of
20,480, that concatenation allocates and copies a 1.25 GiB buffer.

This change:

- lets `DFlashDraftModel.extract_context_feature` accept a concatenated Tensor
  alongside the existing per-layer list;
- validates Tensor rank and input width;
- keeps the shared dtype conversion, Linear, and RMSNorm;
- passes the original batch Tensor from the regular DSpark training entry
  point;
- keeps the projector inside the existing wrapped `forward`;
- keeps the list path for existing callers.

DSV4-DSpark inherits the same entry point and has an explicit backward
regression test. DFlash, DFlash2, and Domino can adopt the Tensor path through
their shared training entry point in a follow-up.

Related RFC: #214.

## Projector microbenchmark

Isolated context projection on Ascend A3 (`Ascend910_9382`), with Python
3.12.13, PyTorch 2.10.0, torch_npu 2.10.0.post7, CANN 26.1.1, batch size 1,
contiguous BF16 features, BF16 projector weights, and a feature width of
20,480. The baseline arm calls the existing `split` + list path; the patched
arm passes the same contiguous tensor directly. Each arm used 3 warmups and 20
synchronized iterations. Extra peak is the peak allocated memory during the
projector call minus allocated memory immediately before it.

These numbers were measured on `bad93cf865255f8f8f34ae6bf869cf46d2ae64c1`;
`extract_context_feature` is unchanged between that commit and the PR base.

| Sequence length | Projection forward extra peak, before -> after | Projection forward p50, before -> after |
| ---: | ---: | ---: |
| 8,192 | 640.0 -> 8.1 MiB | 1.60 -> 0.46 ms |
| 32,768 | 2,560.0 -> 28.3 MiB | 5.73 -> 1.33 ms |

The nominal removed BF16 `cat` buffer is `1 x 32,768 x 20,480 x 2 = 1.25 GiB`.
The measured baseline extra peak is larger than that single buffer, so the
`2,560.0` MiB row should not be read as the size of one contiguous `cat`
allocation. The headline is the projector-stage peak reduction, not a
whole-step training-memory reduction.

A separate 8K profiler run showed `ConcatD` decreasing from 4 calls to 0 and
`aclnnCat` from 2 to 0, with the same `Cast` count.

## Tests

The PR is rebased onto current `main` at `04229dcc` (the original PR base was
`f1edc5f`); the only follow-up change is in the DSV4-DSpark backward test
(correct anchor keys plus a guard that fails if anchor sampling runs). Run the
target set with:

```bash
PYTHONPATH="$PWD:/root/work/verl" \
VERL_SPECO_UPSTREAM_ROOT=/root/work/verl \
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python -m pytest -q \
  tests/integration/test_dspark_trainer_backend.py \
  tests/integration/test_dsv4_dspark_trainer_backend.py \
  tests/integration/test_dflash2_backend_contract.py \
  tests/integration/test_domino_backend_contract.py \
  tests/integration/test_specopd_forward.py \
  tests/unit/test_dspark_hidden_layout.py \
  tests/unit/test_dflash_flex_attention.py
```

Current-main replay collected 291 tests in that target set and reported
`290 passed, 1 skipped`; the skip is the accelerator-only
`test_logged_short_gqa_shape_forward_and_backward`. The DSpark and
DSV4-DSpark backend suites report `139 passed` and `54 passed` respectively.

The additional batch-preparation / draft-SWA / SpecOPD / DFlash2 / Domino set:

```bash
PYTHONPATH="$PWD:/root/work/verl" \
VERL_SPECO_UPSTREAM_ROOT=/root/work/verl \
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python -m pytest -q \
  tests/unit/test_standalone_batch_prepare.py \
  tests/unit/test_draft_swa.py \
  tests/integration/test_specopd_forward.py \
  tests/integration/test_dflash2_backend_contract.py \
  tests/integration/test_domino_backend_contract.py
```

collected 405 tests and reported `404 passed, 1 skipped`; the skip is the
CUDA pin-memory prerequisite.

Coverage includes exact output, input-gradient, and projection and normalization
parameter-gradient equivalence, strided input, invalid shapes, the original
Tensor reaching DSpark `forward`, preselected anchors reaching the wrapped
`forward`, and backward through the DSV4-DSpark training entry point. The
DSV4-DSpark backward test pins its anchors through
`preselected_anchor_positions` / `preselected_anchor_keep_mask` and fails if
the model falls back to `_sample_anchor_positions`.

## Related work

The open-PR search found no implementation of this projector input reuse. #173
covers vocabulary loss, DDP communication, and backbone operator fusion. #162
adds a GLM-5.3 MLA draft backbone. This PR removes the redundant input
concatenation in regular DSpark training.

AI assistance was used in preparing the change and tests.
