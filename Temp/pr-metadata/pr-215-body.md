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

Isolated context projection on Ascend A3 (`Ascend910_9382`), with batch size 1,
contiguous BF16 features, BF16 projector weights, and a feature width of
20,480. Each arm used 3 warmups and 20 synchronized iterations. Extra peak is
the peak allocated memory during the projector call minus allocated memory
immediately before it.

| Sequence length | Projection forward extra peak, before -> after | Projection forward p50, before -> after |
| ---: | ---: | ---: |
| 8,192 | 640.0 -> 8.1 MiB | 1.60 -> 0.46 ms |
| 32,768 | 2,560.0 -> 28.3 MiB | 5.73 -> 1.33 ms |

A separate 8K profiler run showed `ConcatD` decreasing from 4 calls to 0 and
`aclnnCat` from 2 to 0, with the same `Cast` count.

## Tests

The PR branch was replayed onto current `main` at `a079b42` without changing
the patch semantics:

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

Current-main replay verified 670 passed and 1 accelerator-only skip for the
target set, plus 394 passed and 1 skip for the additional batch-preparation /
SWA / SpecOPD / DFlash2 / Domino set. DSpark and DSV4 backend suites on the
reviewed tree reported 136 and 54 passed.

Coverage includes exact output, input-gradient, and projection and normalization
parameter-gradient equivalence, strided input, invalid shapes, the original
Tensor reaching DSpark `forward`, and backward through the DSV4-DSpark training
entry point.

## Related work

The open-PR search found no implementation of this projector input reuse. #173
covers vocabulary loss, DDP communication, and backbone operator fusion. #162
adds a GLM-5.3 MLA draft backbone. This PR removes the redundant input
concatenation in regular DSpark training.

AI assistance was used in preparing the change and tests.
