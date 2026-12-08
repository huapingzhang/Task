# fix(standalone): preserve token-budget packed batches

## What this PR does / why we need it

Standalone file-store training currently supports fixed-sample batching only.
Adding token-budget packing without changing the trainer batch-preparation
contract would create two competing batching owners:

- the loader selects multiple samples under a padded-token budget;
- `prepare_training_batch_from_samples()` then samples that list again using
  `batch_size_per_gpu`, silently discarding valid packed samples.

This PR adds an explicit token-budget path and a matching training handoff:

- adds optional `feature_store.token_budget` and `token_block_size`;
- packs each rank's shuffled slice by padded feature-window length;
- rejects an individual sample that exceeds the budget;
- synchronizes the rank-local batch count via `ReduceOp.MIN`;
- passes `use_all_samples=True` from the standalone loop when token packing is
  enabled, so the trainer consumes every sample selected by the loader;
- accounts for materialized feature-window length instead of the full
  prompt+response replay length;
- preserves the historical fixed-sample path when `token_budget=0`.

Base revision: `bad93cf865255f8f8f34ae6bf869cf46d2ae64c1`.

## Minimal behavior change

Before a dedicated loader existed, a three-sample call with
`trainer.batch_size=1` retained one sample:

```text
sample_count 1
```

With token packing explicitly enabled, the same already-packaged row is passed
through unchanged:

```text
sample_count 3
```

## Duplicate-work check

No open or closed Issue/PR was found with searches for `token-budget`,
`token_budget`, `packed batch`, `multipack`, and `sample-count resampling`.
The change is intentionally separate from the existing JSONL sidecar, DSpark
checkpoint metadata, and LR-scheduler PRs.

## Does this PR introduce a user-facing change?

Yes, only when the user explicitly sets a positive
`feature_store.token_budget`. The default remains `0`, which preserves
fixed-sample batching and all existing resume fingerprints.

## How was this patch tested?

From a clean checkout of `bad93cf` with this patch applied:

```bash
PYTHONPATH="$PWD:$PWD/tests/integration" python -m pytest -q \
  tests/unit/test_draft_feature_loader_filters.py \
  tests/integration/test_dspark_trainer_backend.py
```

Result:

```text
143 passed
```

`git apply --check` passes on `bad93cf`, Python compilation passes, and
`git diff --check` is clean.

## Scope and limitations

- No claim is made that the minimum reproduction is a default-public-main
  failure: public main has no token-budget loader configuration. It proves the
  trainer half of the contract violation and motivates the loader/API addition.
- Resume fingerprints include the new loader fields automatically because
  `_FILE_LOADER_CONFIG_FIELDS` is derived from the dataclass.
- The patch does not change response generation, DSpark modeling, or vLLM
  serving.

## AI assistance

AI assistance was used to create the initial implementation, tests, and
documentation. A human submitter must review every changed line and run the
tests before submission.
