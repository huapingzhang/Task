# [BugFix][Standalone] Persist the active DSpark-family loss recipe in checkpoints

Fixes #197

## What this PR does / why we need it

Standalone DSpark training applies launcher overrides to the live training
model. When starting from an existing drafter checkpoint, exported metadata
could retain stale loss coefficients from the source checkpoint.

This change now:

- resolves the live recipe through direct access, `module`, `_orig_mod`,
  `draft_model`, and nested combinations;
- requires a complete recipe, ignores partial values, rejects conflicting
  wrappers, and clearly warns when source metadata must be retained;
- covers DSpark, DSV4-DSpark, Domino, and DFlash2 according to the fields each
  backend actually exports, including direct `save_pretrained()` exports;
- updates the top level, backend-specific nested object, and compatible
  `dflash_config` entries consistently;
- resolves the recipe before constructing the draft config, covering both
  standalone finalization and direct `save_pretrained()` export paths;
- preserves unrelated source metadata.

## Review feedback addressed

- Added `_orig_mod`, nested wrapper, cyclic-container, partial-recipe, and
  conflicting-recipe coverage.
- No longer silently falls back for a DSpark-family live recipe that cannot be
  resolved; export logs a warning that source metadata is being retained.
- Domino/DFlash2 `loss_decay_gamma` now follows the live training model in both
  standalone checkpoint finalization and direct `build_model()` exports.
- Nested `dflash_config` and variant metadata are kept consistent.
- Fixed the underlying `DSparkConfig.to_dict()` stale-source behavior.
- Added coverage for a missing source config and direct `save_pretrained()`.
- Synchronized an existing `dflash_config` in the sidecar before it is written,
  covering the case where DSpark source metadata already contains L1/CE values.
- Added a direct-export regression for both Domino and DFlash2 that calls
  `build_model()` followed by `save_pretrained()`.

## Duplicate-work check

This updates the existing #198 rather than opening a second implementation.
No other open PR in `verl-project/verl-SpeCo` implements the same checkpoint
recipe synchronization.

## Does this PR introduce a user-facing change?

Exported standalone and direct `save_pretrained()` checkpoint metadata now
report the loss coefficients used by the active training run for DSpark,
DSV4-DSpark, Domino, and DFlash2. When the live recipe cannot be resolved,
standalone export explicitly warns that source metadata was retained.

## How was this patch tested?

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q tests/unit/test_draft_training_loop.py
# 186 passed

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q \
  tests/integration/test_dspark_trainer_backend.py \
  tests/integration/test_dsv4_dspark_trainer_backend.py
# 170 passed

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q \
  tests/integration/test_domino_backend_contract.py \
  tests/integration/test_dflash2_backend_contract.py
# 58 passed
```

Also passed:

```bash
ruff check <changed implementation files>
ruff format --check <changed implementation files>
python -m py_compile <changed files>
git diff --check
```

The patch was applied to a clean detached worktree at PR head `075ceaf`; all
targeted patch-application and regression tests passed again. The 186-test
full file run was completed before the final two-review fixes; after those
fixes, all 34 affected standalone cases, all 170 DSpark/DSV4 tests, and all 58
Domino/DFlash2 contract tests passed.

## AI assistance

AI assistance was used to implement the review fixes, extend tests, and prepare
this patch. The human submitter must review every changed line and run the
relevant tests before updating the PR.
