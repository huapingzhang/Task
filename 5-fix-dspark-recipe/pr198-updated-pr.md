# PR #198 信息更新建议

## 建议标题

```text
[BugFix][Standalone] Keep DSpark-family checkpoint recipe metadata consistent
```

## 建议正文

```markdown
Fixes #197

## What this PR does / why we need it

Standalone DSpark-family training applies launcher overrides to the live
training model. When starting from an existing drafter checkpoint, exported
metadata could retain stale loss coefficients or an obsolete confidence-head
topology from the source checkpoint.

This change keeps checkpoint provenance consistent with the active training
run:

- resolves the live loss recipe through direct access, `module`, `_orig_mod`,
  `draft_model`, and nested combinations;
- requires a complete loss recipe, ignores partial values, rejects conflicting
  wrappers, and warns when source metadata must be retained;
- covers DSpark, DSV4-DSpark, Domino, and DFlash2 according to the fields each
  backend actually exports;
- synchronizes the active loss recipe and DSpark confidence-head topology in
  the flat config, backend-specific variant, and compatible `dflash_config`;
- resolves the live recipe before constructing the draft model, covering both
  standalone finalization and direct `save_pretrained()` export;
- preserves unrelated source metadata and explicit `false` / `0.0` values.

## Export contract

### Loss recipe

DSpark and DSV4-DSpark write the complete active recipe to the top level and
their dedicated variant:

- `ce_loss_alpha`
- `l1_loss_alpha`
- `loss_decay_gamma`

For a compatible `dflash_config`:

- `loss_decay_gamma` is always synchronized;
- `l1_loss_alpha` and `ce_loss_alpha` are updated only when already present;
- unrelated fields such as `target_layer_ids` are preserved.

Domino and DFlash2 continue to synchronize only `loss_decay_gamma`.

### Confidence topology

For DSpark and DSV4-DSpark, standalone export now synchronizes the active
topology to both the runtime config and training sidecar:

- `enable_confidence_head`
- `confidence_head_alpha`
- `confidence_head_with_markov`

This prevents a source checkpoint that disabled the head from making vLLM skip
an already-trained confidence head. Explicit `false` and `0.0` values still
override stale source values.

Direct `save_pretrained()` and standalone finalization use shared synchronization
rules for DSpark so the two export paths cannot diverge.

## Review feedback addressed

- Added `_orig_mod`, nested wrapper, cyclic-container, partial-recipe, and
  conflicting-recipe coverage.
- DSpark-family export warns instead of silently retaining source metadata when
  a complete live recipe cannot be resolved.
- Domino and DFlash2 `loss_decay_gamma` follows the live training model in both
  standalone finalization and direct `build_model()` exports.
- Nested `dflash_config` and backend-specific variant metadata are kept
  consistent.
- Fixed the stale-source behavior in `DSparkConfig.to_dict()`.
- Added coverage for missing source config and direct
  `build_model()` -> `save_pretrained()` exports.
- Synchronized DSpark/DSV4 confidence topology in the flat config, dedicated
  variant, runtime config, and training sidecar.
- Added direct-export regressions for DSpark, DSV4-DSpark, Domino, and DFlash2.
- Added coverage for explicit `false` / `0.0` values and source checkpoints that
  omit the dedicated DSpark variant.

## Duplicate-work check

This updates the existing #198 rather than opening a second implementation.
No other open PR in `verl-project/verl-SpeCo` implements the same checkpoint
recipe synchronization.

## Does this PR introduce a user-facing change?

Exported standalone and direct `save_pretrained()` checkpoint metadata now
report the loss coefficients and DSpark confidence-head topology used by the
active training run. When the live recipe cannot be resolved, standalone export
explicitly warns that source metadata was retained.

## How was this patch tested?

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q tests/unit/test_draft_training_loop.py
# 192 passed

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q \
  tests/integration/test_dspark_trainer_backend.py \
  tests/integration/test_dsv4_dspark_trainer_backend.py
# 175 passed

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q \
  tests/integration/test_domino_backend_contract.py \
  tests/integration/test_dflash2_backend_contract.py
# 58 passed
```

The patch was also applied to a clean checkout at PR head `01919fd`; the
post-application focused regressions passed (`47`, `7`, and `2` tests across the
standalone, DSpark/DSV4, and Domino/DFlash2 suites).

Also passed:

```bash
ruff format --check <changed implementation files>
python -m py_compile <changed files>
git diff --check
```

`ruff check` on whole existing files still reports pre-existing repository lint
findings outside this patch's changed lines. The new synchronization logic was
kept within the existing module conventions and formatted successfully.

## Final patch footprint

Expected after pushing the patch:

```text
13 files changed, 1195 insertions(+), 128 deletions(-)
```

The review-fix patch itself changes 5 files:

- `verl_speco/models/dspark/configuration_dspark.py`
- `verl_speco/trainer/draft_training_loop.py`
- `tests/integration/test_dspark_trainer_backend.py`
- `tests/integration/test_dsv4_dspark_trainer_backend.py`
- `tests/unit/test_draft_training_loop.py`

## AI assistance

AI assistance was used to implement the review fixes, extend tests, and prepare
this patch. The human submitter must review every changed line and run the
relevant tests before updating the PR.
```
