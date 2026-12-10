# PR #198 信息更新

## 标题

```text
[BugFix][Standalone] Keep DSpark-family checkpoint metadata consistent
```

## 正文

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
- validates recipe values before the first backend `float()` conversion and
  again on every direct or standalone serialization path;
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

Domino synchronizes `loss_decay_gamma` whenever it exports a `dflash_config`
block, including when the source block omitted that alias. DFlash2 continues to
export only `loss_decay_gamma` as its compatible loss field.

### Numeric validation

All live recipe values are validated before numeric conversion and again during
direct or standalone serialization:

- booleans, `NaN`, infinities, and non-numeric objects are rejected;
- `ce_loss_alpha` and `l1_loss_alpha` must be finite and non-negative;
- `loss_decay_gamma` must be finite; finite negative values remain valid and
  preserve the legacy behavior where only `gamma > 0` enables decay;
- numeric strings such as `"4.0"` are accepted and normalized to numbers;
- explicit `0` and `0.0` values are preserved.

Invalid values fail closed instead of producing non-standard checkpoint JSON
such as `{"__float__": "NaN"}`.

### Confidence topology

For DSpark and DSV4-DSpark, standalone export synchronizes the active topology
to both the runtime config and training sidecar:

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
- Added fail-closed validation for non-finite, negative weight, boolean,
  non-numeric, and invalid string values.
- Validation now runs before backend `float()` conversion, so launch-time bool
  values cannot silently become `0.0` or `1.0`.
- Direct `save_pretrained()` now rejects a non-finite gamma instead of emitting
  transformers' special-float encoding.
- Preserved compatible finite negative gamma values.
- DSpark-family export warns instead of silently retaining source metadata when
  a complete live recipe cannot be resolved.
- Domino and DFlash2 `loss_decay_gamma` follows the live training model in both
  standalone finalization and direct `build_model()` exports.
- Domino direct and standalone exports now both add a missing
  `dflash_config.loss_decay_gamma` alias.
- Nested `dflash_config` and backend-specific variant metadata are kept
  consistent.
- Fixed the stale-source behavior in `DSparkConfig.to_dict()`.
- Added coverage for missing source config and direct
  `build_model()` -> `save_pretrained()` exports.
- Synchronized DSpark/DSV4 confidence topology in the flat config, dedicated
  variant, runtime config, and training sidecar.
- Added direct-export regressions for DSpark, DSV4-DSpark, Domino, and DFlash2.
- Added coverage for explicit `false` / `0.0` values and source checkpoints that
  omit or provide a non-dict dedicated DSpark variant.

## Duplicate-work check

This updates the existing #198 rather than opening a second implementation.
No other open PR in `verl-project/verl-SpeCo` implements the same checkpoint
recipe synchronization.

## Does this PR introduce a user-facing change?

Exported standalone and direct `save_pretrained()` checkpoint metadata now
report the loss coefficients and DSpark confidence-head topology used by the
active training run. Invalid live recipe values now fail the export instead of
writing non-standard or unsafe JSON metadata. When a complete live recipe
cannot be resolved, standalone export explicitly warns that source metadata was
retained.

## How was this patch tested?

CPU regression suites:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q tests/unit/test_draft_training_loop.py
# 205 passed

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q \
  tests/integration/test_dspark_trainer_backend.py \
  tests/integration/test_dsv4_dspark_trainer_backend.py
# 178 passed

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q \
  tests/integration/test_domino_backend_contract.py \
  tests/integration/test_dflash2_backend_contract.py
# 62 passed
```

Ascend NPU validation was also run on an idle Ascend910 device with
`ASCEND_RT_VISIBLE_DEVICES=0`:

- the DSpark NPU regression test passed;
- a real DSpark forward ran on `npu:0`;
- the NPU model completed `save_pretrained()` and reloaded with the expected
  loss and confidence metadata;
- a finite negative gamma (`-1.0`) remained unchanged through NPU forward and
  direct export;
- standalone runtime config and training sidecar recorded the same active loss
  recipe and confidence topology;
- explicit zero values survived the export path.

Additional validation:

```bash
ruff format --check <changed implementation files>
python -m py_compile <changed files>
git diff --check
```

The complete patch was applied to a clean checkout of base commit `bad93cf`;
all 14 changed files matched the tested worktree exactly. Focused post-apply
regressions then passed (`20`, `2`, and `3` tests).

## Patch footprint

```text
14 files changed, 1538 insertions(+), 108 deletions(-)
```
