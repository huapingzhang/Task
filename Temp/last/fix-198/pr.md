Fixes #197.

## What this PR does / why it is needed

Standalone DSpark-family training applies launcher overrides to the live
training model. When training starts from an existing drafter checkpoint, the
exported metadata could retain stale loss coefficients, an obsolete
confidence-head topology, or stale training-only runtime knobs from that source
checkpoint.

This change keeps checkpoint provenance consistent with the active training
run:

- resolves the live loss recipe through direct attributes, `module`,
  `_orig_mod`, `draft_model`, and nested combinations;
- requires a complete loss recipe, ignores partial values, rejects conflicting
  wrappers, and warns instead of silently retaining source metadata;
- resolves training-only runtime metadata (`block_size`, `num_anchors`) from the
  live training model for DSpark, DSV4-DSpark, Domino, and DFlash2;
- validates recipe values before the first backend `float()` conversion and
  again during direct or standalone serialization;
- covers DSpark, DSV4-DSpark, Domino, and DFlash2 according to the fields each
  backend exports;
- synchronizes active loss coefficients in the flat config, backend-specific
  variant, and compatible `dflash_config` aliases;
- synchronizes DSpark confidence-head settings in the flat config, dedicated
  variant, runtime `config.json`, and training sidecar;
- resolves the live recipe before constructing the draft model, covering both
  standalone finalization and direct `save_pretrained()` export;
- lifts missing runtime, recipe, and confidence metadata from the dedicated
  variant when an older checkpoint stores it only there (DSpark, DSV4-DSpark,
  and Domino);
- preserves unrelated source metadata and explicit `false` / `0.0` values.

## Export contract

DSpark and DSV4-DSpark write the complete active recipe to the top level and
their dedicated variant:

- `ce_loss_alpha`
- `l1_loss_alpha`
- `loss_decay_gamma`

For a compatible `dflash_config`:

- `loss_decay_gamma` is always synchronized;
- `l1_loss_alpha` and `ce_loss_alpha` are updated only when already present;
- unrelated fields such as `target_layer_ids` are preserved;
- direct and standalone export use the same alias-update rules.

Domino synchronizes `loss_decay_gamma` whenever it exports a `dflash_config`
block, including when the source block omitted that alias. Direct Domino export
now also creates the serving block rather than omitting it. DFlash2 writes the
compatible gamma alias on export. When loading an older checkpoint with only
the nested gamma, DFlash2 intentionally keeps the legacy precedence and
default; this compatibility trade-off is documented in code and tests.

### Direct-export variant completeness

A fresh DSpark/DSV4 direct export can create its variant from scratch. The new
variant includes runtime fields such as `block_size`, Markov settings, head
settings, target-layer IDs, and the mask token rather than only loss and
confidence values.

Training-only runtime knobs are resolved from the live training model, not only
from the source checkpoint: backends persist the active `block_size` and
`num_anchors` on the draft config before `save_pretrained()`, and
`DSparkConfig.to_dict()` keeps the flat config and the dedicated variant in
sync for those runtime keys instead of letting the source JSON win. Standalone
finalization applies the same live values to the training sidecar, the runtime
flat config, and the backend-specific variant. For DFlash2 this includes the
pinned `block_size`, which the standalone runtime config previously could keep
from the source checkpoint even though the trainer used a different value.

The standalone finalizer also re-binds the variant reference after a missing
variant is created. The launcher target-layer migration runs earlier, so the
newly created variant is populated from the already-migrated flat config and
the final runtime write updates that same dict in `config.json` and
`speco_training_config.json`.

## Numeric validation

All live recipe values are validated before numeric conversion and again during
direct or standalone serialization:

- booleans, `NaN`, infinities, and non-numeric objects are rejected;
- `ce_loss_alpha` and `l1_loss_alpha` must be finite and non-negative;
- `loss_decay_gamma` must be finite; finite negative values remain valid and
  preserve the legacy behavior where only `gamma > 0` enables decay;
- numeric strings such as `"4.0"` are accepted and normalized to numbers;
- explicit `0` and `0.0` values are preserved.

Standalone export rejects bare `NaN` and `Infinity` JSON tokens. Direct loss
coefficient export rejects non-finite values before transformers can encode
special floats as objects. Direct `DFlashConfig.to_dict()` retains the existing
special-float serialization behavior for unrelated fields; this is explicitly
documented rather than silently changed.

## Confidence topology

For DSpark and DSV4-DSpark, standalone export synchronizes the active topology
to the runtime config and training sidecar:

- `enable_confidence_head`
- `confidence_head_alpha`
- `confidence_head_with_markov`

This prevents a source checkpoint that disabled the head from making the
runtime skip an already-trained confidence head. Explicit `false` and `0.0`
values still override stale source values. Shared helper calls filter
confidence updates to this supported key set.

## Review follow-up included

- Added `_orig_mod`, nested-wrapper, cyclic-container, partial-recipe, and
  conflicting-recipe coverage.
- Added fail-closed validation for non-finite, negative weight, boolean,
  non-numeric, and invalid string values.
- Validation runs before backend `float()` conversion.
- Preserved compatible finite negative gamma values.
- Added direct-export regressions for DSpark, DSV4-DSpark, Domino, and DFlash2.
- Added coverage for missing source config, missing or non-dict variants, and
  direct `build_model()` -> `save_pretrained()` export.
- Added direct-versus-standalone structural and loss-alias comparisons.
- Added the missing variant completeness, target-layer ID, and legacy nested
  gamma round-trip coverage.
- Added active-runtime-metadata coverage so the exported `block_size` /
  `num_anchors` reflect the live training model rather than a stale source
  checkpoint.

## How this patch was tested

Final CPU regression on the audited head:

```bash
PYTHONPATH="$PWD:/root/work/verl" \
VERL_SPECO_UPSTREAM_ROOT=/root/work/verl \
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python -m pytest -q \
  tests/integration/test_dspark_trainer_backend.py \
  tests/integration/test_dsv4_dspark_trainer_backend.py \
  tests/unit/test_draft_training_loop.py \
  tests/integration/test_dflash2_backend_contract.py \
  tests/integration/test_domino_backend_contract.py
# 479 passed
```

Related runtime contracts:

```bash
python -m pytest -q \
  tests/integration/test_vllm_runtime_contract.py \
  tests/integration/test_sglang_dflash2_runtime_contract.py
# 222 passed
```

`git diff --check`, Ruff check, and Ruff format check pass on the changed
implementation files. The patch applies to current `main` at `a079b42` and the
applied tree exactly matches the audited head.

Ascend910 results recorded for a preceding revision used
`ASCEND_RT_VISIBLE_DEVICES=0`:

- the DSpark NPU regression test passed;
- a real DSpark forward ran on `npu:0`;
- the model completed `save_pretrained()` and reloaded with the expected loss
  and confidence metadata;
- finite negative gamma and explicit zero values survived export;
- runtime config and training sidecar contained the same recipe and topology.

## User-facing change

Exported checkpoint metadata now reports the recipe and DSpark confidence
topology used by the active training run, and training-only runtime knobs such
as `block_size` and `num_anchors` are exported from the live training model.
Invalid live recipe values fail the export instead of writing invalid metadata.
Standalone export warns when a complete live recipe cannot be resolved and
rejects non-finite JSON even when it falls back to source metadata.

## Patch footprint

Compared with current `main` at `a079b42`:

```text
17 files changed, 2234 insertions(+), 177 deletions(-)
```
