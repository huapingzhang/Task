# [Bug][Standalone] Exported DSpark checkpoints keep a stale loss recipe in config metadata

## Environment

- Repository: `verl-project/verl-SpeCo`
- Revision: `bad93cf865255f8f8f34ae6bf869cf46d2ae64c1` (current `main`)
- Python 3.12; the reproduction runs on CPU and does not need a model, NPU, or Ray.

## What happens

When a standalone DSpark run starts from an existing drafter checkpoint and the
launcher overrides the loss recipe (for example
`dspark_l1_loss_alpha=0.45`, `dspark_loss_decay_gamma=4.0`), the optimizer uses
the override because the backend applies it to `DSparkTrainingModel`
(`verl_speco/backends/dspark_trainer_backend.py:2008-2014`,
`:2051-2056`, `:2067-2072`).

The exported checkpoint metadata does not follow:

- `_rewrite_standalone_block_runtime_config()` loads the serialized training
  config and only fills **missing** alias keys
  (`verl_speco/trainer/draft_training_loop.py:3710`,
  `_fill_if_missing` at `:3457`).
- The source drafter config still carries the old recipe, and
  `DSparkConfig.to_dict()` merges `_source_checkpoint_config` over the flat
  config (`verl_speco/models/dspark/configuration_dspark.py:103-117`).
- The nested `dspark_config` child is likewise left at its serialized values.

Result: `config.json` (top level and nested `dspark_config`) and
`speco_training_config.json` claim the old objective, while the weights were
trained with the override. The checkpoint provenance is self-contradictory.

Discovery: https://github.com/verl-project/verl-SpeCo/blob/bad93cf865255f8f8f34ae6bf869cf46d2ae64c1/verl_speco/trainer/draft_training_loop.py#L3710-L3890
Source merge: https://github.com/verl-project/verl-SpeCo/blob/bad93cf865255f8f8f34ae6bf869cf46d2ae64c1/verl_speco/models/dspark/configuration_dspark.py#L103-L117
Active override: https://github.com/verl-project/verl-SpeCo/blob/bad93cf865255f8f8f34ae6bf869cf46d2ae64c1/verl_speco/backends/dspark_trainer_backend.py#L2008-L2014

## Minimal reproduction

The source checkpoint and the freshly saved training config both contain the
stale recipe (`0.9/7.0`). The live training wrapper holds the override
(`0.45/4.0`). Exporting the checkpoint keeps the stale values:

```bash
git clone https://github.com/verl-project/verl-SpeCo.git
cd verl-SpeCo
git checkout bad93cf865255f8f8f34ae6bf869cf46d2ae64c1
PYTHONPATH="$PWD" python - <<'PY'
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from verl_speco.trainer.draft_training_loop import (
    _rewrite_standalone_block_runtime_config,
)

root = Path(tempfile.mkdtemp())
source = root / "source_dspark"
checkpoint = root / "draft_step_5"
source.mkdir()
checkpoint.mkdir()

stale_recipe = {
    "l1_loss_alpha": 0.9,
    "ce_loss_alpha": 0.1,
    "loss_decay_gamma": 7.0,
}
source_config = {
    "model_type": "dspark",
    "architectures": ["DSparkDraftModel"],
    "target_layer_ids": [1, 9, 17],
    **stale_recipe,
    "dspark_config": dict(stale_recipe),
}
(source / "config.json").write_text(json.dumps(source_config))
(checkpoint / "config.json").write_text(json.dumps(source_config))

class ActiveDSparkModel:
    l1_loss_alpha = 0.45
    ce_loss_alpha = 0.1
    loss_decay_gamma = 4.0

trainer = SimpleNamespace(
    backend=SimpleNamespace(model_type="dspark"),
    model=ActiveDSparkModel(),
    config=SimpleNamespace(
        rollout=SimpleNamespace(
            drafter=SimpleNamespace(model_path=str(source), training={})
        )
    ),
)
_rewrite_standalone_block_runtime_config(trainer, str(checkpoint))

runtime_config = json.loads((checkpoint / "config.json").read_text())
sidecar = json.loads((checkpoint / "speco_training_config.json").read_text())
for name, config in (
    ("runtime top", runtime_config),
    ("runtime nested", runtime_config["dspark_config"]),
    ("sidecar top", sidecar),
    ("sidecar nested", sidecar["dspark_config"]),
):
    print(
        name,
        config.get("l1_loss_alpha"),
        config.get("ce_loss_alpha"),
        config.get("loss_decay_gamma"),
    )
PY
```

Actual output on `bad93cf`:

```text
runtime top 0.9 0.1 7.0
runtime nested 0.9 0.1 7.0
sidecar top 0.9 0.1 7.0
sidecar nested 0.9 0.1 7.0
```

Expected output: every line should report the optimizer-active recipe
`0.45 0.1 4.0`.

## Root cause

Two representations of the same run are never reconciled:

1. The optimizer-active values live on the training wrapper
   (`DSparkTrainingModel.l1_loss_alpha`, `.ce_loss_alpha`,
   `.loss_decay_gamma`).
2. The exported config is built from the serialized/source config, and the
   exporter only fills keys that are absent. It never overwrites the loss
   recipe with the active values.

`DSparkConfig.to_dict()` additionally re-applies `_source_checkpoint_config`
over the flat config, so even a config object that was updated in memory can be
reverted to the source values on save.

## Impact

- Portable checkpoint metadata states a different objective than the weights
  were trained with.
- Export/serving/recipe-comparison tooling that reads `dspark_config` or the
  flat loss fields can report the wrong loss semantics.
- Rebuilding a run from checkpoint metadata can select a different objective.

This is a metadata/provenance bug; training numerics are correct.

## Proposed fix

- Read the optimizer-active recipe from the training wrapper, supporting both
  plain wrappers and wrappers mutated in place by FSDP2 (`module`,
  `draft_model`).
- Write those values into the training sidecar, the runtime config top level,
  and the nested DSpark variant child, overwriting stale values instead of only
  filling missing keys.
- Keep non-DSpark backends unchanged.

## Acceptance

- New regression covers a stale source config plus an active wrapper; it fails
  on `bad93cf` and passes with the fix.
- Existing FSDP2/wrapper and source-config preservation tests still pass.
- `python -m pytest -q tests/unit/test_draft_training_loop.py` passes.
