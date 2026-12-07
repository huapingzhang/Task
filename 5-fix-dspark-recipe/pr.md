# [BugFix][Standalone] Sync optimizer-active DSpark loss recipe into checkpoint metadata

## What this PR does / why we need it

Standalone DSpark training can override the loss recipe through the launcher
(`dspark_l1_loss_alpha`, `dspark_loss_decay_gamma`, `dspark_ce_loss_alpha`).
The backend applies those values to `DSparkTrainingModel`, but the exported
checkpoint metadata is built from the serialized/source config. The exporter
only fills missing aliases, so `config.json` (top level and nested
`dspark_config`) and `speco_training_config.json` can keep the pre-training
recipe.

Example from the reproduction on `bad93cf`: the wrapper trains with
`l1_loss_alpha=0.45`, `loss_decay_gamma=4.0`, while all exported fields still
say `0.9` / `7.0`.

This PR:

- reads the optimizer-active recipe from the training wrapper, unwrapping
  ordinary containers and handling the in-place wrapper mutation from FSDP2;
- overwrites the recipe in the training sidecar, the runtime config top level,
  and the nested DSpark variant child;
- leaves non-DSpark backends untouched.

Base revision: `bad93cf865255f8f8f34ae6bf869cf46d2ae64c1` (current `main`).
Patch file: `fix.patch` (`git apply --check` passes).

## Duplicate-work check

Searched issues and PRs in `verl-project/verl-SpeCo` for `dspark_config`,
`l1_loss_alpha`, `loss_decay_gamma`, `checkpoint recipe`, and `dspark`:

- No open or closed issue/PR matches this fix.
- #82 ("export eagle_aux verbatim, shift DFlash target aliases") changes the
  same exporter but only handles layer aliases; it does not touch the loss
  recipe.
- #174 (fused chunked vocab loss) and #107 (SGLang DSpark support) are
  unrelated.

## Does this PR introduce a user-facing change?

It changes checkpoint metadata: exported DSpark configs now report the recipe
that was actually used by the optimizer. Weights, training numerics, serving
behavior, and non-DSpark checkpoints are unchanged.

## How was this patch tested?

```bash
PYTHONPATH="$PWD" python -m pytest -q tests/unit/test_draft_training_loop.py
# 155 passed
```

```bash
PYTHONPATH="$PWD" python -m pytest -q tests/unit/test_draft_training_loop.py \
  -k standalone_dspark_checkpoint
# 8 passed
```

New regression:
`test_standalone_dspark_checkpoint_overwrites_stale_source_recipe`.

- Source and freshly saved training configs both carry `0.9/7.0`.
- The trainer wrapper carries `0.45/4.0`.
- The test asserts that runtime top level, runtime nested `dspark_config`, the
  training sidecar top level, and the sidecar nested `dspark_config` all report
  `0.45/0.1/4.0`.
- On `bad93cf` (production change reverted, test kept) the new test fails with
  the stale `0.9/7.0` values; with the patch it passes.

Existing cases still pass: plain wrapper, FSDP2-mutated wrapper, and source
config preservation.

`git apply --check fix.patch` passes on `bad93cf`.

## Notes / scope

- The recipe is read from the live training wrapper because that is what the
  optimizer actually uses. The serialized config can legitimately differ when
  resuming from an older checkpoint.
- `DSparkConfig.to_dict()` still merges `_source_checkpoint_config` over the
  flat config. This PR fixes the standalone exporter rather than changing the
  shared config serialization semantics; the exporter now writes the active
  recipe after that merge.
- Only `dspark` / `dsv4_dspark` are touched. Domino/DFlash/DFlash2 keep their
  existing metadata behavior.

## AI assistance

AI assistance was used to trace the config/export path, write the patch and
regression tests, and draft this description. The human submitter must review
every changed line, run the commands above, and be able to defend the change
end-to-end before opening the PR.
