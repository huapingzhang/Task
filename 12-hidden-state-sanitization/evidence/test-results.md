# Final test results

Current-state NPU 6/7 revalidation is recorded in
[current-revalidation.md](current-revalidation.md).

The standard `omegaconf`/`hydra-core` dependencies were subsequently installed
through the configured proxy. Standard test collection now succeeds without a
shim. Current NPU revalidation is `46 passed, 11 deselected` for the canonical
sanitizer selection and `57 passed` for the full test module.

## Targeted NPU sanitizer suite

```text
ASCEND_RT_VISIBLE_DEVICES=4,5 python -m pytest -q \
  tests/unit/test_step_overhead.py \
  -k 'hidden_row_sanitization or large_tensor_sanitization or nan_bit_patterns' \
  --disable-warnings

46 passed, 11 deselected
```

## Relevant regression

```text
python -m pytest -q \
  tests/unit/test_step_overhead.py \
  tests/unit/test_standalone_final_norm.py \
  tests/unit/test_standalone_batch_prepare.py \
  --disable-warnings

370 passed, 2 skipped
```

## Full unit run

```text
python -m pytest -q tests/unit --disable-warnings

3457 passed, 5 skipped, 6 failed
```

All six failures were Gloo multiprocessing tests. The first timeout left its
worker holding a TCPStore port; later tests inherited `EADDRINUSE` failures.
Each failed case was rerun alone from the same patched worktree and passed:

| Isolated rerun | Result |
|---|---|
| `test_reference_parts_one_optimizer_step_and_failure_agreement[zero_first]` | 1 passed |
| `test_checkpoint_save_timeout_stops_both_gloo_ranks` | 1 passed |
| `test_owned_file_step_two_gloo_ranks[sampled_changed]` | 1 passed |
| `test_owned_file_step_two_gloo_ranks[node_restricted]` | 1 passed |
| `test_live_trainer_topology_gloo_agrees_before_model_loading[lookup]` | 1 passed |
| `test_trainable_snapshot_real_cpu_dtensor_shards[1-5]` | 1 passed |

The previously recorded full suite on the same implementation passed
`3458` tests with `8` skips. The corrected tests add one case, while no
sanitizer-related test failed in the current full run.
