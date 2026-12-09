# Current-state revalidation

Date: 2026-12-09 UTC

## Artifact consistency

- Current patch SHA-256:
  `179c96a76f637e0e840d046132bcbf3fde191afe148fd5c3e7ecaecd209233c6`.
- The patch applies to the current `verl-SpeCo` checkout with context offsets.
- The current checkout diff and the archived patch have the same stable
  `git patch-id`: `4e297dc09f2e857a4a295849d38ab81a19229cef`.
- `git diff --check` passes in both the task repository and the patched
  `verl-SpeCo` checkout.

## Sanitizer revalidation on physical NPU 6 and 7

Environment:

- Python 3.12.13
- torch 2.10.0+cpu
- torch_npu 2.10.0.post7
- Ascend A3, physical devices 6 and 7

On NPU 6, a BF16 tensor of shape `(1, 2050, 4096)` exercised the optimized
path. The test covered NaN, positive/negative infinity, and representable
values immediately outside the clip boundary. Sanitized values and bad-row
masks matched the legacy full-precision scan exactly; caller-owned input
storage remained unchanged; a tracked `torch.aminmax` call confirmed the
optimized branch was selected. Result: PASS.

On NPU 7, an FP32 tensor above both shape gates matched the legacy result
exactly, did not call `torch.aminmax`, and left the caller-owned input
unchanged. Result: PASS.

The sanitizer implementation was also exercised through
`tests/unit/test_step_overhead.py`: all `57` cases passed, including the
canonical targeted selection (`46 passed, 11 deselected`). Both results were
rerun after the real dependencies were installed.

## Standard dependency and regression revalidation

`omegaconf==2.3.0`, `hydra-core==1.3.2`, and their
`antlr4-python3-runtime==4.9.3` dependency were installed from PyPI through
the configured Huawei HTTP proxy. The imports and `OmegaConf.open_dict` were
then checked directly. The standard pytest collection path ran without shims.

The canonical targeted selection passed `46 passed, 11 deselected`. The
complete `test_step_overhead.py` passed `57 passed`.

The combined relevant regression produced `140 passed, 2 skipped, 2 failed`.
The two failures are
`test_dspark_forward_selects_target_positions_before_norm[False/True]`.
They reproduce after reversing the sanitizer patch and restoring the clean
`verl-SpeCo@199729ad` tree, so they are pre-existing test-harness drift. The
harness AST-extracts `DSparkTrainingModel.forward` but does not provide the
now-required `_deterministic_anchor_seed` import. They are unrelated to this
patch.

`tests/unit/test_standalone_batch_prepare.py` passes `40 passed, 1 skipped`.
`tests/unit/test_standalone_final_norm.py` passes `41 passed, 1 skipped` with
only the two pre-existing failing cases deselected.

FP64 on NPU reaches the unchanged legacy `torch.nan_to_num` before the dtype
gate, where the current torch_npu backend rejects `DT_DOUBLE`. This is
pre-existing backend behavior, not introduced by the patch; CPU FP64 remains
covered by the archived regression log.
