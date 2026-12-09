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
canonical targeted selection (`46 passed, 11 deselected`).

## Environment limitation

The current shell's standard collection path requires the declared
`omegaconf`/`hydra-core` dependencies. They are not installed in the available
Python environment, and both public and internal package indexes were
unreachable during revalidation. The focused test above used a temporary,
in-memory compatibility shim for imports unrelated to the sanitizer; no shim
or test helper was added to the patch.

FP64 on NPU reaches the unchanged legacy `torch.nan_to_num` before the dtype
gate, where the current torch_npu backend rejects `DT_DOUBLE`. This is
pre-existing backend behavior, not introduced by the patch; CPU FP64 remains
covered by the archived regression log.
