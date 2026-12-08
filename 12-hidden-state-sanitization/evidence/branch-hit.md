# Branch-hit evidence

## Saved-feature store

The full 198-sample Qwen3-8B DSpark store was scanned directly:

```text
samples=198
hidden_states width=24576
dtype=torch.bfloat16
samples above 8M elements=157
samples at or below 8M elements=41
median hidden shape=(498.5 rows, 24576 features)
```

At width 24,576, the strict `numel > 8,388,608` gate starts at 342 rows.

## Real 20-step replay

A 20-step real-weight DSpark replay recorded every clipping-enabled
`_sanitize_sequence_tensor` call on physical NPU 14:

| Tensor | Calls | Optimization branch | Legacy branch |
|---|---:|---:|---:|
| `hidden_states` | 20 | 16 | 4 |
| `target_last_hidden_states` | 20 | 1 | 19 |

Example observed call:

```text
name=hidden_states
shape=(1, 496, 20480)
dtype=torch.bfloat16
numel=10158080
feature_width=20480
clip=10000.0
```

This call exceeds both gates. The training replay completed all 20 optimizer
steps with the same deterministic metrics as the fixed-RNG A/B.

The temporary trace hook was not retained in the submitted patch.

## Reproduction

The scan reads `manifest.jsonl` and each shard from the frozen store, then
applies the submitted condition:

```text
dtype in {BF16, FP16}
numel > 8 * 1024 * 1024
product(shape[2:]) >= 4096
```

The replay was launched from the patched `verl-SpeCo@bad93cf` worktree with
the existing DSpark saved-feature configuration, 512 anchors, block size 7,
batch size 1, and `hidden_state_clip_value=10000`.
