# 13 - Reuse concatenated hidden states

- Issue: [issue.md](issue.md)
- PR draft: [pr.md](pr.md)
- Main patch:
  [patches/0001-perf-dspark-reuse-concatenated-context-features.patch](patches/0001-perf-dspark-reuse-concatenated-context-features.patch)
- Optional diagnostic patch:
  [patches/0002-diagnostic-step-memory.patch](patches/0002-diagnostic-step-memory.patch)

Main patch SHA-256:
`40b82accf1adf0ebc334d2d800292cada7f95b713a0ee63188571b663b81986a`

Core benefit: 32K context-projector forward peak falls from 2,560.0 to
28.3 MiB, with `ConcatD 4 -> 0`; scope is DSpark and DSV4-DSpark.
