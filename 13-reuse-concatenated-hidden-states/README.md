# 13 - Reuse concatenated hidden states

- Issue: [issue.md](issue.md)
- PR draft: [pr.md](pr.md)
- Main patch:
  [patches/0001-perf-dspark-reuse-concatenated-context-features.patch](patches/0001-perf-dspark-reuse-concatenated-context-features.patch)
- Optional diagnostic patch:
  [patches/0002-diagnostic-step-memory.patch](patches/0002-diagnostic-step-memory.patch)

Main patch SHA-256:
`64e42807a0a48bf2c94788703351296febdb31959a68d0f16b041f0064bf4b88`

Core benefit: 32K context-projector forward peak falls from 2,560.0 to
28.3 MiB, with `ConcatD 4 -> 0`; scope is DSpark and DSV4-DSpark.
