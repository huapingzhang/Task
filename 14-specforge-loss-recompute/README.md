# 14 - SpecForge loss recomputation

- Issue: [issue.md](issue.md)
- PR draft: [pr.md](pr.md)
- Patch series:
  [patches/specforge-loss-recompute-series.patch](patches/specforge-loss-recompute-series.patch)
- Merged plain diff:
  [patches/specforge-loss-recompute.patch](patches/specforge-loss-recompute.patch)

Patch-series SHA-256:
`337b576bfdfa1f1c815a975e8ad097de000004d935ae703d6c11273f733af639`

Core benefit: real Qwen3-8B DSpark step peak falls by 3,049.4 MiB (11.9%) on
NPU 14 and 15; the 3,584-row vocabulary projection falls by 65.5%.
