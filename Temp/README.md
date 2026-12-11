# verl-SpeCo PR review delivery

Verified: 2026-12-11 UTC

This directory is the compact, committed handoff for the four open PRs from
`huapingzhang`. It intentionally excludes the roughly 693 MB of temporary
worktrees, upstream clone objects, and caches used during review.

Current upstream `main`:

```text
a079b42c96aca497e60ba49582757622dd36463f
```

| PR | GitHub PR | Final complete patch | Patch SHA256 | Refreshed title | Refreshed body | Audit report |
|---|---|---|---|---|---|---|
| #198 | https://github.com/verl-project/verl-SpeCo/pull/198 | [pr-198-final-vs-main.patch](patches/pr-198-final-vs-main.patch) | `d1a196bb122e6fc08057129b7c2fc5e4ebe2d90e484c9d359c088f0dcbfe207c` | [title](pr-metadata/pr-198-title.txt) | [body](pr-metadata/pr-198-body.md) | [review](reviews/pr-198.md) |
| #204 | https://github.com/verl-project/verl-SpeCo/pull/204 | [pr-204-final-vs-main.patch](patches/pr-204-final-vs-main.patch) | `715d196cd1be6edf6dd7e118d45149f96d8ad778d6906944864f65bbcbe149df` | [title](pr-metadata/pr-204-title.txt) | [body](pr-metadata/pr-204-body.md) | [review](reviews/pr-204.md) |
| #212 | https://github.com/verl-project/verl-SpeCo/pull/212 | [pr-212-final-vs-main.patch](patches/pr-212-final-vs-main.patch) | `79ff86bf99a87b59a6430239333a1db3e35667d29903cb486dd60a9e52629a26` | [title](pr-metadata/pr-212-title.txt) | [body](pr-metadata/pr-212-body.md) | [review](reviews/pr-212.md) |
| #215 | https://github.com/verl-project/verl-SpeCo/pull/215 | [pr-215-final-vs-main.patch](patches/pr-215-final-vs-main.patch) | `a8cbf6d1bf4f40888baa1c564ce4f029d6eb49ea3773c3c9a88886f58220ee5e` | [title](pr-metadata/pr-215-title.txt) | [body](pr-metadata/pr-215-body.md) | [review](reviews/pr-215.md) |

## Verification

All four complete patches apply to a clean worktree at `a079b42`. The resulting
Git trees exactly match the final local commits:

| PR | Applied / final tree |
|---|---|
| #198 | `31af4965d68c1bbd7343b584ed6430f1a7777b02` |
| #204 | `508bf675f2107d02bc7e48582649abdab63e8c1b` |
| #212 | `9587a697d37505e07dfde7c257aed7feb09885cc` |
| #215 | `22c19605383b6d34b751f9566189c4241fd5df13` |

`git diff --check` and the checksums in
[patches/SHA256SUMS](patches/SHA256SUMS) pass.

## Review conclusions

- #198: real checkpoint metadata defects were reproduced and fixed. Final
  targeted suites report 472 passed.
- #204: the P2 legacy-checkpoint resume regression was reproduced and fixed.
  The final feature-store and standalone-resume suites report 145 passed.
- #212: independent differential, gradient, and memory checks found no
  correctness defect. The targeted suite reports 61 passed.
- #215: independent replay and equivalence checks found no correctness defect.
  The target set reports 670 passed and 1 accelerator-only skip; the additional
  related set reports 394 passed and 1 prerequisite skip.

The DeepSeek/max review sessions hit their hard timeout without producing a
formal final finding. The conclusions above are based on independent local
reproduction, differential checks, and regression tests. Review logs are kept
locally and are intentionally not published.

## Publication status

The four GitHub PRs remained open and unmerged when this delivery was verified.
Their remote heads still match the original heads:

| PR | Original / remote head | Final local head |
|---|---|---|
| #198 | `027faa7080e62b9317cab4a301ba9d6d5791b95d` | `6b2b8cc892cf2f91eea0b6a5dc775513267a93e7` |
| #204 | `60640a5baa6747b467be6c98f7769115a16fd525` | `44c2dfcfe3ce2f1f44084b9ebea27990c678cfd4` |
| #212 | `f98d8f84fc87a194a03dfd3760cbecfad41034bd` | `c8b4fa70fb19dd778e008584b20fc5a9bfb6c03e` |
| #215 | `3a6fd6f3b05ff8e4cb9bb6543a0f8fcbbea44e5d` | `2149752f744d26facc97ead3f71ef29897d4bfc5` |

The fixes and metadata updates could not be written to GitHub from this host
because it has no GitHub HTTPS/SSH write credential. The exact local artifacts
and paste-ready refresh content are committed here.

Entry points:

- [patches/README.md](patches/README.md)
- [pr-metadata/README.md](pr-metadata/README.md)
- [reviews/README.md](reviews/README.md)
