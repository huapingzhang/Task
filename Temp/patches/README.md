# Final patches against current `main`

Verified: 2026-12-11 UTC

Base and current upstream `main`:

```text
a079b42c96aca497e60ba49582757622dd36463f
```

| PR | Final local head | Patch | SHA256 | Stat |
|---|---|---|---|---|
| #198 | `6b2b8cc892cf2f91eea0b6a5dc775513267a93e7` | `pr-198-final-vs-main.patch` | `d1a196bb122e6fc08057129b7c2fc5e4ebe2d90e484c9d359c088f0dcbfe207c` | 17 files, +1828/-116 |
| #204 | `44c2dfcfe3ce2f1f44084b9ebea27990c678cfd4` | `pr-204-final-vs-main.patch` | `715d196cd1be6edf6dd7e118d45149f96d8ad778d6906944864f65bbcbe149df` | 5 files, +225/-4 |
| #212 | `c8b4fa70fb19dd778e008584b20fc5a9bfb6c03e` | `pr-212-final-vs-main.patch` | `79ff86bf99a87b59a6430239333a1db3e35667d29903cb486dd60a9e52629a26` | 2 files, +399/-5 |
| #215 | `2149752f744d26facc97ead3f71ef29897d4bfc5` | `pr-215-final-vs-main.patch` | `a8cbf6d1bf4f40888baa1c564ce4f029d6eb49ea3773c3c9a88886f58220ee5e` | 4 files, +179/-23 |

All four files are complete diffs from `main`. Each was applied to a clean
detached worktree based on `a079b42`, and the resulting tree exactly matched the
local final head:

| PR | Applied tree |
|---|---|
| #198 | `31af4965d68c1bbd7343b584ed6430f1a7777b02` |
| #204 | `508bf675f2107d02bc7e48582649abdab63e8c1b` |
| #212 | `9587a697d37505e07dfde7c257aed7feb09885cc` |
| #215 | `22c19605383b6d34b751f9566189c4241fd5df13` |

Use only the `*-final-vs-main.patch` files. The `latest`, `rebased-latest`, and
older review-fix patches are retained for history but are not the final
deliverables.
