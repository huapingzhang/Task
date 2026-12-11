# huapingzhang open PR audit

Verified: 2026-12-11 UTC

Baseline and current upstream `main`: `a079b42c96aca497e60ba49582757622dd36463f`

| PR | Remote head | Audited/final local head | Result | Final patch vs main | PR |
|---|---|---|---|---|---|
| #198 | `027faa7` | `6b2b8cc892cf2f91eea0b6a5dc775513267a93e7` | Two real issues fixed and locally verified | `../patches/pr-198-final-vs-main.patch` | https://github.com/verl-project/verl-SpeCo/pull/198 |
| #204 | `60640a5` | `44c2dfcfe3ce2f1f44084b9ebea27990c678cfd4` | P2 upgrade regression fixed and locally verified | `../patches/pr-204-final-vs-main.patch` | https://github.com/verl-project/verl-SpeCo/pull/204 |
| #212 | `f98d8f8` | `c8b4fa70fb19dd778e008584b20fc5a9bfb6c03e` | No defect found; current-main replay verified | `../patches/pr-212-final-vs-main.patch` | https://github.com/verl-project/verl-SpeCo/pull/212 |
| #215 | `3a6fd6f` | `2149752f744d26facc97ead3f71ef29897d4bfc5` | No defect found; current-main replay verified | `../patches/pr-215-final-vs-main.patch` | https://github.com/verl-project/verl-SpeCo/pull/215 |

Each patch was applied to a clean detached worktree at `a079b42`; the resulting Git tree matched the audited local head tree exactly.

Remote status at verification:

- All four PRs are open and unmerged.
- Their remote heads are unchanged from the original heads shown above.
- There are zero inline review comments and zero GitHub check-runs on each head.
- #198 has three conversation comments and #204 has two; #212 and #215 have none.
- No push was possible because this host has no GitHub HTTPS/SSH write credential.
- PR metadata has been refreshed locally because the remote bodies lag the reviewed code; in particular, #204's old claim that legacy sidecar fingerprints cannot resume is no longer true.

The refreshed title/body files under `../pr-metadata/` are ready to paste into
GitHub. They have not been written to GitHub because no authenticated write API
is available.
