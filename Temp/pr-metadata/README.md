# Refreshed PR metadata

Verified: 2026-12-11 UTC

Current upstream `main` is `a079b42c96aca497e60ba49582757622dd36463f`.

Each `pr-<number>-title.txt` contains the title and each
`pr-<number>-body.md` contains the paste-ready body.

| PR | Remote head | Refresh reason | Title | Body |
|---|---|---|---|---|
| #198 | `027faa7` | Body had a stale 16-file/1587-line footprint, old test counts, and omitted later direct-export fixes. Title used unsupported `BugFix`/`Standalone` modules. | `pr-198-title.txt` | `pr-198-body.md` |
| #204 | `60640a5` | Body still claimed legacy sidecar-bearing checkpoints could not resume, which the final fix intentionally supports. It also named the obsolete `FileNotFoundError` behavior. Title format was invalid. | `pr-204-title.txt` | `pr-204-body.md` |
| #212 | `f98d8f8` | Code and measurements remain valid, but the title omitted the required `type:` token. Body is refreshed with the current-main audit result. | `pr-212-title.txt` | `pr-212-body.md` |
| #215 | `3a6fd6f` | Title format was invalid and testing referenced an older base. Body now records current-main replay results. | `pr-215-title.txt` | `pr-215-body.md` |

The proposed titles were checked against the upstream tree's
`tests/special_sanity/check_pr_title.py` and all pass. Example command:

```bash
PR_TITLE="$(cat 17-pr-review-audit/delivery/pr-metadata/pr-198-title.txt)" \
  python /path/to/verl-SpeCo/tests/special_sanity/check_pr_title.py
```

The title check has no `perf` type and no `Standalone` module. Therefore the
optimization PRs use the accepted `refactor` type and supported module names.

The files were generated locally because this host has no GitHub HTTPS/SSH
write credential. The remote PR bodies have not been changed.
