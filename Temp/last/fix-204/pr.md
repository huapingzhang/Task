Closes #203.

## What this PR does / why it is needed

The standalone response generator writes failed requests to
`<output_path>.errors.jsonl`, and the GLM-5.3 example also writes
`<output_path>.discarded.jsonl`. The `.committed.jsonl` suffix is reserved for
the feature-consumer journal associated with #178. All three names match
`*.jsonl`, so directory-mode `JsonlTokenReplayFeatureStore` could index
operational logs as training samples and later raise `KeyError`.

The resume fingerprint had the same discovery mismatch. Appending or deleting a
sidecar could reject resume even when every training shard was unchanged.

## Changes

- Use one sidecar-name predicate for `.errors.jsonl`, `.discarded.jsonl`, and
  `.committed.jsonl`.
- Share directory shard discovery between the feature store and standalone
  resume fingerprint.
- Keep middle-of-filename uses such as
  `samples.errors.jsonl.backup.jsonl` as valid training shards; filtering is
  based on the full filename suffix.
- If every top-level JSONL file in a directory is a sidecar, the feature-store
  entry reports a `ValueError` listing the ignored files.
- If `feature_store.path` explicitly names a reserved sidecar file, reject it
  at store construction instead of failing later during sample reads.
- For general directory fingerprinting, use
  `discover_jsonl_shards(..., require_shards=False)`, then fall back to a
  generic recursive directory fingerprint. This preserves support for
  parquet/subdirectory payloads when a top-level sidecar is also present.
- Keep the generic-directory fingerprint stable when top-level or nested
  sidecars change.
- Remove reserved sidecar entries from both legacy `jsonl_token_replay` and
  legacy generic `directory` checkpoint identities before resume comparison.
- Use the same normalized identity in
  `resolve_verified_standalone_checkpoint`, so automatic rollback/resume also
  accepts legacy sidecar-bearing checkpoints instead of comparing raw
  fingerprints.

The `.committed.jsonl` suffix covers the feature-consumer journal introduced in
#178.

## Resume compatibility

Upgrade resume is preserved where the old fingerprint recorded the real replay
payload:

- Checkpoints written before sidecar filtering can have `.errors.jsonl` /
  `.discarded.jsonl` / `.committed.jsonl` entries in their saved
  `jsonl_token_replay` fingerprint. Fingerprint identity comparison removes
  sidecar entries from both old and new identities before comparison.
- Legacy generic `directory` fingerprints that included nested or top-level
  sidecar entries are normalized the same way. Only the sidecar entries are
  removed; the real parquet/subdirectory payload digests still have to match.
- Automatic rollback uses the same normalized identity, so it does not reject a
  valid legacy checkpoint before `load_standalone_resume` gets a chance to
  validate it.
- Those files were not valid replay samples, so this does not reuse a
  different real shard sequence.

A legacy sidecar-bearing fingerprint can still resume when its real shard
digest matches. Any real training-shard change continues to reject resume.

Two legacy cases still fail closed by design:

- If a pre-fix checkpoint pointed at a non-JSONL directory that also contained a
  top-level `.jsonl` sidecar, the old code classified the directory as
  `jsonl_token_replay` and recorded only the sidecar. That fingerprint never
  covered the real parquet/subdirectory payload, so there is no safe digest to
  compare.
- If the old file-store loader had already scanned and counted unreadable
  sidecar rows, the checkpoint records `read_errors_exact=false`. The old key
  scan included those logs, so the exact batch boundary cannot be reconstructed
  even though the sidecars are now filtered. The existing cursor-exactness guard
  rejects that resume, just as it does for other unreadable samples.

Restart from scratch or write a new checkpoint with the updated code in either
case.

General directory fingerprinting and the feature-store entry intentionally have
different missing-shard behavior:

- a feature store needs a replay shard and raises for a sidecar-only directory;
- the generic fingerprint entry can represent directories whose real payload is
  nested and therefore falls back to `format=directory`;
- an explicit sidecar path is always rejected as store input.

The full rationale is documented in the discovery helper.

## How this patch was tested

```bash
PYTHONPATH="$PWD:/root/work/verl" \
VERL_SPECO_UPSTREAM_ROOT=/root/work/verl \
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python -m pytest -q \
  tests/unit/test_draft_feature_store.py \
  tests/unit/test_standalone_resume.py
# 147 passed
```

The tests cover:

- appending, deleting, and rewriting all three sidecar kinds leaves resume
  stable;
- a legacy checkpoint fingerprint containing sidecars still resumes, for both
  JSONL and generic-directory fingerprints;
- automatic rollback selects a legacy sidecar-bearing checkpoint and still
  rejects it after a real shard change;
- changing a real shard still rejects resume;
- the repaired store reads only real shards;
- a sidecar-only directory reports the actual configuration error;
- all three reserved suffixes are rejected when passed explicitly;
- a reserved token in the middle of a filename remains a normal shard;
- parquet/subdirectory payload plus a top-level or nested sidecar is excluded
  from the generic directory fingerprint.

`git diff --check` passes. Ruff check and Ruff format pass on the changed Python
sources; the repository's pre-commit configuration excludes `tests/` from both
hooks. `mypy` passes on the changed source files. The patch applies to current
`main` at `a079b42` and produces tree
`9957c5d64f421665c76803086444689ad9d7fdc3`.

Ascend910 testing for the preceding revision used torch_npu
`2.10.0.post7`: base `bad93cf` indexed sidecars and failed with `KeyError`, while
the PR discovered only the real shard, ran forward/backward on `npu:0`, kept the
resume fingerprint stable, and still detected a real shard change.

## User-facing change

Directory-mode JSONL discovery ignores producer/consumer sidecars by full
filename suffix. Training shards must not use those reserved suffixes in a
directory input. Explicit sidecar paths are rejected.

Older checkpoints whose saved fingerprint already includes sidecars remain
resumable, except for the unrecoverable mixed non-JSONL-directory case described
above.

## Patch footprint

Compared with current `main` at `a079b42`:

```text
6 files changed, 325 insertions(+), 9 deletions(-)
```
