Closes #203.

## What this PR does / why it is needed

The standalone response generator writes failed requests to
`<output_path>.errors.jsonl`, and the GLM-5.3 example also writes
`<output_path>.discarded.jsonl`. Feature consumers write
`<output_path>.committed.jsonl`. All three names match `*.jsonl`, so
directory-mode `JsonlTokenReplayFeatureStore` could index operational logs as
training samples and later raise `KeyError`.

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
- Keep the generic-directory fingerprint stable when top-level sidecars change.

The `.committed.jsonl` suffix covers the producer journal introduced in #178.

## Resume compatibility

Upgrade resume is preserved. Checkpoints written before sidecar filtering can
have `.errors.jsonl` / `.discarded.jsonl` / `.committed.jsonl` entries in their
saved `jsonl_token_replay` fingerprint. Fingerprint identity comparison now
removes sidecar entries from both old and new identities before comparison.
Those files were never replay inputs, so this does not reuse a different sample
sequence.

A legacy sidecar-bearing fingerprint can still resume when its real shard
digest matches. Any real training-shard change continues to reject resume.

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
# 145 passed
```

The tests cover:

- appending, deleting, and rewriting all three sidecar kinds leaves resume
  stable;
- a legacy checkpoint fingerprint containing sidecars still resumes;
- changing a real shard still rejects resume;
- the repaired store reads only real shards;
- a sidecar-only directory reports the actual configuration error;
- all three reserved suffixes are rejected when passed explicitly;
- a reserved token in the middle of a filename remains a normal shard;
- parquet/subdirectory payload plus a top-level sidecar uses the generic
  directory fingerprint.

`git diff --check`, Ruff check, and Ruff format check pass. The patch applies to
current `main` at `a079b42` and the applied tree exactly matches the audited
head.

Ascend910 testing for the preceding revision used torch_npu
`2.10.0.post7`: base `bad93cf` indexed sidecars and failed with `KeyError`, while
the PR discovered only the real shard, ran forward/backward on `npu:0`, kept the
resume fingerprint stable, and still detected a real shard change.

## User-facing change

Directory-mode JSONL discovery ignores producer/consumer sidecars by full
filename suffix. Training shards must not use those reserved suffixes in a
directory input. Explicit sidecar paths are rejected.

Older checkpoints whose saved fingerprint already includes sidecars remain
resumable.

## Patch footprint

Compared with current `main` at `a079b42`:

```text
5 files changed, 225 insertions(+), 4 deletions(-)
```
