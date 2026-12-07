# [BugFix][Standalone] Ignore producer sidecar files in JSONL feature-store discovery

## What this PR does / why we need it

`JsonlTokenReplayFeatureStore` directory mode discovers inputs with
`Path.glob("*.jsonl")`. The standalone data generator writes failed requests to
`<output_path>.errors.jsonl` (`verl_speco/standalone_data_generate.py:628`), and
the GLM-5.3 example also writes `<output_path>.discarded.jsonl`
(`examples/glm53-train/generate_responses.py:477-478`). Both names match
`*.jsonl`.

When `feature_store.path` points at the generator's output directory — a
supported directory input — those sidecars enter the sample sequence. Reading
them raises `KeyError` because they contain no `input_ids`/`loss_mask` or
`conversations`. The failure happens after the invalid keys are already
indexed.

This PR:

- excludes `<name>.errors.jsonl` and `<name>.discarded.jsonl` from directory
  discovery;
- leaves single-file and normal multi-shard behavior unchanged. An explicit
  file path is user intent and is not filtered.

Base revision: `bad93cf865255f8f8f34ae6bf869cf46d2ae64c1` (current `main`).
Patch file: `fix.patch`.

## Duplicate-work check

Searched issues and PRs in `verl-project/verl-SpeCo` for `errors.jsonl`,
`JsonlTokenReplay`, `jsonl_token_replay`, `feature store`, `sidecar`, and
`discarded`:

- No open or closed issue/PR matches this fix.
- #133 ("add a JSONL scanner") is unrelated: it adds a standalone response
  scanner tool and does not touch `JsonlTokenReplayFeatureStore`.
- #152 and #190/#196 concern other standalone paths.

## Does this PR introduce a user-facing change?

It changes input discovery for directory-mode JSONL feature stores: producer
sidecars are no longer treated as training shards. Single-file input and normal
multi-shard directories are unchanged.

## How was this patch tested?

```bash
PYTHONPATH="$PWD" python -m pytest -q tests/unit/test_draft_feature_store.py
# 28 passed
```

New case:

`test_jsonl_token_replay_directory_skips_producer_sidecars`

- Writes `samples.jsonl`, `samples.jsonl.errors.jsonl`, and
  `samples.jsonl.discarded.jsonl`.
- Asserts keys are exactly `["samples.jsonl:0"]` and metadata reports
  `num_files=1`, `num_samples=1`.
- Fails on `bad93cf` (sidecars are indexed) and passes with the patch.

Manual before/after on `bad93cf`:

```text
before: ['samples.jsonl:0', 'samples.jsonl.discarded.jsonl:0', 'samples.jsonl.errors.jsonl:0']
after:  ['samples.jsonl:0']
```

`git apply --check fix.patch` passes on `bad93cf`.

## Notes / scope

- The patch deliberately does not change tail-read behavior for a file that is
  still being appended. Skipping non-newline-terminated lines would silently
  drop a valid final record written without a trailing newline; that semantic
  needs a separate decision. This PR only prevents non-training sidecars from
  entering the sample list.
- The producer and loader sharing a directory is a normal setup; the fix keeps
  directory mode usable without requiring users to delete or move logs.

## AI assistance

AI assistance was used to analyze the discovery path, write the patch and
regression tests, and draft this description. The human submitter must review
every changed line, run the commands above, and be able to defend the change
end-to-end before opening the PR.
