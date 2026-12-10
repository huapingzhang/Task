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

A second discovery site, `standalone_resume.build_input_fingerprint`, also used
`glob("*.jsonl")`. As a result the producer appending to `<name>.errors.jsonl`
during a re-run changed the training-resume fingerprint and made
`validate_resume_input_fingerprint` reject a valid resume with
`ValueError: Standalone resume input file changed since the checkpoint was saved`.

This PR:

- introduces a shared `discover_jsonl_shards()` and excludes
  `<name>.errors.jsonl`, `<name>.discarded.jsonl`, and `<name>.committed.jsonl`
  from directory discovery;
- uses the same discovery in `build_input_fingerprint`, so the store and the
  resume check agree on what counts as a training shard;
- reports a directory that contains only sidecars instead of silently treating
  it as empty;
- rejects an explicit sidecar path (`feature_store.path=.../foo.errors.jsonl`)
  at load time with `ValueError` instead of failing later with `KeyError` during
  training;
- leaves normal multi-shard and normal single-file behavior unchanged.

Base revision: `bad93cf865255f8f8f34ae6bf869cf46d2ae64c1` (current `main`).
Patch file: `fix.patch`. NPU reproduction script: `npu_test_pr204.py`.

## Behavior summary

| Input | Before | After |
| --- | --- | --- |
| Directory with shards + sidecars | sidecars indexed | sidecars skipped |
| Directory with only sidecars | sidecars indexed, `KeyError` at read | `FileNotFoundError` listing ignored sidecars |
| Explicit `foo.jsonl` shard | read | read (unchanged) |
| Explicit `foo.errors.jsonl` sidecar | accepted, `KeyError` at read | `ValueError` at load |
| Resume fingerprint, sidecar appended/deleted | fingerprint changes -> resume rejected | fingerprint unchanged |
| Resume fingerprint, real shard changed | changes | changes (unchanged) |

## Duplicate-work check

Searched issues and PRs in `verl-project/verl-SpeCo` for `errors.jsonl`,
`JsonlTokenReplay`, `jsonl_token_replay`, `feature store`, `sidecar`, and
`discarded`:

- No open or closed issue/PR matches this fix.
- #133 ("add a JSONL scanner") is unrelated: it adds a standalone response
  scanner tool and does not touch `JsonlTokenReplayFeatureStore`.
- #152 and #190/#196 concern other standalone paths.
- `.committed.jsonl` is added to the exclusion list pre-emptively; it is written
  by the `sglang_feature_client` path introduced in #178.

## Does this PR introduce a user-facing change?

It changes input discovery for directory-mode JSONL feature stores: producer
sidecars are no longer treated as training shards, and an explicit sidecar file
path is now rejected at load time. Normal multi-shard directories and normal
single-file inputs are unchanged.

## How was this patch tested?

CPU regression:

```bash
PYTHONPATH="$PWD" python -m pytest -q \
    tests/unit/test_draft_feature_store.py \
    tests/unit/test_standalone_resume.py
# 143 passed
```

New cases:

- `test_jsonl_token_replay_directory_skips_producer_sidecars`
- `test_jsonl_token_replay_directory_with_only_sidecars_reports_them`
- `test_jsonl_token_replay_explicit_sidecar_path_is_rejected` (parametrized over
  the three sidecar suffixes)
- `test_resume_ignores_jsonl_sidecar_changes`
- `test_input_fingerprint_reports_jsonl_directory_with_only_sidecars`

Manual before/after on `bad93cf`:

```text
before: ['samples.jsonl:0', 'samples.jsonl.discarded.jsonl:0', 'samples.jsonl.errors.jsonl:0']
after:  ['samples.jsonl:0']
```

Actual NPU test (Ascend910, `torch 2.10.0+cpu` + `torch_npu 2.10.0.post7`):
a real `Qwen3` tiny model is trained on `npu:0` from samples read out of a
sidecar-laden directory. Before the fix the sidecars are discovered and
`read()` raises `KeyError`, and sidecar churn invalidates the resume
fingerprint; after the fix all samples read and step on NPU, resume is stable,
and a real shard change is still detected.

```text
[discovery] keys=['responses.jsonl:0','responses.jsonl:1','responses.jsonl:2']
[npu] steps=3 losses=[12.022388, 11.748742, 11.87711]
[resume] fp_equal_after_sidecar_churn=True resume_ok=True
[resume] real_shard_change_detected=True
[result] PASS
```

`git apply --check fix.patch` passes on `bad93cf`.

## Notes / scope

- Filtering is filename-suffix based. A real training shard named
  `*.errors.jsonl`, `*.discarded.jsonl`, or `*.committed.jsonl` is skipped in
  directory mode and rejected as an explicit file; rename such data or pass a
  directory whose shards use a different suffix.
- The patch deliberately does not change tail-read behavior for a file that is
  still being appended. Skipping non-newline-terminated lines would silently
  drop a valid final record written without a trailing newline; that semantic
  needs a separate decision. This PR only prevents non-training sidecars from
  entering the sample list.
- The producer and loader sharing a directory is a normal setup; the fix keeps
  directory mode usable without requiring users to delete or move logs.

