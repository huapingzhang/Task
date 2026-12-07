# [Bug][Standalone] JSONL feature store ingests producer sidecar files as training shards

## Environment

- Repository: `verl-project/verl-SpeCo`
- Revision: `bad93cf865255f8f8f34ae6bf869cf46d2ae64c1` (current `main`)
- Python 3.12; the reproduction runs on CPU and does not need an NPU or a model.

## What happens

`JsonlTokenReplayFeatureStore` accepts either a single JSONL file or a directory
of JSONL shards. In directory mode it discovers inputs with:

```python
files = sorted(self.path.glob("*.jsonl"))
```

The standalone data generator writes failed requests and discarded samples
next to the training output:

- `standalone_data_generate.py:628` opens `<output_path>.errors.jsonl`
- `examples/glm53-train/generate_responses.py:477-478` also creates
  `<output_path>.errors.jsonl` and `<output_path>.discarded.jsonl`

Both names end in `.jsonl`, so pointing `feature_store.path` at the output
directory (a supported input mode) indexes these sidecars as replay samples.
They do not contain `input_ids`/`loss_mask` or `conversations`, so reading
them fails with `KeyError` (or `JSONDecodeError` for a partially written
record). The failure happens at read time, after the bad keys have already
entered the sample sequence.

- Discovery: https://github.com/verl-project/verl-SpeCo/blob/bad93cf865255f8f8f34ae6bf869cf46d2ae64c1/verl_speco/trainer/feature_store.py#L914-L921
- Producer: https://github.com/verl-project/verl-SpeCo/blob/bad93cf865255f8f8f34ae6bf869cf46d2ae64c1/verl_speco/standalone_data_generate.py#L628
- Example sidecars: https://github.com/verl-project/verl-SpeCo/blob/bad93cf865255f8f8f34ae6bf869cf46d2ae64c1/examples/glm53-train/generate_responses.py#L477-L478

## Minimal reproduction

```bash
git clone https://github.com/verl-project/verl-SpeCo.git
cd verl-SpeCo
git checkout bad93cf865255f8f8f34ae6bf869cf46d2ae64c1
PYTHONPATH="$PWD" python - <<'PY'
from pathlib import Path
import tempfile

from verl_speco.trainer.feature_store import JsonlTokenReplayFeatureStore

root = Path(tempfile.mkdtemp(prefix="speco-jsonl-sidecar-"))
(root / "samples.jsonl").write_text(
    '{"input_ids":[1,2,3],"loss_mask":[0,1,1]}\n'
)
(root / "samples.jsonl.errors.jsonl").write_text('{"error":"request failed"}\n')
(root / "samples.jsonl.discarded.jsonl").write_text('{"reason":"too long"}\n')

store = JsonlTokenReplayFeatureStore(root, read_only=True)
print(list(store.iter_keys(shuffle=False)))
for key in store.iter_keys(shuffle=False):
    try:
        store.read(key)
    except Exception as error:
        print(key, type(error).__name__, error)
PY
```

Actual output on `bad93cf`:

```text
['samples.jsonl:0', 'samples.jsonl.discarded.jsonl:0', 'samples.jsonl.errors.jsonl:0']
samples.jsonl.discarded.jsonl:0 KeyError 'jsonl_token_replay sample must contain input_ids/loss_mask or conversations'
samples.jsonl.errors.jsonl:0 KeyError 'jsonl_token_replay sample must contain input_ids/loss_mask or conversations'
```

Expected: only `samples.jsonl:0` is discovered and read. The sidecars are
operational logs, not training data.

## Root cause

The directory contract is "every `*.jsonl` file is a training shard". It does
not account for the producer's sidecar naming. The producer and loader share a
directory in normal operation, so a legal directory input contains files that
are not training shards.

This does not affect the single-file form (`path=/data/responses.jsonl`).
It affects directory form (`path=/data`) where the producer's sidecars live
next to the output.

## Proposed fix

- In directory mode, exclude `<name>.errors.jsonl` and `<name>.discarded.jsonl`.
- Keep single-file and multi-shard behavior unchanged. An explicit file path is
  user intent, so it is not filtered; only implicit directory discovery changes.

## Impact

- Directory-mode conversion/training currently fails when the directory
  contains the generator's sidecars.
- Users have to point at one exact file or delete the logs before reading.
- No numerical change; this is an input-discovery fix.

## Related, out of scope

A reader that scans a file while a producer is still appending can still index
an incomplete trailing record until the write finishes. That needs a separate
decision about tail-read semantics and is intentionally not changed here, to
avoid silently dropping a valid final record that has no trailing newline.

## Acceptance

- New test covers sidecars skipped in directory mode; normal single-file and
  multi-shard inputs remain unchanged.
- `python -m pytest -q tests/unit/test_draft_feature_store.py` passes.
