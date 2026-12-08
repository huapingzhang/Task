# SPECO-002 submission bundle

This directory contains a self-contained patch and submission text for
`verl-project/verl-SpeCo` at:

```text
bad93cf865255f8f8f34ae6bf869cf46d2ae64c1
```

Files:

- `SPECO-002.patch` - apply with `git apply`.
- `ISSUE_ZH.md` - Chinese Issue draft.
- `PR.md` - English PR title and description.
- `EXPLAIN_ZH.md` - plain-language explanation.
- `SHA256SUMS` - checksums of the files above.

Apply:

```bash
git checkout bad93cf865255f8f8f34ae6bf869cf46d2ae64c1
git apply /path/to/SPECO-002.patch
```

Verify:

```bash
PYTHONPATH="$PWD:$PWD/tests/integration" python -m pytest -q \
  tests/unit/test_draft_feature_loader_filters.py \
  tests/integration/test_dspark_trainer_backend.py
```

Expected:

```text
143 passed
```
