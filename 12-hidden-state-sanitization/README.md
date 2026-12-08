# 12 - Hidden-state sanitization

- Issue: [issue.md](issue.md)
- PR draft: [pr.md](pr.md)
- Final patch: [patches/hidden-state-sanitization.patch](patches/hidden-state-sanitization.patch)

Patch SHA-256:
`06c01eba314face145caa4e5b72c6fec8fba1c8777cb52cf72a00e49e5c33c6f`

Core benefit: long-sequence BF16/FP16 sanitizer temporary memory falls by
60-80%; the 64K BF16 case drops from 15,360.1 MiB to 3,072.7 MiB.
