# 12 - Hidden-state sanitization

- Issue: [issue.md](issue.md)
- PR draft: [pr.md](pr.md)
- Final patch: [patches/hidden-state-sanitization.patch](patches/hidden-state-sanitization.patch)
- Branch-hit evidence: [evidence/branch-hit.md](evidence/branch-hit.md)
- Test evidence: [evidence/test-results.md](evidence/test-results.md)
- Current NPU revalidation: [evidence/current-revalidation.md](evidence/current-revalidation.md)

Patch SHA-256:
`179c96a76f637e0e840d046132bcbf3fde191afe148fd5c3e7ecaecd209233c6`

Core benefit: long-sequence BF16/FP16 sanitizer temporary memory falls by
60-80%; the 64K BF16 case drops from 15,360.1 MiB to 3,072.7 MiB.
