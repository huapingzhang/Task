perf(dspark): reuse concatenated context features

Pass the training batch tensor directly to the shared context projector and
keep support for callers that supply per-layer inputs separately. Cover
projection and gradient equivalence, invalid shapes, the DSpark launch path,
and the DSV4-DSpark training path.

Pin the DSV4-DSpark backward test's anchors through the batch keys that
compute_loss reads, and fail the test if anchor sampling runs.
