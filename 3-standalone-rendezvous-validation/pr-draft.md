# Reject conflicting rendezvous settings in the direct draft launcher

## Summary

The direct draft launcher currently accepts `standalone=true` together with `master_addr` or `master_port`. It forwards `--standalone` to torchrun, while the configured address and port appear only among the arguments to the training module. The workers receive an automatically selected endpoint. If that endpoint uses a hostname that workers cannot resolve or reach, the job can time out before the first training step.

Validate the combination when constructing the direct torchrun command. The error explains how to select a fixed endpoint or keep automatic rendezvous. Document the setting and add regression cases for address only, port only, and both together.

The guard belongs to the direct command builder because launch configuration parsing is shared with the Ray launcher. The change keeps that shared parsing path available to Ray. [Direct command builder](https://github.com/verl-project/verl-SpeCo/blob/bad93cf865255f8f8f34ae6bf869cf46d2ae64c1/verl_speco/draft_train_launcher.py#L196-L222) · [Ray argument normalization](https://github.com/verl-project/verl-SpeCo/blob/bad93cf865255f8f8f34ae6bf869cf46d2ae64c1/verl_speco/standalone_tq_training_launcher.py#L1957-L1960)

## Related work and duplicate check

Open Issue and PR searches in verl-SpeCo for `rendezvous` / `standalone`, `master_addr` / `standalone`, and `torchrun` / `standalone` found no matching fix. The related results in verl concern rollout recovery and weight transfer. PyTorch #150532 discusses hostname resolution in torchrun. This change validates the SpeCo launcher inputs before torchrun starts. [PyTorch #150532](https://github.com/pytorch/pytorch/issues/150532)

## Verification

Base revision `bad93cf865255f8f8f34ae6bf869cf46d2ae64c1`. Checks ran on an isolated checkout with CPU PyTorch. The accompanying patch applies to this base.

```bash
python -m pytest -q -ra \
    tests/unit/test_draft_train_launcher.py \
    tests/unit/test_standalone_tq_training_launcher.py

ruff check verl_speco/draft_train_launcher.py tests/unit/test_draft_train_launcher.py
ruff format --check verl_speco/draft_train_launcher.py
git diff --check
```

- The three added cases failed against the original launcher with `DID NOT RAISE`, then passed with the guard.
- The launcher test suites passed **159 tests**.
- CLI dry runs rejected all three conflicts. Omitting `standalone` with a fixed endpoint still selected the fixed torchrun arguments.
- Both valid execution modes, automatic and fixed rendezvous, completed an `all_reduce` with two CPU Gloo workers. The production IPv6 timeout scenario remains to be reproduced on the affected host.
- Ruff, whitespace checks, and applying the patch to the base revision passed.

## AI assistance

Codex assisted with the implementation, regression tests, and draft text. The upstream submitter should review the changed lines and rerun the relevant tests before submission.

## 中文审阅

修复落在直接 torchrun 命令构造处。用户同时显式开启自动 rendezvous 和指定固定地址或端口时，会在启动 worker 前收到明确错误和修正提示。三种冲突组合在旧代码上均复现，修复后直接 launcher 和 Ray launcher 的回归测试共 159 项通过。合法的自动和固定两种模式都通过了双进程 CPU Gloo 验证。
