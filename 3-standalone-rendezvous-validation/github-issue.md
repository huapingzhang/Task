# 单机 torchrun launcher 会忽略与 standalone=true 同时配置的固定地址和端口

## 实际影响

以单机 8 卡训练为例。8 个 worker 启动时要通过同一个地址和端口建立通信。如果机器的主机名解析不稳定，用户可以指定 `127.0.0.1:29551`，让它们通过本机地址建立通信。但脚本同时开着 `standalone=true` 时，这个固定地址不会生效，worker 仍会使用自动选出的地址。

如果自动选出的地址可用，训练通常能正常启动，用户可能察觉不到配置被忽略。如果该地址无法解析或连接，worker 可能在初始化时持续重试，作业启动超时，跑不到第一个训练 step。这个问题的工程价值是让启动配置可以预期，并在提交冲突配置后立即给出原因。

## 触发场景

用 `python -m verl_speco.draft_train_launcher` 启动单机训练，显式设置 `speco.draft_training.standalone=true`，同时传入 `speco.draft_training.master_addr` 或 `speco.draft_training.master_port`。例如，DSV4-DSpark 的独立训练示例已经设置了 `standalone=true`。如果用户在这个启动命令中再加固定地址或端口，就会触发冲突。 [DSV4-DSpark 示例](https://github.com/verl-project/verl-SpeCo/blob/bad93cf865255f8f8f34ae6bf869cf46d2ae64c1/examples/run_dsv4-flash_drafter_dspark_separate_training.sh#L61-L62)

这里的 `standalone` 选择的是 **torchrun 如何建立 rendezvous**，即各训练进程从哪个地址和端口汇合。单机训练也可以使用固定地址。GLM-5.3 示例所调用的 Ray launcher 采用自己的 worker 启动流程，本 Issue 的复现入口是直接调用 torchrun 的 launcher。 [torchrun 入口](https://github.com/verl-project/verl-SpeCo/blob/bad93cf865255f8f8f34ae6bf869cf46d2ae64c1/verl_speco/draft_train_launcher.py#L196-L222) · [Ray 入口](https://github.com/verl-project/verl-SpeCo/blob/bad93cf865255f8f8f34ae6bf869cf46d2ae64c1/examples/run_qwen3-8b_drafter_dspark_separate_training.sh#L143-L148)

## 当前行为和影响

launcher 接受两套设置。它把固定地址和端口保留在转交给训练模块的 Hydra 参数中，生成的 torchrun 参数则使用 `--standalone`。因此，训练配置仍显示指定的固定地址，worker 使用的是 torchrun 自动选择的地址和端口。只传固定地址或端口且省略显式 `standalone` 时，当前解析逻辑会默认选择固定 rendezvous。 [配置解析](https://github.com/verl-project/verl-SpeCo/blob/bad93cf865255f8f8f34ae6bf869cf46d2ae64c1/verl_speco/draft_train_launcher.py#L122-L150) · [命令构造](https://github.com/verl-project/verl-SpeCo/blob/bad93cf865255f8f8f34ae6bf869cf46d2ae64c1/verl_speco/draft_train_launcher.py#L196-L222)

启动卡顿是另一层现象。自动模式可能把基于主机名的 `MASTER_ADDR` 下发给 worker。若 worker 所在环境无法把该主机名解析成可用、可连接的地址，进程可能在创建分布式进程组时持续重试，出现在第一个训练 step 之前。单条 IPv6 解析告警只能说明一次地址解析尝试失败。要确认启动故障，以 worker 实际收到的地址、连接超时和进程组是否初始化完成为准。 [PyTorch 地址选择](https://github.com/pytorch/pytorch/blob/main/torch/distributed/elastic/rendezvous/api.py) · [SpeCo 进程组初始化](https://github.com/verl-project/verl-SpeCo/blob/bad93cf865255f8f8f34ae6bf869cf46d2ae64c1/verl_speco/trainer/draft_training_loop.py#L4081-L4099)

## 最小复现

在安装了项目依赖的仓库根目录执行。dry-run 只打印命令。

```bash
for mode in true false; do
    python -m verl_speco.draft_train_launcher --dry-run \
        speco.draft_training.nnodes=1 \
        speco.draft_training.node_rank=0 \
        speco.draft_training.standalone="$mode" \
        speco.draft_training.master_addr=127.0.0.1 \
        speco.draft_training.master_port=29551
done
```

检查打印命令中 **`-m verl_speco.draft_train` 之前**的参数。该部分由 torchrun 解析。当前的 `true` 组只有 `--standalone`，`false` 组携带 `--node_rank=0 --master_addr=127.0.0.1 --master_port=29551`。模块名之后的 `speco.draft_training.master_addr=...` 和 `master_port=...` 由训练模块读取。

本地在 `bad93cf` 上用同一个 launcher 做了双进程 CPU Gloo 验证。两组均指定 `127.0.0.1:45493`，只切换 `standalone`。

| 配置 | 两个 worker 实际收到的 rendezvous 地址 | 结果 |
| --- | --- | --- |
| `standalone=true` | 本机主机名及自动选择的端口 `46549` | 正常完成 `all_reduce` |
| `standalone=false` | `127.0.0.1:45493` | 正常完成 `all_reduce` |

该实验确认了固定配置被忽略。IPv6 启动卡顿仍需在故障环境复现。

## 期望行为

在构造或启动 torchrun 之前，发现 `standalone=true` 与显式 `master_addr` 或 `master_port` 同时生效时，直接报配置错误。错误提示写明冲突字段，并提示将 `standalone` 设为 `false` 来使用固定地址，或移除固定地址配置来使用自动模式。

当前单机规避方式为 `nnodes=1`、`standalone=false`、`node_rank=0`、`master_addr=127.0.0.1`，并选择一个未占用的 `master_port`。

## 验收

- 补充 CPU 回归用例，分别覆盖 `standalone=true` 和单独指定地址、单独指定端口、同时指定地址和端口。三种组合均在启动 worker 前报出具体冲突。
- 验证单机纯自动模式仍生成 `--standalone`，显式固定模式生成对应 torchrun 参数，省略 `standalone` 且提供固定配置时仍选用固定模式。
- 若需确认生产卡顿，在原故障机器和同一容器中重复启动 A/B，记录 worker 的 `MASTER_ADDR`、`MASTER_PORT`、进程组初始化耗时以及首个训练 step 是否完成。
