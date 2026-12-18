# `verl-SpeCo` PR 技术点与前置知识全景指南

> 本文档整理了 [huapingzhang](https://github.com/verl-project/verl-SpeCo/pulls/huapingzhang) 在 `verl-project/verl-SpeCo` 仓库提交的 **14 个 PR**（涵盖 #198, #204, #212, #215, #227, #228, #229, #233, #235, #237, #240, #242, #243, #245）。
>
> 考虑到阅读时可能对底层背景不够熟悉，**第一部分会从零梳理所有核心前置知识**，**第二部分再按专题逐一拆解每个 PR 的痛点、核心技术点与改动文件**。

---

## 第一部分：核心前置知识图谱

这 14 个 PR 几乎都围绕**“如何高效、稳定地训练大模型的投机采样草稿模型（Drafter）”**展开。理解下面这些核心问题、架构概念与术语表，就能看懂全部 PR 的设计动机。

### 0. `verl-SpeCo` 是什么？解决什么问题？

#### 0.1 它解决什么核心痛点？
在大模型强化学习（RL，如 GRPO / PPO，尤其是长推理链 Long-Reasoning 任务）中，整个训练过程绝大部分时间都卡在 **Rollout（生成回复）** 阶段——因为大模型自回归生成非常慢。

- **直接用投机采样加速 RL Rollout 行不行？**
  - 常规做法是用一个**静态的、预先训好的** Drafter（草稿模型）去加速推理引擎（vLLM / SGLang）。
  - **问题在于**：在 RL 训练过程中，Actor（Target 大模型）的策略权重在**不断更新（evolving RL policy）**！大模型说话风格和分布一变，原本静态的草稿模型猜不准了，**接受率（Acceptance Rate / Acceptance Length）会持续下降**，投机采样加速效果就会退化甚至变成负优化。
- **`verl-SpeCo` 的解法**：
  - 它是基于字节/开源社区 RL 框架 [`verl`](https://github.com/verl-project/verl) 构建的**免侵入扩展系统**（import-only extension，不修改上游 verl 代码），定位是 **A Unified Training System for Speculative Drafters（统一的投机草稿模型训练系统）**。
  - 它既支持在 RL 训练中做**在线协同训练（Online Co-Training）**，也支持先跑**独立离线训练（Standalone Training）**产出一个可部署或用于初始化的 Drafter。

#### 0.2 什么是协同训练（Co-Training）？
**协同训练（Co-Training）** 指的是：**在主模型（Actor / Target）进行 RL 训练的同时，同步（或异步）地用 RL Rollout 产生的数据与特征来在线更新 Drafter，并把更新后的 Drafter 权重热更新（Hot-Update）回推理引擎，让加速效果一直保持在线。**

整个在线协同训练的核心调度闭环是 **`collect → train → publish`**：
1. **Collect（收集）**：直接复用 RL Rollout 阶段已经生成的回复（responses）和旧策略的隐藏特征（features），零额外大模型推理成本地攒出训练数据（也支持从 Replay Buffer 混合难样本）。
2. **Train（训练）**：用分布式训练后端更新 Drafter 权重（支持同步训练、异步训练，以及利用 Rollout 尾部空闲窗口的 **Bubble Time** 训练）。
3. **Publish（发布/热更新）**：在 Rollout 安全检查点把训好的 Drafter 权重**热更新**到 vLLM / SGLang 推理引擎中，**无需重启整个 RL 训练任务**。
4. **Acceptance-Guided Control（基于接受率的动态控制，如 Train+Freeze）**：当发现 Drafter 已经适应得很好、继续训收益不高时，自动**暂停（Freeze）** Drafter 更新以省算力；当接受率下降时再恢复训练（Resume）并混入难样本（Hard Samples）。官方评测中 Qwen3-8B + DSpark 的异步 Train+Freeze 实现了 **1.50× (GPU)** 和 **1.58× (Ascend NPU)** 的端到端 step 加速。

#### 0.3 核心名词速查表（Glossary）

| 名词 | 英文全称 / 原文 | 通俗解释 |
| --- | --- | --- |
| **Target Model / Actor** | 目标模型 / 策略模型 | 真正要训的大模型（也是推理时的“裁判/验证者”），参数量大、生成慢但准。 |
| **Drafter / Draft Model** | 草稿模型 | 轻量级小模型，负责一次快速“猜”出多个候选 token，交由 Target Model 一次并行验证。 |
| **Speculative Decoding** | 投机采样 / 推测解码 | “小模型猜 + 大模型并行验”的无损推理加速技术。 |
| **Acceptance Length** | 平均接受长度 | 每一轮验证平均能采纳多少个草稿模型猜的 token，是衡量 Drafter 好坏的核心指标。 |
| **Co-Training** | 在线协同训练 | RL 训大模型的过程中，一边收集 rollout 特征一边在线微调 Drafter 并热更新到推理引擎。 |
| **Standalone Training** | 独立训练（离线训练） | 针对一个固定权重的 Target Model，单独生成特征并训练 Drafter（用于直接部署或作为协同训练的初始权重）。 |
| **Hot-Update** | 热更新 | 不重启 vLLM/SGLang 推理服务，直接把新训好的 Drafter 权重替换进去继续服务。 |
| **Bubble Time** | 气泡时间训练 | 在同步 RL Rollout 中，先跑完生成的卡会空闲等待慢卡（长尾效应），把这段“气泡时间”用来跑 Drafter 优化步。 |
| **Train+Freeze** | 训-冻结合调度 | 根据接受率动态决定当前是继续训练 Drafter 还是冻结（跳过更新），最大化端到端收益。 |
| **Feature Store / Replay** | 特征存储 / 令牌重放 | 离线或在线把 Target Model 算出来的 `hidden_states` 等特征存成 JSONL/分片文件，供 Drafter 反复读取训练。 |
| **Sidecar** | 伴生文件 | 数据流水线在主 `.jsonl` 旁额外写入的状态日志，如 `.errors.jsonl`、`.discarded.jsonl`、`.committed.jsonl`。 |
| **EAGLE / EAGLE3** | — | 经典的自回归特征外推草稿架构，支持多步预测（`TTT`）与目标词表向草稿词表映射（`t2d`）。 |
| **DFlash / DFlash2 / Domino / DSpark** | — | 基于块级并行（Block Diffusion）的草稿架构家族，通过 Anchor 采样一次预测一整块 token；DSpark 额外带 Confidence Head 等。 |
| **Anchor / Block Size** | 锚点 / 块大小 | 在序列中采样的起点位置（`num_anchors` 个），每个锚点后接 `block_size` 个待并行预测的噪声/掩码位置。 |
| **Draft-OPD / SpecOPD** | On-Policy Distillation | 基于草稿模型自身提议（proposals）或在线策略轨迹做蒸馏的训练目标（涉及 `observed`、`visible`、`rejected` 等张量）。 |
| **VAT** | Verification-Aware Training | 验证感知训练目标，让 Drafter 的训练目标更贴合实际投机验证时的接受机制。 |
| **TTT** | Test-Time Training / 多步预测步数 | 在 EAGLE3 中指草稿模型连续自回归展开预测的步数（如 `TTT=1` 单步、`TTT=4` 四步）。 |
| **t2d** | Target-to-Draft Mask | 目标大模型词表（如 128K）到草稿小模型裁剪词表（如 32K）的布尔映射掩码。 |
| **RoPE / YaRN** | Rotary Position Embedding / Yet another RoPE extensioN | 旋转位置编码 / 长上下文外推：给注意力注入位置信息；YaRN 通过分频缩放突破预训练长度限制。 |
| **SDPA / SWA** | Scaled Dot-Product Attention / Sliding Window Attention | PyTorch 标准缩放点积融合注意力接口 / 滑动窗口注意力（限制每个 token 只看前 $W$ 个历史 token）。 |
| **CE / Soft CE** | Cross-Entropy / Soft Cross-Entropy | 交叉熵损失（硬标签分类） / 软交叉熵（对齐老师模型的完整概率分布，用于蒸馏）。 |
| **KV Cache** | Key-Value Cache | 键值缓存：自回归生成时把前面算过的 Key/Value 存下来直接复用，避免重复计算。 |
| **RL / SFT** | Reinforcement Learning / Supervised Fine-Tuning | 强化学习 / 监督微调（大模型后训练的两大核心阶段）。 |
| **PPO / GRPO** | Proximal Policy Optimization / Group Relative Policy Optimization | 主流大模型 RL 算法；GRPO 对同一题生成一组回复互相对比打分，无需单独的价值网络。 |
| **DDP / FSDP2** | Distributed Data Parallel / Fully Sharded Data Parallel (v2) | PyTorch 分布式数据并行（每卡存完整模型） / 全分片数据并行（参数、梯度、优化器状态切片分散到多卡）。 |
| **BF16 / FP16 / FP32** | Brain Floating Point 16 / Half-Precision 16 / Single-Precision 32 | 半精度（2 字节，省显存、算得快）与单精度（4 字节，精度高）。 |
| **OOM** | Out Of Memory | 显存（或内存）溢出报错。 |
| **HBM / SRAM** | High Bandwidth Memory / Static Random-Access Memory | GPU/NPU 的主显存（容量大但相对慢） / 芯片内部高速片上缓存（容量小但极快）。 |
| **CANN** | Compute Architecture for Neural Networks | 华为昇腾（Ascend NPU）的异构计算软件栈（角色类似 NVIDIA CUDA）。 |
| **MHA / GQA / MQA** | Multi-Head / Grouped-Query / Multi-Query Attention | 多头注意力 / 分组查询注意力（多 Query 共享一组 KV 省显存） / 多查询注意力。 |
| **Activation Checkpointing** | 激活检查点（梯度重计算） | 前向不存中间激活值、反向需要时重算一遍，用时间换显存。 |
| **Chunked Loss Replay** | 分块 Loss 重计算 | 大词表算交叉熵时按行切块计算，不保存完整 `[N, Vocab]` 大矩阵，大幅降低峰值显存。 |
| **D2H Sync** | Device-to-Host Synchronization | 加速器（NPU/GPU）与 CPU 之间的同步等待（如 `.item()`），会打断异步流水线、拖慢训练。 |

---

#### 0.4 通俗白话版：常见底层概念一次搞懂

如果你对分布式训练或大模型内部机制不熟，下面用**大白话 + 类比**解释文档里反复出现的几个核心词：

1. **Ray 是什么？—— 分布式集群的“总包工头”**
   - 跑大模型 RL 训练通常要用到几十张卡，而且不同卡干的活不一样：有的卡在跑 **vLLM 推理生成**（Rollout），有的卡在跑 **大模型梯度更新**（Actor），有的卡在跑 **小模型更新**（Drafter）。
   - **Ray** 是一个 Python 分布式调度框架。`verl` 用它来当“包工头”：在多机多卡上自动拉起各个角色的工作进程（Workers）、给每组进程分配几张 GPU/NPU、并帮它们在进程之间传数据。没有 Ray，你就得自己手动写一堆复杂的进程启动和通信代码。

2. **Anchor（锚点）和 Block Size（块大小）是什么？—— 块级并行的“填空起点”**
   - 传统小模型（如 EAGLE）猜词像“接龙”：猜完第 1 个字，才能猜第 2 个字，再猜第 3 个字。
   - DFlash / DSpark 换了个思路（**Block Diffusion**）：在训练序列里随机或按规则挑出几个真实位置，叫做 **Anchor（锚点）**；然后在每个锚点后面连续挂上 `block_size` 个空白占位符（比如 16 个 `[MASK]`），让小模型**一次前向同时把这 16 个空全填出来**。
   - **Inactive Anchor（非活跃锚点）**（PR #245）：有时候预算分配了 `num_anchors` 个名额，但因为这段对话太短、或者某些区域不算 Loss，导致一部分锚点其实是“无效的/被 mask 掉的”。跳过它们就能省下一大截算力和显存。

3. **Hidden States / Context Features（隐藏状态）是什么？—— 大模型的“思考草稿纸”**
   - 一个词输入大模型后，经过几十层神经网络计算，每层都会输出一串向量，这就是 **Hidden States**。
   - 相比于最终只告诉你“选哪个词”，Hidden States 里包含了模型对上下文的全部理解以及“接下来打算怎么说”的丰富信息。
   - DFlash/DSpark 会把 Target 大模型**好几层的 Hidden States 拼在一起**作为 **Context Features** 喂给小模型——相当于老师直接把自己的“思考笔记”递给学生看，学生自然猜得又快又准。

4. **Rollout 是什么？—— 让模型“做题写完整过程”**
   - 在强化学习（RL）里，给大模型一道数学题，让它自己从头到尾生成完整推理过程和答案，这个“自由发挥生成样本”的阶段就叫 **Rollout**。它是整个 RL 训练里最耗时的部分，所以才需要投机采样来加速。

5. **Logits 和词表投影（Vocab Projection）是什么？—— 给 15 万个词逐一打分**
   - 模型最后算完得到的向量维度通常是几千（如 `hidden_size=4096`），要决定下一个词输出什么，必须把它乘以一个巨大的输出矩阵（LM Head），变成长度为**词表大小**（如 `128,256` 或 `150,000`）的分数向量，这个分数就叫 **Logits**。
   - 因为词表太大，如果一次对几万个 token 算 Logits，光这张分数表就会占掉十几 GB 显存（PR #228、#240 就是在切块算这个，避免爆显存）。

6. **Activation（激活值）与 OOM 是什么？**
   - 训练模型分两步：**前向传播**（算结果和 Loss）和**反向传播**（算梯度来更新权重）。
   - 为了能算出反向传播的梯度，PyTorch 默认要把前向每一步的中间计算结果都存在显存里，这些中间结果就是 **Activation（激活值）**。序列越长，激活值呈倍数暴涨，一旦超出显卡/NPU 内存上限就会报 **OOM（Out Of Memory，显存溢出）**。
   - **Activation Checkpointing（PR #229）** 的本质就是：前向时故意“算完就扔”不存中间结果，等反向需要时再临时重新算一遍。

7. **Autocast / 混合精度（BF16 vs FP32）是什么？**
   - **BF16**（2 字节）算得快、省一半显存，但小数精度低；**FP32**（4 字节）精度高但占显存翻倍。
   - **Autocast（自动混合精度）** 就是让框架自动调度：矩阵乘法这种大头用 BF16 加速，而 Softmax、归一化、位置编码频率计算这种对精度敏感的算子临时切回 FP32。如果代码没写好，不小心把整张大表转成了 FP32，显存就会瞬间暴涨（PR #212 就是修这个问题）。

8. **DDP / FSDP2 / Rank 是什么？**
   - **Rank**：多卡训练时每张卡的编号（Rank 0、Rank 1……）。
   - **DDP**：每张卡都放一份完整模型，各自算不同的数据，算完后大家把梯度加起来求平均（AllReduce）。
   - **FSDP / FSDP2**：当模型太大一张卡放不下时，把模型参数、梯度、优化器状态切片分散存到多张卡上，算到哪一层再临时从其他卡拼起来用。
   - 所有卡必须走完全一样的计算通信流程，如果某张卡因为数据全空而直接“偷懒跳过计算”，别的卡就会一直等它同步，导致程序**卡死（Hang）**（这就是 PR #245 要留 1 个 Dummy Anchor 的原因）。

9. **GRPO / PPO 是什么？—— 为什么长推理 RL 特别需要投机采样？**
   - **PPO / GRPO** 是大模型最常用的强化学习算法。其中 **GRPO**（`verl-SpeCo` 论文实验用的就是它）的思路是：同一道题让模型一次生成一组（比如 8 条或 16 条）不同的解题过程，组内互相比较得分，答得好的多学、答得差的少学。
   - 因为每道题都要生成一大组、且每条可能长达几千上万个 token 的推理过程，**Rollout 生成耗时占了大头**，所以用投机采样来加速 Rollout 对端到端训练提速极其明显。

10. **vLLM / SGLang 与 KV Cache 是什么？**
    - **KV Cache（键值缓存）**：大模型每吐出一个新字，都需要和前面所有字算一次注意力。把前面已经算过的 Key 和 Value 矩阵存下来，下次直接复用而不用从头算，这就是 KV Cache。
    - **vLLM / SGLang**：专门用来高吞吐跑大模型推理的引擎（类似“高效发车调度站”），通过分页管理 KV Cache（PagedAttention）和动态组批把显卡吃满。`verl-SpeCo` 训练完 Drafter 后，就是把新权重热更新到 vLLM / SGLang 里加速下一轮 Rollout。

11. **On-Policy vs Off-Policy & Replay Buffer（在线数据 vs 回放池）**
    - **On-Policy（在线策略）**：用当前最新版本的模型刚生成的样本直接拿来训，数据新鲜但收集成本高。
    - **Replay Buffer（经验回放池）**：把之前攒下的特征/样本存起来，训练时再抽出来反复用（甚至专门挑以前猜不准的**难样本 Hard Samples** 混进来一起训），提高数据利用率。

12. **Soft Cross-Entropy（软交叉熵）vs Hard Cross-Entropy（硬交叉熵）**
    - **Hard CE（普通分类损失）**：只告诉模型“标准答案是词表里的第 100 号词（概率 1，其余全 0）”，非黑即白。
    - **Soft CE（蒸馏损失，PR #240）**：老师模型对词表给出一个软概率分布（比如“苹果 70%、梨 20%、香蕉 10%”），学生去逼近这整套概率分布，能学到“哪些词比较接近”的细腻知识。

13. **Packed Sequence（序列打包）与 Padding（填充）**
    - 一个 batch 里有的样本 500 字、有的 3000 字。传统 **Padding** 是把短样本后面补一堆无效占位符凑齐到 3000 字，白算很多空位置。
    - **Packing（打包）** 是把多条短样本首尾拼成一条连续长序列（如拼满 32K），只通过文档边界 Mask 告诉注意力“不同样本之间不许互相看”，从而把计算利用率拉满（PR #243 处理裁剪时就必须严格保住这些边界）。

14. **Causal Mask（因果掩码）与 Position IDs（位置编码序号）**
    - **Causal Mask** 规定“第 5 个字只能看第 1~5 个字，不能偷看第 6 个字”，保证语言模型按时间顺序生成。
    - **Position IDs（门牌号）** 告诉 RoPE 每个字排在整句话的第几位。PR #243 裁剪掉前缀无用 token 时，**局部 Mask 索引要重算，但绝对 Position IDs（门牌号）必须保留原值**，否则模型会误以为后面的字变成了句子开头。

15. **零拷贝视图（Zero-Copy View）vs 内存拷贝（Copy）**
    - PyTorch 里做简单切片（如 `x[:, :end]`）通常只是改一下内存指针和步长，**不分配新显存、不搬运数据**，叫零拷贝（Zero-Copy）。
    - 而 `torch.cat`（拼接）或 `index_select`（按不连续下标抽行）必须在显存里新开一块空间并把数据逐个搬过去。PR #215 和 #245 的核心思想之一就是**能用零拷贝切片就绝不重新拷贝**。

16. **`torch.compile` 与 Graph Break（图编译与断图）**
    - 默认跑 PyTorch 像“一句句解释执行 Python”，算子之间有调度开销；开启 `torch.compile` 后，PyTorch 会把一整段计算编译融合为底层高速机器码。
    - 但如果前向代码里出现“根据张量里算出来的值动态改变切片长度”或调用 `.item()` 读回 CPU，编译器就会被迫中断（**Graph Break**），甚至无法编译。所以很多动态优化（如 PR #242, #243, #245）在检测到正在 `torch.compile` 时会主动退回到静态安全路径。

17. **Non-Persistent Buffer（非持久化缓存）**
    - 模型里有些大表（比如 RoPE 的 $\cos/\sin$ 查找表）不是训练学出来的参数，而是随时能按公式算出来的运行时缓存。用 `register_buffer(..., persistent=False)` 注册后，保存 Checkpoint 时不会把这张大表写进硬盘权重文件里，节省存储空间（PR #227）。

18. **Host vs Device 与 H2D / D2H 传输**
    - **Host** 指 CPU 和主机内存（通常很大，几百 GB）；**Device** 指 GPU/NPU 及其显存（相对较小，几十 GB）。
    - **H2D**（Host-to-Device）是把数据从内存搬进显存（PR #233 分块流式搬运）；**D2H**（Device-to-Host）是把显存数据拉回 CPU（比如 `.item()` 取一个标量，会强制卡住异步流水线等待计算完成，PR #240 消除了这种同步）。

---

### 1. 投机采样（Speculative Decoding）与 Drafter 家族

#### 1.1 为什么需要投机采样？
大语言模型（LLM）在推理生成（Decode）阶段是**自回归**的：每生成 1 个 token，都要把几十上百 GB 的模型权重从显存读进计算单元，计算量很小但**访存带宽瓶颈极严重**。
- **核心思路**：找一个参数量小得多的小模型（**Draft Model / Drafter，草稿模型**）一次“猜”出接下来的 $K$ 个 token；然后让大而准的目标模型（**Target Model / Teacher，目标模型**）**一次前向并行验证**这 $K$ 个 token。只要猜中大部分，就能把原本 $K$ 次大模型访存压缩成 1 次，显著加速推理。
- `verl-SpeCo` 就是专门用来**训练这些 Drafter 模型**的框架（主要运行在昇腾 Ascend NPU 或 GPU 上）。

#### 1.2 仓库里的两大 Drafter 架构流派
1. **EAGLE / EAGLE3 流派**（涉及 PR #240, #242）
   - **做法**：把 Target Model 输出的**隐藏状态（Hidden States）**喂给一个轻量的 Draft 层，让它像普通自回归模型一样往后预测 $1$ 步或多步（多步预测步数常记为 `TTT` / `num_steps`）。
   - **训练目标（蒸馏）**：让 Draft 预测出的词表概率分布，去逼近冻结的 Target Head 算出来的分布（即 **Soft Cross-Entropy / 软交叉熵蒸馏**）。
   - **词表裁剪**：Target 词表往往很大（如 128,256），Draft 只预测高频子词表（如 32,000），中间通过 **target-to-draft (`t2d`)** 掩码映射对齐。

2. **DFlash / DFlash2 / Domino / DSpark 流派**（涉及 PR #198, #215, #227, #228, #229, #233, #235, #243, #245）
   - **Block Diffusion（块级并行草稿）**：不再一个一个猜，而是在序列中采样若干个**锚点（Anchor，数量为 `num_anchors`）**，在每个锚点位置展开一个长度为 `block_size` 的噪声/Mask 块，让 Draft Decoder **一次性并行预测整个块里的多个 token**。
   - **Target Context Feature（目标上下文特征）**：DFlash 系列会把 Target Model **多层（例如 5 层）的 hidden states 拼接起来**，经过一个共享的投影层（`Linear + RMSNorm`）压缩维度后，作为条件特征注入到 Draft Decoder 每一层的注意力中。
   - **家族变体**：
     - **DFlash**：基础块级扩散草稿模型。
     - **DFlash2**：在 DFlash 基础上引入了候选筛选器（Selector / top-k）等增强。
     - **Domino**：同属 DFlash 共享骨干的草稿变体。
     - **DSpark / DSV4-DSpark**：在 DFlash 骨干上增加了 **Confidence Head（置信度头）**、**`dspark_response_window_sampling`**（只在监督回复区间内采样锚点）等机制；`DSV4-DSpark` 是适配 DeepSeek-V4 风格的变体。
   - **OPD (`opd_trace` / `DraftOPDObjective`)**：On-Policy Distillation 相关的辅助训练目标（涉及 `observed`、`visible`、`rejected` 等张量）。

---

### 2. 训练显存构成与四大省显存技术

在长上下文（32K ~ 256K tokens）训练中，模型本身权重并不大，真正让设备 OOM（显存溢出）的是**前向激活值（Activations）和算子临时张量（Temporary Tensors）**。

1. **数据类型精度与显存占用（FP32 vs BF16/FP16）**
   - `BF16` / `FP16` 每个数占 **2 字节**，`FP32` 占 **4 字节**。
   - 算子在混合精度（`autocast`）下，为了数值稳定，像 Softmax、Log-Softmax、RoPE 频率、数值裁剪阈值检查经常需要 `FP32`。但如果把一个 `[Batch, 64K, 24576]` 的大张量整体转成 `FP32`，瞬间多占 **3 GiB+** 临时显存（PR #212 就是解决这个）。

2. **Activation Checkpointing（激活检查点 / 梯度重计算，Recompute）**（PR #229）
   - **正常训练**：前向传播时每一层的输出（激活值）都要留在显存里，等反向传播算梯度时用。序列一长，激活值直接爆显存。
   - **Checkpointing（以时间换空间）**：前向时**不保留**Decoder 每层的中间激活值，只保留该层的输入；反向传播走到这一层时，再临时**重新跑一遍这一层的前向**算出激活值来算梯度。
   - **Non-reentrant（非重入式）**：PyTorch 现代推荐的 `use_reentrant=False` 实现，对 DDP/FSDP 和复杂张量依赖更安全。

3. **Chunked Loss / Recompute（分块词表投影与 Loss 重计算）**（PR #228, #240）
   - **痛点**：大语言模型词表 $V$ 很大（32K ~ 150K+）。计算 Cross-Entropy Loss 时，如果一次性把 $N$ 个 token 的隐藏状态投影到词表：`[N, H] -> [N, V]`，哪怕 $N=16384, V=150000$，仅 `FP32` 的 Logits + LogSoftmax 就会占掉 **10+ GiB** 显存，且一直留到反向传播结束。
   - **分块重计算（Chunked Replay）**：把 $N$ 个 token 切成每块 $C$ 行（例如 `chunk_size=512` 或可配置）。前向时逐块投影、算标量 Loss 并累加（**不保存每块的巨大 Logits 张量**）；反向传播时再按块重新做一次小矩阵投影并反向传播梯度。峰值显存从 $O(N \cdot V)$ 降为 $O(C \cdot V)$。

4. **CPU Offload & Streaming（CPU 内存卸载与流式分块计算）**（PR #233）
   - 当序列长达 256K tokens 时，未投影的 Target 多层拼接特征（如 `262144 × 25600 × 2 bytes`）光是放在卡上就要占 **12.5 GiB**。
   - 做法是让这部分原始特征留在主机内存（CPU RAM），前向/反向时按 token 分块（如 `16384` tokens/块）拷贝到 NPU/GPU 跑投影，算完立刻释放块显存，卡上只保留投影降维后的特征。

5. **In-place 操作与 Out-of-place 分配**（PR #212）
   - Out-of-place（如 `x.abs()`、`x.float()`）会新分配一块同等大小的显存；In-place（如 `x.clamp_()`）直接原地修改，不增加峰值显存（但前提是不能修改外部调用方还在使用的共享内存）。

---

### 3. Attention 机制与位置编码（RoPE / YaRN / SDPA / SWA）

1. **RoPE（旋转位置编码）与缓存共享**（PR #227）
   - RoPE 通过对 Query 和 Key 乘以与位置 $m$ 相关的 $\cos(m\theta)$、$\sin(m\theta)$ 来注入相对位置信息。
   - 预计算好的 $\cos / \sin$ 表叫做 RoPE Cache。如果每层 Decoder 都各自存一份、甚至跨卡部署时每层前向都把主卡的表拷贝到目标卡，既浪费显存又增加跨设备拷贝。

2. **YaRN（Yet another RoPE extensioN）**（PR #235）
   - 如果模型预训练上下文长度是 `original_max_position_embeddings`（如 32K），直接外推到 128K+ 效果会崩。
   - **YaRN 的做法**：把 RoPE 的不同频率维度分成高频（局部位置，不怎么缩放）、低频（全局位置，按比例缩放）和中间过渡段，并配合一个注意力缩放因子（`mscale` / `attention_factor`），实现平滑的长上下文外推。

3. **SDPA（Scaled Dot-Product Attention）与隐式因果掩码**（PR #242）
   - `F.scaled_dot_product_attention` 是 PyTorch 的统一注意力接口，底层会自动调度到 FlashAttention 或昇腾融合注意力算子。
   - **显式 Mask vs `is_causal=True`**：如果手动构造一个 `[B, 1, L, L]` 的下三角浮点掩码矩阵传给 SDPA，显存复杂度是 $O(L^2)$，且很多融合算子无法走最快的因果路径；而当序列没有额外 padding/挖空时，直接传 `is_causal=True`（**隐式因果掩码**），**完全不需要分配 $O(L^2)$ 掩码矩阵**，还能触发底层融合加速。

4. **Sliding Window Attention（SWA，滑动窗口注意力）与上下文裁剪**（PR #243）
   - SWA 限制每个 token 只能注意前方最多 $W$ 个 token（而不是全部历史）。
   - 在 DFlash/DSpark 训练中，如果监督信号（有效回答）只在序列靠后的位置，且**所有 Draft Decoder 层都是有限窗口 SWA**，那么“最早的活跃锚点位置减去最大有效窗口 $W$”之前的前缀 token，在数学上**绝对不可能被任何活跃锚点看到**，因此可以在进入投影层之前直接整段裁掉！

---

### 4. 分布式训练与编译安全（DDP / FSDP2 / `torch.compile` / D2H 同步）

1. **DDP / FSDP2 的图一致（Collective Graph Parity）原则**（PR #245）
   - 多卡训练时，所有卡（Rank）必须执行完全一致的集合通信（如梯度 AllReduce）。
   - 如果用剪枝/压缩把“全无效（0 个活跃锚点）”的卡跳过前向计算，该卡就会少一次或改变梯度同步图，导致多卡**死锁（Hang）**。因此全空时必须保留 **1 个 Dummy Anchor（伪锚点，mask 为 False）** 来维持参数和通信图一致。

2. **`torch.compile` 与 Tracing 对静态 Shape 的偏好**（PR #242, #243, #245）
   - 开启图编译（`torch.compile`）时，如果在前向过程中根据张量值动态决定切片大小、或读取 `.item()` 检查 mask，会导致图编译断图（Graph Break）甚至报错。因此优化路径通常需要检测编译/Tracing 状态，必要时回退到静态 Shape 安全路径。

3. **Device-to-Host（D2H）同步瓶颈**（PR #240）
   - CPU 下发算子给 GPU/NPU 是异步的。如果在训练循环中调用 `.item()` 或把张量值拉回 CPU 判断，会强制 CPU 等待加速器把前面所有算子跑完（**D2H 同步**），严重拖慢吞吐。把静态配置（如已校验的 `draft_vocab_size`）缓存在 Python 侧即可消除这种隐式同步。

---

### 5. 数据流水线、Checkpoint 元数据与 Python 运行时坑

1. **JSONL 分片与 Sidecar（伴生文件）**（PR #204）
   - 离线生成训练特征时，主程序写训练样本 `*.jsonl`，同时会伴生写入错误日志 `*.errors.jsonl`、丢弃日志 `*.discarded.jsonl`、提交日志 `*.committed.jsonl`（统称 **Producer/Consumer Sidecar**）。如果不加区分地用通配符 `*.jsonl` 扫目录，训练器会把日志当样本读，或导致断点续训指纹校验失败。
2. **Checkpoint Provenance（元数据溯源一致性）**（PR #198）
   - 从已有 Drafter Checkpoint 续训或微调时，命令行/启动器可能会覆盖 loss 系数、`block_size`、`num_anchors`、Confidence Head 配置等。如果保存新 Checkpoint 时没有从“当前活着的训练模型（可能被 DDP `.module`、`torch.compile` `._orig_mod` 多层包裹）”里重新提取并同步这些配置，导出的 `config.json` 和训练 sidecar 就会残留旧 Checkpoint 的过期元数据。
3. **Python 3.10 vs 3.11+ 的 `TimeoutError` 差异**（PR #237）
   - 在 Python 3.11+ 中，`concurrent.futures.TimeoutError` 是内置 `TimeoutError` 的别名；但在 **Python 3.10** 中，两者是**两个完全不同的类**！只写 `except TimeoutError:` 在 3.10 下根本抓不到 `Future.result(timeout=...)` 抛出的超时异常。

---

## 第二部分：14 个 PR 技术点逐一拆解

### 专题一：DFlash / DSpark 长上下文显存与算力优化

#### 1. PR #215 — 复用已拼接的 Context 特征，消除冗余切分与再拼接
- **链接**：[#215](https://github.com/verl-project/verl-SpeCo/pull/215) `[trainer] refactor: reuse concatenated context features in DSpark`（Open）
- **专属前置知识（详细拆解）**：
  - **什么是张量视图（View / Split）？**：在 PyTorch 里对大张量做切片或 `split`，只是返回一个“换了指针和步长的新外壳”，**不会在显存里复制数据**，几乎零开销。
  - **为什么 `torch.cat` 很贵？**：和 `split` 相反，`torch.cat([t1, t2, ...], dim=-1)` 必须向显存重新申请一块**完整的连续新内存**，然后把所有小张量逐字节拷贝进去。
  - **DFlash/DSpark 的 Context Projector 在干嘛？**：Target 模型会吐出多层（比如 5 层，每层 4096 维）特征；在喂给 Drafter 之前，需要把它们在最后一维拼成 `20,480` 维，再过一个 `Linear + RMSNorm` 压缩降维。既然训练 batch 里本来就已经拼好了，先拆成 list 再 `cat` 回去就纯属“脱裤子放屁”式的 1.25 GiB 内存浪费。
- **痛点**：DSpark 训练 batch 里原本就已经按投影顺序存好了拼接后的多层 Target 特征；但旧代码先把它拆成 per-layer 视图列表，再传给 `DFlashDraftModel.extract_context_feature`，里面又用 `torch.cat` 拼回去。在 `B=1, L=32K, 特征宽=20,480 (BF16)` 时，这步无意义的重拼白白分配并拷贝了 **1.25 GiB** 缓冲区。
- **技术点**：
  - 让 `DFlashDraftModel.extract_context_feature` 同时支持接收**已拼接的 3D Tensor** 和原有的 per-layer list。
  - 校验 Tensor 秩（rank）和输入宽度，保留共享的 dtype 转换、Linear 投影与 RMSNorm。
  - DSpark / DSV4-DSpark 常规训练入口直接透传 batch 里的原 Tensor，保留 list 路径兼容其他调用方。
- **主要文件**：`verl_speco/models/dflash/modeling_dflash.py`, `verl_speco/backends/dspark_trainer_backend.py`

#### 2. PR #227 — 跨 Decoder 层共享 DFlash RoPE 缓存（支持多设备懒加载）
- **链接**：[#227](https://github.com/verl-project/verl-SpeCo/pull/227) `[model] refactor: share the DFlash RoPE cache across decoder layers`（Open）
- **专属前置知识（详细拆解）**：
  - **RoPE 缓存（`cos_cached` / `sin_cached`）**：RoPE 旋转角度只跟位置序号 $m$ 和固定频率 $\theta$ 有关，与输入内容无关。为了不每次前向都重新算三角函数，模型会预先算好两张 `[最大序列长度, head_dim]` 的表存起来。
  - **`register_buffer(..., persistent=False)`**：PyTorch 里把不需要训练更新、也不需要写进硬盘 `.safetensors`/`.pt` 权重文件的运行时缓存注册为“非持久化 Buffer”。
  - **为什么长序列 RoPE 必须在 FP32 下计算？**：在 `BF16` 下，位置编号 $m$ 到了几万甚至几十万时，低位小数精度不够用，做三角函数旋转会出现严重的“位置舍入误差”（不同位置撞到同一个角度上）。所以必须用 **FP32** 算好表，临到算 Attention 前才按需转成 `query.dtype`（BF16）。
  - **多设备懒加载（Per-Device Cache）**：如果 Decoder 的不同层被切到了不同卡上，缓存若只放在卡 0 上，每次卡 1 算前向都要跨卡拷贝整张表。在每张用到的卡上按需（懒加载）各存一份基准精度表，就能彻底消除跨卡搬运。
- **痛点**：此前 DFlash 每个 Decoder 层都各自维护一份一模一样的 RoPE `cos/sin` 缓存；当模型层分布在不同设备上时，还可能触发每层前向都从主设备把整张缓存表拷贝到当前设备。
- **技术点**：
  - 在 `DFlashDraftModel` 上分配**唯一一份** non-persistent RoPE 缓存供所有 `DFlashAttention` 层共享（自动跳过非 DFlash 层如测试替身）。
  - 缓存增长计算强制在 **FP32** 下完成，避免 BF16/FP16 下长序列位置索引产生舍入误差。
  - 按 `device` 懒加载并缓存各设备本地的 `cos/sin` 表（`module.to()` 时清理各设备缓存），且以模型基准精度构建表，防止某次 BF16 autocast 请求污染后续 FP32 请求的缓存；使用前先按 `seq_len` 切片再转换到 query 的 dtype。
- **主要文件**：`verl_speco/models/dflash/modeling_dflash.py`

#### 3. PR #228 — DFlash 全词表 Cross-Entropy 分块重计算（Chunked Loss Replay）
- **链接**：[#228](https://github.com/verl-project/verl-SpeCo/pull/228) `[trainer] feat: replay DFlash vocabulary loss in chunks`（Open）
- **专属前置知识（详细拆解）**：
  - **为什么算全词表 Loss 是显存杀手？**：Linear 输出层（LM Head）要把隐藏向量 `[N_tokens, H]` 投影到 `[N_tokens, Vocab]`（例如 $16,384 \times 150,000$）。光这一张 `FP32` 的 Logits + LogSoftmax 矩阵就要占 **10+ GiB**，而且 PyTorch 默认要把它一直留到反向传播算完梯度才能释放。
  - **什么是 Chunked Replay（分块重放/重计算）？**：把 `N_tokens` 按行切成很多小块（如每块 512 行）。**前向时**，一块一块地算投影和 Loss，算出标量 Loss 后就把这一块的巨大 Logits 扔掉；**反向时**，再按块重新做一次小矩阵投影并立刻算出这一块的梯度累加起来。这样峰值显存只和 `chunk_size` 成正比，和总 token 数无关。
  - **什么是 DFlash2 Selector？**：DFlash2 在算完词表打分后会挑出 top-k 候选，做诊断或辅助训练。PR 里把 `detached`（切断梯度追踪）的候选传给它，这样反向重放时就不需要把 selector 的计算也重跑一遍，省算力。
- **痛点**：DFlash / DFlash2 在全词表交叉熵训练时，会把完整的 `[有效行数, 词表大小]` logits 张量一直保留到反向传播结束，显存极易爆炸。
- **技术点**：
  - 新增开关 `loss_recompute: true` 与 `loss_chunk_size`（小于 32 在 rank 0 打 warning），并设定触发阈值 `loss_recompute_min_rows`（默认 1,792）及可选 `loss_recompute_min_bytes`（按 `rows * vocab * (logit_dtype_size + 4)` 估算触发下限）。
  - **前向**：按行分块做词表投影和 CE，同时复用稀疏预测结果计算训练指标和 DFlash2 selector（传入 detached 的候选 logits 和 hidden states），不保留完整大 logits。
  - **反向**：仅对每块重放词表投影与 CE 梯度计算（不重复算诊断指标和 selector top-k），最终归约仍使用完整监督行集合的权重与分母。
  - Eval、`no_grad`、单块场景或需要完整 logits 的 loss 模式自动回退原路径。
- **主要文件**：`verl_speco/backends/dflash_trainer_backend.py`, `verl_speco/backends/dflash2_trainer_backend.py`, `verl_speco/config/speco_base.yaml`, `docs/loss_recompute.md`

#### 4. PR #229 — DFlash 共享 Decoder 激活检查点（Activation Checkpointing）
- **链接**：[#229](https://github.com/verl-project/verl-SpeCo/pull/229) `[model,trainer] feat: checkpoint shared DFlash decoder activations`（Open）
- **专属前置知识（详细拆解）**：
  - **为什么多层 Decoder 吃显存？**：Transformer 每一层都会产生 Q/K/V、Attention 权重、FFN 中间层激活值。层数越多、序列越长，前向存下来的激活值就线性暴涨。
  - **Non-reentrant Checkpointing（`use_reentrant=False`）**：前向时利用 PyTorch 的 Saved Tensor Hooks 只记住每层输入、扔掉层内大激活；反向时在同一个外层 `autograd` 引擎里按需重跑该层前向。相比旧版 `use_reentrant=True`（会在反向里嵌套第二套 autograd 引擎），它**不会在输入无梯度时丢失权重梯度**，也更兼容 DDP / FSDP2。
  - **为什么 Eval / `no_grad` 不开 Checkpointing？**：推理或验证时根本不做反向传播，本来就不会存激活值，开了反而白白影响结构。
  - **为什么位置参数要传 Tensor？**：`torch.utils.checkpoint` 需要从位置参数里找第一个 Tensor 来确定当前运行在哪个加速器设备（CUDA / Ascend NPU），以便正确保存/恢复随机数状态（RNG state）。
- **痛点**：长序列下，DFlash 共享 Decoder 多层 Transformer 的前向激活值占用大量显存。
- **技术点**：
  - 新增配置 `actor_rollout_ref.rollout.drafter.training.enable_drafter_gradient_checkpointing`（默认 `false`），统一接入 DFlash、DFlash2、DSpark 和 Domino。
  - 使用 **non-reentrant** PyTorch checkpointing 逐层重计算激活值；Eval 与 `no_grad` 走常规路径；DSV4-DSpark 使用其自有的 `DSPARK_RECOMPUTE` 并在同时开启共享配置时打警告。
  - 兼容 Transformers 的 `every_n_layers=1, offload=False` 接口约定；checkpoint 路径通过位置参数传 tensor 让 PyTorch 正确推断加速器设备，同时保持常规路径的 `draft_hidden=` 关键字参数习惯。
- **主要文件**：`verl_speco/models/dflash/modeling_dflash.py`, 各 DFlash/DFlash2/Domino/DSpark backend, `docs/dflash_decoder_checkpointing.md`

#### 5. PR #233 — DFlash Target Context CPU 卸载与分块流式投影
- **链接**：[#233](https://github.com/verl-project/verl-SpeCo/pull/233) `[model,trainer] feat: stream DFlash target context from CPU`（Open）
- **专属前置知识（详细拆解）**：
  - **为什么未投影的 Context 那么大？**：Target 模型选出来的 5 层特征拼在一起宽达 `25,600`，在 256K 长度下光是原始输入张量就有 **12.5 GiB**；但经过 `Linear` 投影压缩到 `5,120` 维后，体积直接缩小成 1/5（约 2.5 GiB）。
  - **CPU Offload + Streaming（卸载与流式分块）**：让那 12.5 GiB 的“庞然大物”待在主机 CPU 内存里，只把很小的 `token_ids` 和 `masks` 放卡上；需要做投影时，每次从 CPU 切一小块（如 `16,384` tokens）搬上卡算完 `Linear`，卡上只攒压缩后的 2.5 GiB 结果，用完这块立刻释放。
  - **为什么不能同时开 Device Prefetch？**：如果开了设备预取（Prefetch），框架会提前把下一批整包 12.5 GiB 数据拉进显存，直接把 Offload 省下来的显存又吃爆了。
  - **Autocast 语义对齐**：分块调 `F.linear` 时必须保证输出 dtype、低精度反向操作数和卡上整包运行完全一致，不能因为切块或跨设备搬运导致精度跑偏。
- **痛点**：256K tokens（262,144）下，5 层宽度为 5,120 的 BF16 Target 特征拼接起来占 **12.5 GiB**，还没开始算 Draft 模型就已经把加速器显存吃掉一大块。
- **技术点**：
  - 新增可选配置 `dflash_context_cpu_offload: true` 和 `dflash_context_projection_chunk_size: 16384`（默认关闭，需配合 `dflash_aux` 且关闭 device prefetch）。
  - 在 batch 准备、packing 和 reference staging 阶段全程把未投影的 Target context 保留在 CPU，仅将 `token_ids` 和 `masks` 留在加速器上。
  - 投影时按 chunk（如 16,384 tokens）将 CPU 特征搬到加速器跑 `F.linear`（严格对齐设备侧的 autocast 语义）并随后做 RMSNorm；在 `torch.no_grad()` 下同样流式处理。
- **主要文件**：`verl_speco/models/dflash/modeling_dflash.py`, `verl_speco/trainer/base_trainer.py`, `verl_speco/trainer/draft_training_loop.py`, `verl_speco/trainer/reference_batch_prefetch.py`, `verl_speco/trainer/standalone_prefetch.py` 等（14 个文件）

#### 6. PR #243 — 裁剪 DFlash / DSpark 滑动窗口注意力下用不到的前缀上下文
- **链接**：[#243](https://github.com/verl-project/verl-SpeCo/pull/243) `[perf,model] feat: trim unused sliding-window context for DFlash and DSpark`（Open）
- **专属前置知识（详细拆解）**：
  - **SWA（Sliding Window Attention，滑动窗口注意力）**：限制每个位置最多只能往前看 $W$ 个 token。如果所有 Draft 层都是有限窗口 $W$，且所有活跃锚点都在序列第 30,000 个 token 之后（例如长 Prompt 在前、短回答在末尾），那么 `30,000 - W` 之前的所有前缀 token **在数学上绝对不可能被任何活跃锚点注意到**，算它们的投影和 K/V 纯属白算。
  - **局部 Mask 索引 vs 绝对 RoPE 位置（门牌号）**：把前面无用前缀整段切掉后，序列变短了，Attention Mask 里的下标自然要减去切掉的长度（变成新序列里的局部下标）；**但每个 token 的 RoPE 绝对位置（Position ID）绝对不能减**！因为 RoPE 编码的是它在原长文本里的真实位置“门牌号”，改了门牌号位置编码就全乱了。
  - **为什么有混合全注意力层就不能裁？**：只要有一层是 Full Attention（窗口无限），这一层就能从第 30,000 个 token 一眼望回第 0 个 token，前缀就不是“绝对无用”的，必须自动回退全上下文路径。
- **痛点**：长文本训练时，有效监督的回复 token 通常都在序列末尾。DFlash/DSpark 原本不管三七二十一先把整条序列的 Target hidden states 全做拼接和投影，再算每层 K/V 投影和 attention mask。当所有 Draft 层都是有限窗口 SWA 时，早于 `最早活跃锚点 - 最大有效窗口` 的前缀 token **根本不可能被任何活跃块看到**。
- **技术点**：
  - 在锚点采样完成后，计算出公共的“无用前缀长度”，在进入拼接与投影前直接对 Target hidden states（兼容 per-layer list 和预拼接 3D Tensor）进行切片裁剪。
  - **关键不变量**：仅 Attention Mask 索引转为裁剪窗口内的局部索引；**原始绝对 RoPE 位置、锚点 token、监督标签索引和 packed 文档边界全部保持不变**。
  - 覆盖 DFlash 和 DSpark（含 `dspark_response_window_sampling` 约束）；若存在全注意力层、混合无界注意力、空监督 batch 或处于编译/Tracing 状态，自动回退全上下文路径。
- **主要文件**：`verl_speco/models/dflash/modeling_dflash.py`, `verl_speco/backends/dflash_trainer_backend.py`, `verl_speco/backends/dspark_trainer_backend.py`

#### 7. PR #245 — 跳过 DFlash / DSpark 中的非活跃（Inactive）草稿块
- **链接**：[#245](https://github.com/verl-project/verl-SpeCo/pull/245) `[perf] feat: skip inactive draft blocks in DFlash and DSpark`（Open）
- **专属前置知识（详细拆解）**：
  - **固定预算锚点采样（`num_anchors * block_size`）**：为了张量形状规整，训练器会给每条样本固定分配 `num_anchors` 个锚点名额。但遇到短回复、多轮稀疏监督或 `opd_trace` 过滤时，很多锚点根本没有监督信号（`block_keep_mask == False`），属于“空跑”。
  - **Zero-copy 切片 vs `index_select`**：如果有效锚点刚好集中在最前面 `[0, end)`，用 `[:, :end]` 切片是**零拷贝**的（不申请新显存）；如果有效锚点东一个西一个分散着，就需要把全 batch 活跃列的并集抽出来，用 `index_select` 重排压缩。
  - **为什么全空时要留 1 个 Dummy Anchor（伪锚点）？**：在 DDP / FSDP2 多卡分布式训练中，所有卡（Rank）必须执行完全相同的计算与集合通信（AllReduce）。如果某张卡因为这批数据全无效而直接“跳过整个前向”，它就不会参与这一步的参数梯度同步，其他卡就会永久卡死等它（Hang）。保留 1 个 mask 为 `False` 的伪锚点，既算得极快，又能保住通信图一致。
- **痛点**：训练时每个样本都会按固定 `num_anchors` 预算生成 `num_anchors * block_size` 的噪声序列跑完整前向和 Loss。但在短回复、稀疏多轮监督、`opd_trace` 过滤或某些卡上监督为空时，大量锚点块的 `block_keep_mask == False`，却白白耗费全套计算和激活显存。
- **技术点**：
  - 新增 `DFlashTrainingModel._compact_active_anchors`，在 `block_keep_mask` 确定后立即压缩（同时压缩 `DraftOPDObjective` 开启时的 `observed, visible, rejected` 张量）：
    1. **零拷贝快路径**：`n_blocks <= 1` 或全活跃时直接返回；活跃锚点恰好是连续前缀 `[0, end)` 时直接用零拷贝切片 `[:, :end]`。
    2. **稀疏非连续压缩**：活跃锚点分散时，按 batch 活跃列的并集用 `index_select(1, active_indices)` 压缩。
    3. **分布式与编译安全**：当整张卡的 batch 没有任何活跃锚点时，保留 **1 个 dummy anchor**（`[:, :1]` 且 mask 为 `False`），保证 DDP/FSDP2 在所有卡上的参数与集合通信图完全一致；`torch.compile` 下回退静态 shape。
- **主要文件**：`verl_speco/backends/dflash_trainer_backend.py`, `verl_speco/backends/dspark_trainer_backend.py`

---

### 专题二：EAGLE3 蒸馏与注意力优化

#### 8. PR #240 — 降低 EAGLE3 蒸馏峰值显存（分块软交叉熵 + 局部词表投影 + 消除 D2H 同步）
- **链接**：[#240](https://github.com/verl-project/verl-SpeCo/pull/240) `[perf,trainer] feat: reduce EAGLE distillation peak memory`（Open）
- **专属前置知识（详细拆解）**：
  - **Soft Cross-Entropy（软交叉熵蒸馏）**：不同于普通 CE 只看 1 个整数标签，EAGLE3 蒸馏要对齐老师（Target）和学生（Draft）在整个词表上的概率分布（$-\sum P_{\text{teacher}} \log P_{\text{draft}}$），所以两边都要处理 `[N, Vocab]` 的大矩阵，显存极容易爆。
  - **Draft 词表裁剪与 `t2d`（Target-to-Draft）映射**：Target 词表常有 128K+，但 Draft 只预测最常用的 32K 词。旧做法可能先用完整 Teacher Head 算出 128K 维度再挑出这 32K；更省的做法是**直接把 Teacher Head 权重矩阵里对应 `t2d` 的 32K 行抽出来做投影**，从源头省掉 3/4 的计算和显存。
  - **D2H（Device-to-Host）隐式同步**：如果在训练循环里从卡上张量读取一个值（比如 `.item()` 检查词表大小），CPU 必须停下来等 NPU/GPU 把前面所有排队算子跑完，严重拖慢整体吞吐。把静态配置缓存在 Python 侧就能消除这种同步停顿。
- **痛点**：EAGLE3 蒸馏时，Teacher 和 Draft 都要算出词表概率分布做 Soft CE，大词表+长序列下激活和临时缓冲区极高，且存在隐式同步与冗余存储。
- **技术点**：
  - **分块 Soft CE**：以最大 512 个 token 位置为一块计算 dense soft cross-entropy（每块内部仍在完整 Draft 词表上做归一化），反向复用原始 teacher 概率并只保存 log 概率。
  - **局部 Teacher Head 行选择**：离线 EAGLE3 中，按原始 target-to-draft 掩码顺序直接选取局部 teacher head 行，避免构造全词表再裁剪的开销。
  - **消除 D2H 同步**：缓存校验过的 `draft_vocab_size`，避免消费受限 logits 时触发设备到主机的同步。
  - **缓冲区复用**：在不需要辅助 loss 时直接复用 teacher score buffer。
- **实测效果（Ascend 910B3）**：
  - `EAGLE3 8K, 32K vocab, BF16`：峰值显存 **9,040 → 5,056 MiB (-44.1%)**，step 耗时 **110.5 → 78.6 ms**。
  - `EAGLE3 4K, TTT=4, 32K vocab, BF16`：峰值显存 **9,805 → 6,004 MiB (-38.8%)**，step 耗时 **146.5 → 107.6 ms**。
- **主要文件**：`verl_speco/ops/eagle_soft_cross_entropy.py`, `verl_speco/models/target/target_head.py`, `verl_speco/backends/eagle3_trainer_backend.py`

#### 9. PR #242 — 单步 EAGLE3 使用隐式因果 SDPA（`is_causal=True`）
- **链接**：[#242](https://github.com/verl-project/verl-SpeCo/pull/242) `[perf,model] feat: use implicit causal SDPA for single-step EAGLE3`（Open）
- **专属前置知识（详细拆解）**：
  - **显式 $O(L^2)$ Attention Mask 的代价**：如果手动画一个 `[Batch, 1, L, L]` 的下三角浮点矩阵（上三角填 `-inf`，下三角填 `0`）传给 `F.scaled_dot_product_attention`（SDPA），当 $L=16384$ 时，光是这张掩码矩阵就要占掉上 GB 显存，且很多底层融合注意力算子看到自定义浮点 Mask 就会“退避”，无法走最快的因果融合内核。
  - **`is_causal=True`（隐式因果掩码）**：告诉 SDPA“我这就是标准的左下三角因果注意力，没有别的挖空或 padding”，底层算子在片上计算时直接按坐标跳过上三角，**零额外显存、直接走融合加速**。
  - **为什么多步（`TTT > 1`）或有 padding 时不能随便开？**：一旦有 padding（末尾补 0）或者多步树状展开（`TTT > 1`），注意力形状就不再是纯粹的规则下三角，必须回退到显式 Mask 才能保证算对。
- **痛点**：默认 EAGLE3 SDPA 后端即使在单步预测（`TTT=1`）、无 `past_key_value` 缓存且无额外被 mask 掉的 token 时，依然显式构造 $O(L^2)$ 大小的浮点因果掩码，既占显存又阻碍底层融合注意力算子生效。
- **技术点**：
  - 当满足 `TTT=1`、无 past cache、且输入无额外 masked positions 时，自动切到 `is_causal=True` 隐式因果注意力，省去 $O(L^2)$ 掩码。
  - 对于存在 padding、中间挖空 mask、多步预测（`TTT > 1`）、显式 past cache 或编译/Tracing 期间无法安全检查 mask 值的情况，自动保留原显式掩码构建逻辑（参考 Hugging Face Transformers `masking_utils.py` / `sdpa_attention.py` 思路）。
- **主要文件**：`verl_speco/models/eagle/llama_eagle.py`

---

### 专题三：模型结构与位置编码扩展

#### 10. PR #235 — 支持 YaRN RoPE 进行 DFlash 草稿模型训练
- **链接**：[#235](https://github.com/verl-project/verl-SpeCo/pull/235) `[model] feat: support YaRN RoPE for DFlash drafter training`（Open）
- **专属前置知识（详细拆解）**：
  - **为什么普通 RoPE 超长后会崩？**：模型预训练时只见过 0 ~ `original_max_position_embeddings`（比如 32K）的旋转角度；一旦推理/训练到了 128K，低频维度的旋转角度超出了训练分布，注意力就会紊乱。
  - **YaRN（Yet another RoPE extensioN）怎么救？**：它把 RoPE 的频率维度按波长分成三段——高频（管相邻几个字的局部关系，几乎不缩放）、低频（管超长距离的全局关系，按比例压缩拉回训练区间内）和中间平滑过渡段；同时给注意力打分乘上一个温度缩放因子（`attention_factor` / `mscale`）来补偿熵增。
  - **配置兼容（`rope_scaling` 与 `original_max_position_embeddings`）**：Hugging Face `config.json` 历史上把缩放参数写在 `rope_scaling` 字段里，有些旧配置会漏写 `original_max_position_embeddings`，Transformers 的标准做法是缺省时回退到 `max_position_embeddings`。
- **痛点**：DFlash / DFlash2 / DSpark 共享同一个骨干网络。一些开源检查点（如 `RadixArk/Qwen3.8-27B-DSpark`）在 `config.json` 中声明了 YaRN 位置编码缩放，但训练骨干此前只打警告却仍按普通 RoPE 计算，导致训练与推理位置编码不一致。
- **技术点**：
  - 保留并向注意力层透传草稿模型的 RoPE 配置（兼容旧版 `rope_scaling` 写法）；若旧版 YaRN 配置缺省 `original_max_position_embeddings`，按 Transformers `standardize_rope_params()` 语义默认回退到 `max_position_embeddings`。
  - 复用 Transformers 实现计算 YaRN 频率与缩放因子；在 CPU FP32 下计算小频率向量，确保建表与动态扩表频率一致，再在缓存所在设备上生成并转换 `cos/sin` 表。
  - 创建缓存前校验 YaRN 参数，支持 full-head RoPE。
- **主要文件**：`verl_speco/models/dflash/configuration_dflash.py`, `verl_speco/models/dflash/modeling_dflash.py`

---

### 专题四：通用训练器内存与稳定性优化

#### 11. PR #212 — 降低 Hidden-State 数值清洗（Sanitization）时的峰值临时显存
- **链接**：[#212](https://github.com/verl-project/verl-SpeCo/pull/212) `[trainer] refactor: reduce peak temporary memory in hidden-state sanitization`（**已 Merged**）
- **专属前置知识（详细拆解）**：
  - **什么是 Sanitization（数值清洗）？**：大模型生成的 hidden states 偶尔会出现 `NaN`、`Inf` 或超大异常尖刺值，直接喂给草稿模型会把梯度炸飞，所以训练前要先做 `nan_to_num` 和阈值裁剪（clipping）。
  - **为什么旧写法暴涨 5 倍临时显存？**：输入是 `BF16`（2 字节），旧代码先 `.float()` 整张表转成 `FP32`（4 字节），再 `.abs()` 复制一张绝对值 `FP32` 表（又 4 字节），瞬间多出好几个 GiB。
  - **极值归约（`aminmax`）+ 原地修改（In-place `clamp_`）**：只要沿着特征维先用 `torch.aminmax` 算出每个 token 的 `[min, max]`（体积缩小几千倍），**只把这两个小向量转 FP32 检查是否越界**；而且因为已验证 `torch.nan_to_num` 在 CPU/NPU 上一定会新开一块输出内存（out-of-place），对这块新内存直接做原地 `clamp_()` 既零额外显存，又绝不会污染调用方传进来的原始张量。
- **痛点**：对 Target 传来的 hidden states 做异常值裁剪（clipping）时，旧代码把**整个** BF16/FP16 大张量整体转成 FP32，并额外物化一个完整大小的绝对值（`abs()`）张量，再检查是否越界。在 64K 序列、24,576 特征维度下光这一步就多吃十几 GiB 显存。
- **技术点**：
  - 当输入为 BF16/FP16、开启 clipping、总元素数 > 8M 且每 token 特征 >= 4,096 时启用快路径：
    1. 直接在原 dtype 下计算每个 token 的极值（连续/3D 用 `torch.aminmax`，非连续多特征维用 `torch.amin` + `torch.amax`）。
    2. **仅把极值小张量**转成 FP32 做阈值比较。
    3. 因为已验证 `torch.nan_to_num` 在 CPU 和昇腾 NPU 上都是 out-of-place 分配新缓冲区的，所以直接对该缓冲区做 **in-place `clamp_`**，绝不会误改调用方原张量内存。
- **实测效果（Ascend A3, BF16, B=1, D=24,576）**：
  - `L=8,192`：额外峰值 **1,920.0 → 384.1 MiB (-80.0%)**，耗时 **7.76 → 5.45 ms (-29.9%)**
  - `L=32,768`：额外峰值 **7,680.0 → 1,536.3 MiB (-80.0%)**，耗时 **30.01 → 22.70 ms (-24.8%)**
  - `L=65,536`：额外峰值 **15,360.1 → 3,072.7 MiB (-80.0%)**（省约 12 GiB），耗时 **59.40 → 43.08 ms (-27.5%)**
- **主要文件**：`verl_speco/trainer/base_trainer.py`

---

### 专题五：Checkpoint、恢复机制与数据管线可靠性修复

#### 12. PR #198 — 保持 DSpark 家族 Checkpoint 元数据（Provenance）一致性
- **链接**：[#198](https://github.com/verl-project/verl-SpeCo/pull/198) `[trainer,ckpt] fix: keep DSpark-family checkpoint metadata consistent`（Open）
- **专属前置知识（详细拆解）**：
  - **为什么模型会被包成“俄罗斯套娃”？**：PyTorch 训练时，原始模型经常被外层框架包上好几层壳——比如 DDP 包一层变成 `model.module`，`torch.compile` 再包一层变成 `model._orig_mod`，训练包装器又包一层 `draft_model`。想读到真实运行中的配置，必须一层层剥壳解包（Unwrap）。
  - **什么是 Provenance（元数据溯源）？**：保存 Checkpoint 时，除了权重文件，还会写出 `config.json` 和训练 sidecar 记录本次训练的超参（如 loss 系数、`block_size`、`num_anchors`、Confidence Head 结构）。如果从旧 Checkpoint 热启动并覆盖了超参，却没从活着的模型里把新值同步写回去，下游部署或续训就会读到过期的“假配置”。
- **痛点**：独立 DSpark 系列训练时，启动器会用新配置覆盖运行中的模型；但如果从已有 Drafter Checkpoint 启动，导出的元数据可能会残留源 Checkpoint 里过期的 loss 系数、旧 Confidence Head 拓扑结构或过期训练参数。
- **技术点**：
  - 穿透 `module` / `_orig_mod` / `draft_model` 及其嵌套组合，从活着的训练模型中实时解析完整 loss recipe（拒绝不完整或冲突的包装，发出警告而非静默沿用旧元数据）以及 `block_size`、`num_anchors` 等运行时元数据（覆盖 DSpark、DSV4-DSpark、Domino、DFlash2）。
  - 在 `float()` 转换和序列化前校验 recipe，并按 `flat > dedicated variant > top-level alias > dflash_config` 优先级同步到扁平配置、backend 专属字段、兼容别名、运行时 `config.json` 和训练 sidecar。
- **主要文件**：`verl_speco/checkpoint_metadata.py`, 4 个 backend 文件, 5 个 model `configuration_*.py`, `base_trainer.py`, `draft_training_loop.py` 等（17 个文件）

#### 13. PR #204 — JSONL 数据发现与断点续训指纹忽略 Producer/Consumer Sidecar 文件
- **链接**：[#204](https://github.com/verl-project/verl-SpeCo/pull/204) `[data] fix: ignore producer/consumer sidecars in JSONL discovery and resume`（Open）
- **专属前置知识（详细拆解）**：
  - **JSONL（JSON Lines）分片与 Sidecar（伴生文件）**：离线造数据时，每行一个 JSON 样本存进 `shard_001.jsonl`；同时流水线会在同目录下生成状态伴生文件——失败请求写 `*.errors.jsonl`、被过滤的写 `*.discarded.jsonl`、消费进度写 `*.committed.jsonl`。它们都以 `.jsonl` 结尾，但**绝对不能当训练样本读**。
  - **断点续训指纹（Resume Fingerprint）**：训练意外中断后重跑，训练器会对“输入数据分片列表和大小/修改时间”算一个哈希指纹，确认数据集没被篡改才允许接着上次的 step 继续训。如果把 sidecar 也算进指纹里，哪怕只是日志追加了几行，续训也会报错拒绝恢复。
- **痛点**：数据生成和消费流程会写出 `.errors.jsonl`、`.discarded.jsonl` 和预留的 `.committed.jsonl`。它们都匹配 `*.jsonl`，导致目录模式 `JsonlTokenReplayFeatureStore` 把日志当成训练样本索引并在后续报 `KeyError`；同时续训指纹校验也会因 sidecar 增删或追加而误判数据变化导致拒绝续训。
- **技术点**：
  - 统一 sidecar 后缀判定函数（仅基于完整文件名后缀匹配，保留如 `samples.errors.jsonl.backup.jsonl` 这种中间包含字样的合法分片）。
  - Feature Store 与 Standalone Resume 共享同一套目录分片发现逻辑，并忽略非文件类型的 `*.jsonl` 匹配（如名为 `sub.jsonl/` 的目录，避免 `IsADirectoryError`）。
  - 若目录下全是 sidecar 或显式把 `feature_store.path` 指到了保留的 sidecar 文件，提前抛出清晰的 `ValueError`。
- **主要文件**：`verl_speco/trainer/feature_store.py`, `verl_speco/trainer/standalone_resume.py`, `verl_speco/trainer/checkpoint.py`, `verl_speco/trainer/draft_training_loop.py`

#### 14. PR #237 — 修复 Python 3.10 下 Checkpoint 保存与异步收尾超时失效问题
- **链接**：[#237](https://github.com/verl-project/verl-SpeCo/pull/237) `[trainer,ckpt] fix: keep checkpoint save/finalization timeouts working on Python 3.10`（Open）
- **专属前置知识（详细拆解）**：
  - **异步保存（Async Checkpoint / Finalization）**：保存几十 GB 的模型权重很慢，所以训练器常把写盘任务丢给后台线程池（`concurrent.futures.Future`），主线程只设一个 `timeout` 等待它完成。
  - **Python 3.10 的历史暗坑**：在 Python 3.11+ 里，`concurrent.futures.TimeoutError` 其实就是内置 `TimeoutError`（两者是同一个类）；但在 **Python 3.10** 里，`concurrent.futures.TimeoutError` 和内置 `TimeoutError` 是**两个毫无继承关系的独立类**！所以在 3.12 的 CI 上 `except TimeoutError:` 能正常抓到超时，一到用户实际的 3.10 环境就会直接漏抓崩溃。
  - **为什么不能把已完成的任务错误也转成 TimeoutError？**：如果后台写盘任务本身因为磁盘/网络超时抛了异常，那是“任务自己失败了”，而不是“主线程等它超时了”，必须原样重抛保留现场。
- **痛点**：仓库 `pyproject.toml` 声明支持 `>=3.10`，但 CI 跑在 Python 3.12（两类相同）。在 Python 3.10 下，`Future.result(timeout=...)` 抛出的是 `concurrent.futures.TimeoutError`，导致代码里 `except TimeoutError:` 全部漏抓，进而破坏 `AsyncBatchFinalizer` 的超时熔断围栏以及 `save_checkpoint` 的异常契约。
- **技术点**：
  - 新增 `verl_speco/utils/futures.py::result_with_timeout()`：仅将真正的等待超时统一转换为内置 `TimeoutError`（保留原始异常为 `__cause__`）；若 Future 已完成，则原样重抛任务自身抛出的异常（不把后台 I/O 自身超时误改写为等待超时）。
  - 在 `standalone_batch_finalize.py`、`base_trainer.py`、`draft_training_loop.py` 中统一接入。
- **主要文件**：`verl_speco/utils/futures.py`, `verl_speco/trainer/standalone_batch_finalize.py`, `verl_speco/trainer/base_trainer.py`, `verl_speco/trainer/draft_training_loop.py`

---

## 第三部分：学习路径建议（快速建立整体认知）

如果你希望按从易到难的顺序彻底消化这批 PR，建议按以下顺序看：
1. **先理解工程可靠性（最贴近日常 Python/PyTorch 开发）**：PR #237（Python 3.10 TimeoutError） → PR #204（JSONL Sidecar 过滤） → PR #198（Checkpoint 元数据同步）。
2. **再理解通用显存优化技巧（不涉及复杂模型结构）**：PR #212（`aminmax` + 原地 `clamp_`） → PR #215（避免 `torch.cat` 重复拷贝） → PR #227（共享 RoPE Cache）。
3. **最后攻克长上下文与算子级硬核优化**：
   - 先看注意力与序列裁剪：PR #242（SDPA `is_causal=True`） → PR #243（SWA 前缀裁剪） → PR #245（跳过非活跃 Anchor 块 + Dummy 防多卡死锁）。
   - 再看显存大头（激活值、大词表、CPU 卸载）：PR #229（Activation Checkpointing） → PR #228 & #240（Chunked Loss / Soft CE 重计算） → PR #233（CPU Offload 流式投影） → PR #235（YaRN 长上下文外推）。

---

## 第四部分：延伸技术全景（与 `verl-SpeCo` 相关的整个技术生态）

如果不局限于前面这 14 个 PR，围绕 **`verl-SpeCo`（投机采样 + RL 后训练 + 分布式训练/推理系统 + 硬件算子优化）** 还有一整套紧密相连的核心技术栈。下面按四大方向为你系统梳理：

---

### 1. 投机采样（Speculative Decoding）算法演进全景

| 路线 | 核心做法 | 特点与适用场景 |
| --- | --- | --- |
| **经典双模型投机采样** | 找一个同词表的小模型（如 0.5B 配 70B）自回归猜 $K$ 个词，大模型一次验证，并用**拒绝采样（Rejection Sampling）**保证数学上输出分布与原模型严格无损一致。 | 无需改模型结构，但小模型看不到大模型内部“思考笔记”，长序列或特定领域接受率有限。 |
| **Medusa（多头草稿）** | 不单独搞小模型，直接在 Target Model 最后一层隐藏状态上外挂多个线性预测头（Head 1 猜 $t+1$、Head 2 猜 $t+2$...），配合**树形注意力（Tree Attention）**一次验证多条分支。 | 结构极简，但多个头互相独立猜测、缺乏序列上下文依赖，越往后猜越不准。 |
| **EAGLE / EAGLE-2 / EAGLE-3** | **特征级自回归外推**：把 Target Model 的 Hidden States 和 Token Embedding 融合，用轻量级层预测下一个 Hidden State。EAGLE-2 引入**动态草稿树**（按置信度剪枝分支）；EAGLE-3 融合多层特征、引入多步训练（`TTT`）和大词表裁剪（`t2d`）。 | 目前推理加速效果最成熟的路线之一，树形验证能把平均接受长度推到很高。 |
| **DFlash / DSpark（Block Diffusion）** | 借鉴离散扩散（Masked Diffusion）思想，在 Anchor 后挂一块 `[MASK]`，**一次前向并行预测整个 Block**，打破“草稿模型自己也得逐个字生成”的串行延迟；DSpark 还加入 Confidence Head 做自适应截断。 | 草稿阶段本身并行度极高，配合 `verl-SpeCo` 的在线协同训练在长推理 RL 上提速显著。 |

> **关键辅助概念 — Tree Attention（树形验证）**：
> 草稿模型有时不止猜一条路径，而是猜一棵“候选树”（比如第 1 步猜 A/B，A 后面猜 C/D，B 后面猜 E）。推理引擎把树上所有节点压平拼成 1 维序列，构造一个特殊的 **Tree Attention Mask**（每个节点只能看到自己的祖先节点），让 Target 大模型**一次前向同时验完一整棵树**，挑出最长的正确前缀采纳。

---

### 2. RL 后训练（Post-Training）全链路基础设施

1. **后训练标准流水线：`Pretrain → SFT → RM / Verifier → RL`**
   - **SFT（监督微调）**：用高质量问答对教模型学会对话格式和基础能力。
   - **RM（奖励模型）vs Verifier（规则验证器）**：在数学、代码等有客观对错的任务上（如 DAPO-Math），直接用代码/正则校验最终答案对不对（Rule-based Verifier），省去训 Reward Model 的成本和作弊风险。
   - **RL（PPO / GRPO / RLOO）**：让模型自己反复试错（Rollout），根据得分更新策略。
2. **`verl` 的 HybridEngine（混合引擎）与权重重切分（Resharding）**
   - RL 训练需要同时运行**训练引擎**（如 FSDP / Megatron）和**推理引擎**（如 vLLM / SGLang）。两者的并行切分方式往往不同（比如训练用 8 卡 FSDP，推理用 4 卡 TP）。
   - `verl` 的 HybridEngine 允许它们**分时复用同一批物理卡**，并在训练步结束时高效完成权重重切分（Resharding）同步给推理引擎。
3. **同步 RL vs 异步 RL（Sync vs Async）与 Staleness（策略陈旧度）**
   - **同步 RL**：所有卡必须等那条“最长最慢的推理回复”生成完才能一起算梯度，造成大量卡空等（**Bubble Time**）。
   - **异步 RL**：生成卡不停产生样本塞进队列，训练卡不停从队列取样本更新，两边流水线重叠。但训练时用的数据可能是“上一代旧权重”生成的，这就是 **Off-Policy Staleness（策略陈旧度）**，需要用重要性采样（Importance Sampling）或 KL 散度惩罚来兜底稳定性。

---

### 3. 推理引擎核心技术（vLLM / SGLang）

1. **Prefill 与 Decode 的本质差异**
   - **Prefill（预填充）**：把用户输入的几千上万字 Prompt 一次性并行算完，矩阵乘法很大，是 **Compute-bound（算力受限）**。
   - **Decode（解码）**：每步只新进 1 个 token，却要把几十 GB 的模型权重和 KV Cache 全读一遍，是 **Memory-bandwidth bound（访存带宽受限）**。**投机采样加速的就是 Decode 阶段**（把多个 token 打包进一次验证，提高算术强度，从访存受限拉向算力受限）。
2. **PagedAttention（分页注意力）**
   - 借鉴操作系统虚拟内存的分页机制，把每个请求的 KV Cache 切成固定大小的离散内存块（Pages），彻底消除显存碎片和提前预留导致的浪费，从而把推理并发 Batch Size 提上去。
3. **Continuous Batching（连续批处理）与 Chunked Prefill（分块预填充）**
   - **Continuous Batching**：只要 Batch 里某个请求吐出结束符，立刻把它踢出去并塞进新请求，不用等整批中最长的那条结束。
   - **Chunked Prefill**：遇到超长 Prompt（如 64K）做 Prefill 时可能会把正在 Decode 的请求卡住很久；把它切成小块与 Decode 混着算，能显著降低延迟毛刺。
4. **Prefix Caching / RadixAttention（前缀缓存）**
   - 多轮对话、或者共享同一段超长 System Prompt / 工具定义的请求，前面算过的 KV Cache 可以直接按前缀树（Radix Tree）复用，实现“零计算”秒过重复前缀。

---

### 4. 大模型分布式并行（3D+ 并行与通信原语）

当模型或序列大到单张卡放不下时，通常需要组合以下并行策略：

| 并行维度 | 切分对象 | 一句话原理 | 核心通信原语 |
| --- | --- | --- | --- |
| **DP（数据并行）** | Batch 样本 | 每张卡放完整模型（或 FSDP 分片），各算不同的样本，最后汇总梯度。 | `AllReduce` / `ReduceScatter` + `AllGather` |
| **TP（张量并行）** | 单层权重矩阵 | 把一个巨大的 `Linear` 矩阵按行/列切开分给多张卡协同算，要求卡间带宽极高（NVLink / HCCS）。 | `AllReduce` / `AllGather` |
| **PP（流水线并行）** | 模型层数 | 第 1~16 层放卡 A，第 17~32 层放卡 B，像工厂流水线一样逐段传递激活值。 | `Send` / `Recv`（点对点） |
| **CP / SP（上下文/序列并行）** | 序列长度 $L$ | 超长文本（如 256K~1M）单卡放不下激活值时，把序列按 token 切分给多张卡，如 Ring Attention / DeepSpeed Ulysses。 | `AlltoAll` 或环形 `Send/Recv` |
| **EP（专家并行）** | MoE 专家网络 | DeepSeek-V3/V4 等 MoE 模型有上百个专家，把不同专家放不同卡上，按路由把 token 发过去算再收回来。 | `AlltoAll` |

> **常见集合通信原语直觉**：
> - **`AllReduce`**：每张卡都有一个数，大家求和/求平均后，每张卡都拿到最终结果。
> - **`AllGather`**：每张卡各有一小块拼图，拼成完整大图发给每张卡。
> - **`ReduceScatter`**：先把大家的数求和，再每人只领走属于自己的那一小块结果（FSDP2 / ZeRO 核心）。
> - **`AlltoAll`**：每张卡把手里按份切好的数据，分别发给对应编号的卡并收回属于自己的份（MoE 和 Ulysses 核心）。
> - **`Broadcast`**：1 张卡把最新权重广播给所有其他卡（热更新常见）。

#### 4.1 长序列并行核心方案对比：DeepSpeed Ulysses vs Ring Attention
当序列长到几十万甚至上百万 token，单卡连激活值都放不下时，就需要把**同一条序列**切到多张卡上，难点在于算 Attention 时每个 token 都要看全局历史：
- **DeepSpeed Ulysses**：利用“不同注意力头（Head）互相独立”的性质，在进入 Attention 前用一次 **`AlltoAll`** 把“按序列长度 $L$ 切分、保留全部头”转换成“按注意力头 $H$ 切分、保留完整序列 $L$”，让每张卡直接在本地调用 FlashAttention 算完自己那几个头的全局注意力，算完再用一次 `AlltoAll` 换回按长度切分。**优点**：通信量小、延迟低；**限制**：注意力头数（尤其是 GQA 的 KV 头数）需能被并行卡数整除。
- **Ring Attention**：不切分注意力头，所有卡始终只拿 `L/N` 长度，通过像“传接力棒”一样按环形拓扑逐块传递 Key/Value（点对点 `Send/Recv`），一边算局部注意力一边把通信隐藏在计算里。**优点**：不受头数整除限制，可扩展到极大序列；**混合策略（Hybrid CP）**：实践中常把机内高带宽用 Ulysses、跨机用 Ring Attention 组合起来。

#### 4.2 容易混淆的关联基础概念补充
- **MHA / GQA / MQA（多头 / 分组查询注意力）**：
  - **MHA**（Multi-Head Attention）：每个 Query 头配 1 个专属的 Key/Value 头，KV Cache 很大。
  - **GQA**（Grouped-Query Attention，如 Qwen3 / Llama-3 常用，PR #242 里也提到 `32 query heads, 8 K/V heads`）：多个 Query 头**共享**同一组 Key/Value 头，能把 KV Cache 显存和访存量压缩好几倍。
  - **MQA**：所有 Query 头共享唯一 1 组 K/V 头。
- **ZeRO-1 / 2 / 3（零冗余优化器）与 FSDP**：
  - **ZeRO-1**：只把优化器状态（如 AdamW 的 FP32 动量/方差）切分到多张卡；
  - **ZeRO-2**：优化器状态 + 梯度都切分；
  - **ZeRO-3 / FSDP / FSDP2**：连**模型参数本身**也切分到多张卡，算哪一层时临时 `AllGather` 拼出来、算完立刻释放（最省显存）。
- **Rejection Sampling（拒绝采样）**：经典投机采样中用来“无损验收”的数学规则——如果草稿模型猜的词概率比目标模型高，就按比例以一定概率拒绝并从残差分布重采样，从而**严格保证最终生成的数学分布与目标大模型单独生成 100% 一致**。
- **MTP（Multi-Token Prediction，多词元预测）**：类似 DeepSeek-V3 等大模型在**预训练阶段**就自带的多步预测头（一次预测未来多个 token），既能提升表征能力，也天然能直接拿来做投机采样的 Drafter。

---

### 5. 底层算子优化与硬件架构（GPU & 昇腾 Ascend NPU）

1. **Roofline 模型：Compute-bound vs Memory-bound**
   - 现代 GPU / NPU 的算力（FLOPS）增长远快于显存带宽（HBM Bandwidth）增长。很多时候卡慢不是因为“算不动”，而是“数据从显存搬进计算核心太慢”。
   - **IO-aware 优化**（如 FlashAttention、Kernel Fusion、Chunked Loss）的本质都是：**尽量减少中间大张量写回 HBM 再读出来的次数**，把计算尽量留在高速但容量很小的片上缓存（GPU SRAM / 昇腾 UB）里一次做完。
2. **FlashAttention 的核心魔法**
   - 标准 Attention 要先算 $Q K^T$ 得到 $[L, L]$ 的超大矩阵写回 HBM，做完 Softmax 再读出来乘 $V$。
   - FlashAttention 利用 **分块（Tiling）** 和 **Online Softmax（在线归约）**，把 $Q, K, V$ 切成小块搬进片上高速缓存直接算完，**全程不物化 $[L, L]$ 矩阵**，显存从 $O(L^2)$ 降到 $O(L)$，速度也翻倍。
3. **Kernel Fusion（算子融合）**
   - 每次 PyTorch 调一个独立算子（如 `add`、`rmsnorm`、`silu`），都有启动开销和一次 HBM 读写。把几个连续小算子融合成一个大 Kernel（或者用 `torch.compile` / Triton / 昇腾 AscendC 自动/手动融合），能大幅提升端到端速度。
4. **昇腾 NPU（Ascend / CANN / `torch_npu`）生态对应关系**
   - **CANN**：华为昇腾的异构计算架构（角色类似 NVIDIA CUDA + cuDNN）。
   - **AICore（Cube + Vector）**：昇腾芯片上的核心计算单元，Cube 专精矩阵乘（GEMM），Vector 专精逐元素向量运算（如 RMSNorm、激活函数、Softmax）。
   - **HCCS**：华为昇腾卡间高速互联总线（角色类似 NVLink）。
   - **为什么很多优化在昇腾上收益更明显？**：昇腾对动态小算子下发（Eager 调度）、D2H 同步（`.item()`）和超大规模临时显存分配尤为敏感，因此**减少 D2H 同步、消除冗余 `cat`/FP32 转型、用 `is_causal=True` 走融合算子**在昇腾上往往能同时收获极高的显存和耗时收益。

