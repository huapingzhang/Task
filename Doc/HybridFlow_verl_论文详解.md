# 《HybridFlow: A Flexible and Efficient RLHF Framework》前置知识与论文详解

> **论文标题**：*HybridFlow: A Flexible and Efficient RLHF Framework*  
> **发表会议**：EuroSys '25（Proceedings of the Twentieth European Conference on Computer Systems, pp. 1279–1297）  
> **作者**：Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, Chuan Wu  
> **论文链接**：[arXiv:2409.19256](https://arxiv.org/abs/2409.19256) ｜ **DOI**：[10.1145/3689031.3696075](https://doi.org/10.1145/3689031.3696075)  
> **官方开源实现**：[verl-project/verl](https://github.com/verl-project/verl)

---

## 第一部分：前置知识（零基础必看）

在正式进入论文之前，先把论文中默认读者已经掌握的 **RLHF 流程** 与 **大模型分布式计算** 基础概念彻底讲透。

### 1.1 什么是大模型对齐（Alignment）与 RLHF？
大语言模型（LLM）从零到上线，通常经历三个阶段：
1. **预训练（Pre-training）**：用海量无标注文本做“下一个词预测”，让模型掌握语言规律和世界知识。此时的模型虽然知识丰富，但不知道怎么按人类意图回答问题。
2. **有监督微调（SFT, Supervised Fine-Tuning）**：用人工编写的高质量“问题-回答”对微调模型，教会模型基本的对话格式和指令遵循能力。
3. **基于人类反馈的强化学习（RLHF, Reinforcement Learning from Human Feedback）**：让模型自己针对问题生成多个回答，再由评分机制给这些回答打分，最后根据分数高低通过强化学习算法更新模型参数——**鼓励高分回答的生成倾向，抑制低分回答的生成倾向**。

### 1.2 RLHF 中的四个核心模型角色（以 PPO 为例）
在最经典的 RLHF 算法 **PPO（Proximal Policy Optimization）** 中，一轮训练通常同时涉及 **4 个大语言模型**：

| 模型名称 | 角色定位 | 参数是否更新 | 核心职责 |
| :--- | :--- | :--- | :--- |
| **Actor（演员模型）** | 策略网络（Policy） | **更新** | 核心主角。先根据输入问题生成回答（Rollout），再根据奖励信号做反向传播更新自身权重。 |
| **Reference（参考模型）** | 基准约束 | **冻结（不更新）** | 通常是 RLHF 开始前的初始模型副本。用来计算 Actor 新生成的回答与初始模型之间的概率差异（KL 散度），防止 Actor 为了骗取高分而输出胡言乱语或丢失原有语言能力。 |
| **Reward（奖励模型）** | 阅卷老师 | **冻结（通常不更新）** | 接收“问题 + Actor 生成的回答”，输出一个标量总分，衡量回答质量好坏。 |
| **Critic（评论家模型）** | 价值网络（Value） | **更新** | 预测生成过程中每一步（每个 token）的期望累积收益，配合 Reward 的总分计算每一步的“优势（Advantage）”，用于降低梯度方差、稳定训练。 |

> **算法变体说明**：并非所有 RLHF 算法都需要全部 4 个模型。例如：
> * **ReMax**：去掉了 Critic 模型，改用 Actor 对同一问题做一次贪心解码（Greedy Rollout）的得分作为基线（Baseline），从而大幅节省显存。
> * **Safe-RLHF**：在原有 Reward 模型之外，额外引入一个 Cost Model（安全代价模型），同时约束回答的“有用性”和“安全性”。

### 1.3 什么是 Dataflow（数据流）？
在计算机系统中，可以把一次复杂计算画成一张**有向无环图（DAG）**，即**数据流（Dataflow）**：
* **节点（Node）**：代表一个计算单元（在 RLHF 中，就是一个模型的推理或训练步骤）。
* **边（Edge）**：代表节点之间的数据依赖关系（上游算完的结果作为下游的输入）。

在传统小模型强化学习中，一个节点只需单张 GPU 即可运行，边上的数据传递只是本机内存拷贝；而在大模型 RLHF 中，单个模型太大，**每个节点本身就是一个跨多机多卡的分布式程序，每条边则是跨两组多卡集群之间的“多对多通信（many-to-many multicast）”**。

### 1.4 什么是分布式并行切分（Sharding）与 3D 并行？
单个 70B（700 亿参数）的大模型，仅 FP16 权重就占用约 140GB 显存，再加上训练时的梯度（140GB）和优化器状态（Adam 通常需要数百 GB），单张 80GB GPU 远装不下，必须将模型和数据切分（Sharding）到多张 GPU 上：
* **数据并行（DP, Data Parallelism）**：每张/每组 GPU 持有完整模型，同时处理不同的数据样本，反向传播后同步梯度求平均。
* **张量并行（TP, Tensor Parallelism）**：把模型单层内部的矩阵乘法“切开”，多张 GPU 合力完成同一批数据的同一层计算。由于每层都需要同步结果，TP 非常依赖卡间高带宽互联（如 NVLink），通常限制在单机 8 卡以内。
* **流水线并行（PP, Pipeline Parallelism）**：把模型的不同层（Layer）切分到不同 GPU 上（例如卡 0 放第 1～10 层，卡 1 放第 11～20 层），像流水线一样接力传递中间激活值。
* **3D 并行**：同时组合 `TP × PP × DP`（典型框架如 **Megatron-LM**）。
* **全分片数据并行（FSDP, Fully Sharded Data Parallel）**：PyTorch 原生方案，将模型参数、梯度和优化器状态全部分片打散到所有 GPU 上；计算某层前通过 `All-Gather` 临时聚齐该层参数，算完即释放，显存利用率极高。

### 1.5 为什么 Actor 的“生成阶段”和“训练阶段”存在硬件与并行矛盾？
同一个 **Actor 模型**，在一轮 RLHF 迭代中要交替执行两种性质完全不同的任务：

| 对比维度 | 生成阶段（Generation / Rollout） | 训练阶段（Training / Policy Update） |
| :--- | :--- | :--- |
| **计算方式** | 自回归解码（逐个 token 生成，串行依赖强） | 整段序列一次性前向 + 反向传播 |
| **性能瓶颈** | **Memory-bound（访存密集型）**：算力吃不满，主要耗时在从显存读取权重与 KV-Cache | **Compute-bound（计算密集型）**：大量矩阵乘法，需要高算力与大显存存梯度/优化器 |
| **常用引擎** | 推理引擎（如 **vLLM**、TGI） | 训练框架（如 **Megatron-LM**、**FSDP**） |
| **偏好的并行切法** | **较小的 TP/PP + 较大的数据并行副本数**（提高并发处理 Prompt 的吞吐量） | **较大的 TP/PP**（分摊权重、梯度、优化器状态的巨大显存压力） |

因为两个阶段最高效的并行切分方式不同，每当 Actor 完成一轮训练、准备开始下一轮生成时，必须把分散在各张 GPU 上的模型参数**重新洗牌并按推理切法重组**——这一过程称为 **模型重分片（Resharding）**。

---

## 第二部分：论文摘要原文与中文全译

> **原文**：Reinforcement Learning from Human Feedback (RLHF) is widely used in Large Language Model (LLM) alignment. Traditional RL can be modeled as a dataflow, where each node represents computation of a neural network (NN) and each edge denotes data dependencies between the NNs. RLHF complicates the dataflow by expanding each node into a distributed LLM training or generation program, and each edge into a many-to-many multicast. Traditional RL frameworks execute the dataflow using a single controller to instruct both intra-node computation and inter-node communication, which can be inefficient in RLHF due to large control dispatch overhead for distributed intra-node computation. Existing RLHF systems adopt a multi-controller paradigm, which can be inflexible due to nesting distributed computation and data communication.
>
> We propose HybridFlow, which combines single-controller and multi-controller paradigms in a hybrid manner to enable flexible representation and efficient execution of the RLHF dataflow. We carefully design a set of hierarchical APIs that decouple and encapsulate computation and data dependencies in the complex RLHF dataflow, allowing efficient operation orchestration to implement RLHF algorithms and flexible mapping of the computation onto various devices. We further design a 3D-HybridEngine for efficient actor model resharding between training and generation phases, with zero memory redundancy and significantly reduced communication overhead. Our experimental results demonstrate $1.53\times \sim 20.57\times$ throughput improvement when running various RLHF algorithms using HybridFlow, as compared with state-of-the-art baselines.

**中文翻译**：
基于人类反馈的强化学习（RLHF）被广泛应用于大语言模型（LLM）的对齐中。传统的强化学习可以建模为一个数据流（Dataflow），其中每个节点代表一个神经网络的计算，每条边代表神经网络之间的数据依赖关系。RLHF 使这一数据流变得复杂：它将每个节点扩展为一个分布式的 LLM 训练或生成程序，并将每条边扩展为多对多的多播通信。传统的强化学习框架使用单控制器来执行数据流，同时指挥节点内部的计算与节点之间的通信；但在 RLHF 中，由于分布式节点内部计算的控制调度开销过大，这种方式效率低下。现有的 RLHF 系统采用多控制器范式，但由于将分布式计算与数据通信嵌套在一起，导致系统缺乏灵活性。

我们提出了 **HybridFlow**，以混合方式结合单控制器与多控制器范式，从而实现 RLHF 数据流的灵活表达与高效执行。我们精心设计了一套分层 API，将复杂 RLHF 数据流中的计算与数据依赖解耦并封装起来，支持高效的操作编排以实现多种 RLHF 算法，并将计算灵活映射到各类硬件设备上。此外，我们进一步设计了 **3D-HybridEngine**，用于在训练阶段与生成阶段之间高效地对 Actor 模型进行重分片，实现零内存冗余并显著降低通信开销。实验结果表明，与当前最先进的基线系统相比，使用 HybridFlow 运行多种 RLHF 算法时，吞吐量提升了 **$1.53\times \sim 20.57\times$**。

---

## 第三部分：论文核心内容逐章详解

### 3.1 第 1～2 节：RLHF 数据流与现有系统的两难困境
传统 RLHF 系统在执行数据流时面临两难选择：
1. **单控制器（Single-Controller）**：中央总控进程掌握全局流程图，改算法非常灵活；但面对大模型分布式节点时，中央进程需要向海量 GPU 分发细粒度计算指令，造成巨大的**控制调度开销（Control Dispatch Overhead）**，GPU 频繁空等。
2. **多控制器（Multi-Controller）**：无全局总控，各节点通过本地队列自主执行，局部并行效率极高；但分布式计算与跨模型数据通信代码深度耦合嵌套，一旦想修改算法数据流（例如从 PPO 换为 ReMax 或 Safe-RLHF）或调整模型并行度，就必须重构大量底层分布式代码，极其不灵活。

### 3.2 第 3～4 节：HybridFlow 混合编程模型与分层 API
HybridFlow 基于 **Ray**（Ray Actors 与 Placement Groups）构建，将控制权按粒度拆分为两层：
* **宏观控制流（Single-Controller）**：单个 Driver 进程负责高层次编排——决定各个模型执行的先后顺序、跨模型数据流向以及硬件映射，不微操模型内部算子。
* **微观计算流（Multi-Controller）**：每个分布式模型组内部以多控制器模式自主运行（由 Megatron-LM、FSDP 或 vLLM 接管内部通信与并行计算）。

在此基础上，HybridFlow 设计了四个核心 API 抽象，彻底解耦“计算”、“数据依赖”与“硬件放置”：
1. **`ResourcePool`（资源池）**：映射物理 GPU 资源（Ray Placement Group），支持 **Colocated（共置分时复用）**、**Split（分离部署）** 以及 **Auto-placement（自动放置搜索，在显存不溢出约束下寻找单轮耗时最短的放置方案）**。
2. **`WorkerGroup`（工作组）**：将部署在 `ResourcePool` 上的分布式 Worker（FSDP / Megatron-LM / vLLM）封装为统一对象，使跨数十张卡的分布式模型在顶层脚本中表现为单一 Python 对象。
3. **`DataProto`**：标准化数据载体，包含基于 `TensorDict` 的张量批次 `batch` 与元信息字典 `meta_info`。
4. **`@register` 与传输协议**：在 Worker 方法上声明数据分发与收集协议（如 `ONE_TO_ALL` 广播、`DP_COMPUTE` / `DP_COMPUTE_PROTO` 按数据并行维度自动切分 `DataProto` 分发给各个 Worker 并在计算后自动收集拼接）。

### 3.3 第 5 节：3D-HybridEngine（零内存冗余的模型重分片引擎）
针对 Actor 模型在**训练阶段**（大 `TP/PP`）与**生成阶段**（小 `TP/PP`、高并发）切换时的 Resharding 瓶颈，3D-HybridEngine 采用了三项关键技术：
1. **生成阶段微数据并行（`micro_dp` / $d_g$）**：将训练阶段的一个标准 DP 副本拆分为 $d_g$ 个独立的微数据并行副本，契合推理引擎的高并发访存特性。
2. **对齐 Rank 步长与局部 `all-gather`**：精心设计训练与生成阶段在 GPU 上的 Rank 映射步长，使训练权重分片与生成权重分片在物理卡上高度重合。阶段切换时，只需在每个极小的 `micro_dp` 组内部并发执行局部 `all-gather`，无需全集群广播。
3. **零内存冗余与 KV-Cache 管理**：训练与生成引擎在同一批 GPU 上共享物理权重内存，不保留两份冗余模型副本；切换回训练时动态驱逐或卸载推理 KV-Cache 到 CPU 内存，释放全部可用显存。

### 3.4 第 6 节：实验评估
* **对比基线**：**DeepSpeed-Chat**、**OpenRLHF**、**NeMo-Aligner**。
* **测试规模与算法**：覆盖 **7B 至 70B** 模型，验证 **PPO、ReMax、Safe-RLHF** 等算法，集成 **PyTorch FSDP / Megatron-LM** 与 **vLLM / TGI**。
* **结果**：HybridFlow 实现了 **$1.53\times \sim 20.57\times$** 的端到端吞吐量提升。

---

## 第四部分：论文经典图（Figures）与表（Tables）逐一精讲

下面对论文中最核心的 **6 张经典图（Figure 1～6）** 和 **3 类核心表（Table 1～3）** 进行逐一拆解。

---

### 图表 1：Figure 1 — Dataflow graph of RLHF algorithms（RLHF 算法的数据流图）

#### 这张图画了什么？
Figure 1 对比展示了几种主流 RLHF 算法（**PPO、ReMax、Safe-RLHF**）的数据流拓扑结构，并将一轮 RLHF 拆解为三个清晰的阶段：
1. **Stage 1（Generation / 生成阶段）**：Actor 模型接收 Prompt，以自回归方式生成回答（Response）。
2. **Stage 2（Preparation / 准备阶段）**：将生成的序列分别送入 Reference、Reward、Critic（以及 Safe-RLHF 中的 Cost Model）做前向计算，得到参考对数概率（`ref_log_prob`）、奖励分（`reward`）、价值估计（`value`）等信号。
3. **Stage 3（Learning / 训练阶段）**：汇总 Stage 2 的信号计算优势函数（Advantage），随后对 Critic 和 Actor 执行反向传播更新权重，最后将更新后的 Actor 权重同步回 Stage 1。

```mermaid
flowchart LR
    subgraph S1["Stage 1: Generation (生成阶段)"]
        P["Prompts"] --> A_gen["Actor Rollout"]
    end
    subgraph S2["Stage 2: Preparation (准备阶段)"]
        A_gen --> Ref["Reference 前向"]
        A_gen --> Rew["Reward 前向"]
        A_gen --> Cri["Critic 前向<br/>(ReMax 无此节点; Safe-RLHF 另加 Cost 节点)"]
    end
    subgraph S3["Stage 3: Learning (训练阶段)"]
        Ref --> Loss["Advantage / Loss 计算"]
        Rew --> Loss
        Cri --> Loss
        Loss --> Update["Actor & Critic 权重更新"]
    end
    Update -.->|"权重同步 (Resharding)"| A_gen
```

#### 论文想通过 Figure 1 说明什么？
* **算法多样性**：不同 RLHF 算法的节点数量、依赖连线各不相同（PPO 有 4 个模型，ReMax 去掉 Critic 但多一次贪心解码，Safe-RLHF 多一个安全代价模型），框架必须足够灵活才能轻松表达这些差异。
* **多对多通信本质**：Stage 1 到 Stage 2 之间、Stage 2 到 Stage 3 之间的每条箭头，在分布式环境下都是跨多卡集群的多对多数据分发。

---

### 图表 2：Figure 2 — Multi-controller versus hybrid single-controller RLHF programming（多控制器 vs 混合单控制器编程对比）

#### 这张图画了什么？
Figure 2 左右对照了两种完全不同的代码组织与执行架构：
* **Figure 2(a) Multi-controller systems（传统多控制器系统）**：
  * 每个模型（Actor、Critic、Reward 等）各自运行独立的分布式程序；
  * 各个 Worker 进程内部不仅要写前向/反向计算代码，还**硬编码了点对点（P2P）或集合通信原语**来协调执行顺序和数据交接；
  * 控制流（先算谁、再传给谁）被彻底打散并埋藏在成百上千行分布式 Worker 代码中。
* **Figure 2(b) HybridFlow（混合控制器范式）**：
  * 顶部有一个集中的 **Single-Controller（Driver）**，用清晰简洁的顺序代码编排整个 RLHF 数据流；
  * 底部是多个独立的分布式 **WorkerGroup**，各自在内部以多控制器模式执行并行计算；
  * 顶部总控与底部 WorkerGroup 之间通过标准化的分发/收集接口连接，计算与通信彻底解耦。

#### 论文想通过 Figure 2 说明什么？
直观揭示“**为什么现有 RLHF 系统改算法这么痛苦，而 HybridFlow 只需改顶层几十行代码**”——把跨模型调度（宏观）和卡内并行计算（微观）拆开，是兼顾灵活性与高效率的唯一解。

---

### 图表 3：Figure 3 & Figure 4 — Architecture of HybridFlow（HybridFlow 系统整体架构与分层执行机制）

#### 这两张图画了什么？
Figure 3 和 Figure 4 展示了 HybridFlow 从**用户配置输入**到底层 **Ray 集群执行**的端到端全貌：
1. **用户侧输入（User Inputs）**：
   * **单控制器算法脚本**：定义 PPO / ReMax 等数据流逻辑；
   * **并行配置（Parallelism Configs）**：指定每个模型用 FSDP 还是 Megatron 3D 并行（`TP/PP/DP`）以及推理引擎（vLLM）的切分参数；
   * **硬件放置策略（Placement Policies）**：通过 `ResourcePool` 或自动放置算法（Auto-mapping）指定哪些模型共置复用（Colocate）、哪些模型分离部署（Split）。
2. **中间编排层（Hierarchical Orchestration）**：
   * 将逻辑模型映射到 Ray Placement Groups 与 `WorkerGroup`；
   * 通过 `@register` 传输协议自动生成跨并行组的数据路由与收集计划。
3. **底层执行引擎（Distributed Execution）**：
   * 各个 `WorkerGroup` 调用 Megatron-LM / FSDP / vLLM 完成计算；
   * Actor 节点内置 **3D-HybridEngine**，在训练与生成之间执行零冗余权重重分片。

#### 论文想通过 Figure 3 & Figure 4 说明什么？
展示 HybridFlow 是一个**真正解耦的分层系统**：算法研究员只需要关注最上层的控制流，系统工程师优化中间的放置与通信策略，底层直接复用业界最快的训练与推理引擎，互不干扰。

---

### 图表 4：Figure 5 — An Illustration of Hierarchical APIs（分层 API 工作机制详图）

#### 这张图画了什么？
Figure 5 分为 **(a)** 和 **(b)** 两部分，具体拆解了代码层面的封装与异步数据重分片过程：
* **Figure 5(a) 资源与并行封装（`3DParallelWorker`）**：
  展示一个模型的 3D 并行配置（`TP/PP/DP`）和物理 GPU 资源分配是如何被封装进 `3DParallelWorker` 初始化包装器中的。对上层而言，复杂的分布式进程组初始化全部被隐藏。
* **Figure 5(b) 异步数据重分片与 `3D_PROTO`**：
  展示当不同并行度的 `WorkerGroup` 之间传递 `DataProto` 时，底层的 `collect`（收集）与 `distribute`（分发）原语是如何协同工作的：
  * 例如上游 Actor 推理有 8 个数据并行副本，而下游 Critic 训练只有 4 个数据并行副本（且内部有 PP 流水线）；
  * 在 `3D_PROTO`（以及 `@register` 协议）的控制下，系统自动完成数据批次的重新切片、路由分发与跨组异步传递，无需用户手写任何 `send/recv` 逻辑。

#### 论文想通过 Figure 5 说明什么？
用具体机制证明 HybridFlow 的“**计算与数据依赖解耦**”不是空话，而是通过 `3DParallelWorker` 和 `collect/distribute` 原语在工程上严格落地的。

---

### 图表 5：Figure 6 — 3D-HybridEngine 工作原理与重分片性能图

#### 这张图画了什么？
Figure 6 直观对比了传统引擎与 **3D-HybridEngine** 在 Actor 模型从 **Training（训练）** 切换到 **Generation（生成）** 时的显存布局与通信路径：
1. **并行维度转换**：训练阶段采用完整的 3D 并行（`TP × PP × DP`）；进入生成阶段时，3D-HybridEngine 将每个训练 DP 副本拆分为 $d_g$ 个 **微数据并行组（`micro_dp`）**，并采用更小的 `TP/PP`。
2. **显存布局（零内存冗余）**：展示训练权重与生成权重在物理 GPU 上的高度重合——同一份显存空间在训练和生成阶段被复用来存放权重，**不存在两份独立的权重副本**，同时推理 KV-Cache 在训练前被卸载/驱逐。
3. **通信路径（局部 `all-gather`）**：由于 Rank 步长经过精心对齐，权重重组所需的 `all-gather` 通信被严格限制在每个小小的 **`micro_dp` 组内部**并发执行，而不是跨越整个集群。

#### 论文想通过 Figure 6 说明什么？
这是全篇性能提升最核心的视觉化证明：**为什么 HybridFlow 既能省下一倍的模型权重显存，又能把训练-生成切换时间压缩到极低**。

---

### 图表 6：Table 1 — Comparison of RLHF Frameworks（主流 RLHF 框架全维度对比表）

#### 这张表对比了什么？
Table 1 将 **HybridFlow** 与当时最主流的开源 RLHF 框架——**DeepSpeed-Chat**、**OpenRLHF**、**NeMo-Aligner** 进行了横向对比，核心对比维度包括：

| 对比维度 | DeepSpeed-Chat | NeMo-Aligner | OpenRLHF | **HybridFlow (`verl`)** |
| :--- | :--- | :--- | :--- | :--- |
| **控制范式** | 多控制器 / 混合引擎 | 多控制器 | 单控制器（基于 Ray） | **混合控制器（Hybrid-Controller）** |
| **算法编排灵活性** | 较低（偏固定流程） | 较低（深度绑定 NeMo） | 较高 | **极高（分层 API 解耦数据流）** |
| **训练并行支持** | ZeRO / Hybrid Engine | Megatron 3D 并行 | DeepSpeed ZeRO | **FSDP + Megatron 3D 并行** |
| **推理与训练切换（Resharding）** | Hybrid Engine（受限于 ZeRO/TP） | 需跨组同步或独立部署 | 独立部署（模型分卡放置，需跨节点广播同步权重） | **3D-HybridEngine（零内存冗余 + 局部 `all-gather` 重分片）** |
| **模型放置灵活性** | 受限 | 受限 | 偏分离部署 | **支持共置（Colocate）、分离（Split）与自动放置** |

#### 这张表的核心结论
现有框架要么受限于多控制器的死板（NeMo-Aligner、DeepSpeed-Chat），要么在分离部署/跨节点同步权重时存在显存冗余与通信瓶颈（OpenRLHF）；唯有 **HybridFlow** 同时兼顾了**混合控制器的灵活性**、**3D 并行 + FSDP 的通用性**以及**零冗余高效 Resharding**。

---

### 图表 7：Table 2 & Table 3 — 算法支持矩阵与端到端吞吐量评测表

#### 这两张表展示了什么？
* **算法与功能覆盖（Table 2）**：列出各系统对 **PPO、ReMax、Safe-RLHF** 等多种 RLHF 算法以及不同模型规模（**7B～70B**）的支持情况与代码复杂度对比，体现 HybridFlow 仅需极少顶层代码即可支持多类算法。
* **端到端性能评测（Table 3）**：在 7B 到 70B 不同规模的模型上，分别测量 HybridFlow 与 **DeepSpeed-Chat、OpenRLHF、NeMo-Aligner** 的端到端训练吞吐量（Tokens/s）及各阶段耗时拆解（Generation 时间、Preparation 时间、Training 时间、Resharding 切换时间）：
  * **总体结论**：HybridFlow 取得了 **$1.53\times \sim 20.57\times$** 的吞吐量提升。
  * **为什么差异区间这么大（1.53 倍到 20 多倍）？**
    * 当对比对象（如早期 DeepSpeed-Chat 或未做推理/训练重分片优化的系统）在生成阶段无法使用高效推理引擎、或者在 70B 大模型上因为显存冗余被迫使用极小 Batch Size 甚至 OOM 时，HybridFlow 凭借 vLLM + 3D-HybridEngine 零冗余显存释放出的大 Batch Size，能拉出 **10 倍～20 倍** 的巨大差距；
    * 即使对比同样接入了 vLLM 的强基线（如 OpenRLHF 或优化后的 NeMo-Aligner），HybridFlow 依然凭借 **Colocation 消除 GPU 空转** 与 **3D-HybridEngine 极低切换开销**，稳定实现 **$1.53\times$ 以上** 的吞吐量优势。
