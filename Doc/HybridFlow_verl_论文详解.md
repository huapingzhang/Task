# 《HybridFlow: A Flexible and Efficient RLHF Framework》前置知识与论文深度精讲

> **论文标题**：*HybridFlow: A Flexible and Efficient RLHF Framework*  
> **发表会议**：EuroSys '25（Proceedings of the Twentieth European Conference on Computer Systems, pp. 1279–1297）  
> **作者团队**：Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, Chuan Wu（香港大学 & 字节跳动）  
> **论文原文**：[arXiv:2409.19256](https://arxiv.org/abs/2409.19256) ｜ **DOI**：[10.1145/3689031.3696075](https://doi.org/10.1145/3689031.3696075)  
> **官方开源实现**：[verl-project/verl](https://github.com/verl-project/verl)

---

## 目录

1. [第一部分：零基础前置知识（从最底层讲起）](#第一部分零基础前置知识从最底层讲起)
   - [1.1 大模型训练三部曲：Pre-training → SFT → RLHF](#11-大模型训练三部曲pre-training--sft--rlhf)
   - [1.2 RLHF 的基本直觉：学生做题 + 老师批改 + 学生订正](#12-rlhf-的基本直觉学生做题--老师批改--学生订正)
   - [1.3 RLHF 中的四个核心模型角色（PPO 为例）](#13-rlhf-中的四个核心模型角色ppo-为例)
   - [1.4 什么是 Dataflow（数据流）与“多对多通信”？](#14-什么是-dataflow数据流与多对多通信)
   - [1.5 为什么一张 GPU 装不下大模型？3D 并行与 FSDP/ZeRO 原理](#15-为什么一张-gpu-装不下大模型3d-并行与-fsdpzero-原理)
   - [1.6 核心矛盾：Actor“生成阶段”与“训练阶段”的冰火两重天](#16-核心矛盾actor生成阶段与训练阶段的冰火两重天)
2. [第二部分：论文摘要原文与逐句翻译](#第二部分论文摘要原文与逐句翻译)
3. [第三部分：第 1～2 节精讲——RLHF 数据流与现有系统的两难困境](#第三部分第-12-节精讲rlhf-数据流与现有系统的两难困境)
   - [3.1 【原图精讲】Figure 1：三种 RLHF 算法的数据流图](#31-原图精讲figure-1三种-rlhf-算法的数据流图)
   - [3.2 【原图精讲】Figure 2：多控制器 vs HybridFlow 混合编程范式](#32-原图精讲figure-2多控制器-vs-hybridflow-混合编程范式)
   - [3.3 【原图精讲】Figure 3：模型放置策略与 GPU 空转现象](#33-原图精讲figure-3模型放置策略与-gpu-空转现象)
   - [3.4 【原表精讲】Table 1：主流 RLHF 框架全维度对比](#34-原表精讲table-1主流-rlhf-框架全维度对比)
4. [第四部分：第 3～4 节精讲——HybridFlow 整体架构与混合编程模型](#第四部分第-34-节精讲hybridflow-整体架构与混合编程模型)
   - [4.1 【原图精讲】Figure 4：HybridFlow 系统整体架构](#41-原图精讲figure-4hybridflow-系统整体架构)
   - [4.2 【原图精讲】Figure 5：分层 API 与异步数据重分片机制](#42-原图精讲figure-5分层-api-与异步数据重分片机制)
   - [4.3 论文附录核心表精讲：Table 3（传输协议）与 Table 4（模型原语 API）](#43-论文附录核心表精讲table-3传输协议与-table-4模型原语-api)
   - [4.4 【原图精讲】Figure 6：几行代码切换 PPO / ReMax / Safe-RLHF](#44-原图精讲figure-6几行代码切换-ppo--remax--safe-rlhf)
5. [第五部分：第 5 节精讲——3D-HybridEngine（零内存冗余的重分片引擎）](#第五部分第-5-节精讲3d-hybridengine零内存冗余的重分片引擎)
   - [5.1 并行组定义与核心数量关系公式](#51-并行组定义与核心数量关系公式)
   - [5.2 【原图精讲】Figure 7：3D-HybridEngine 单轮迭代 5 步工作流](#52-原图精讲figure-73d-hybridengine-单轮迭代-5-步工作流)
   - [5.3 【原图精讲】Figure 8：HybridFlow-V vs HybridFlow 权重重分片对比（核心难点）](#53-原图精讲figure-8hybridflow-v-vs-hybridflow-权重重分片对比核心难点)
   - [5.4 【原表精讲】Table 2：训练-生成切换的通信量、峰值显存与冗余内存对比](#54-原表精讲table-2训练-生成切换的通信量峰值显存与冗余内存对比)
6. [第六部分：第 6～7 节精讲——自动设备映射算法与工程实现](#第六部分第-67-节精讲自动设备映射算法与工程实现)
   - [6.1 Algorithm 1 & Algorithm 2：如何自动寻找最优 GPU 放置与并行策略？](#61-algorithm-1--algorithm-2如何自动寻找最优-gpu-放置与并行策略)
   - [6.2 第 7 节：工程实现细节（1.2 万行代码构成）](#62-第-7-节工程实现细节12-万行代码构成)
7. [第七部分：第 8 节精讲——实验评估与实验图表全解](#第七部分第-8-节精讲实验评估与实验图表全解)
   - [7.1 实验环境、数据集与基线系统](#71-实验环境数据集与基线系统)
   - [7.2 【原图精讲】Figure 9、Figure 10、Figure 11：PPO / ReMax / Safe-RLHF 端到端吞吐量](#72-原图精讲figure-9figure-10figure-11ppo--remax--safe-rlhf-端到端吞吐量)
   - [7.3 【原图精讲】Figure 12 & Figure 13：不同模型放置策略的性能对比](#73-原图精讲figure-12--figure-13不同模型放置策略的性能对比)
   - [7.4 【原图精讲】Figure 14 & Figure 15：3D-HybridEngine 切换耗时与生成并行度拆解](#74-原图精讲figure-14--figure-153d-hybridengine-切换耗时与生成并行度拆解)

---

## 第一部分：零基础前置知识（从最底层讲起）

### 1.1 大模型训练三部曲：Pre-training → SFT → RLHF
一个大语言模型（如 GPT、Llama）从零训练到能安全可靠地与人类对话，通常分三步：
1. **预训练（Pre-training）**：让模型阅读数万亿 token 的网页、书籍、代码，任务是“根据前面的词预测下一个词（Next-word Prediction）”。这一步让模型获得了海量知识，但它还不懂“如何按人类希望的格式回答问题”，甚至可能输出有毒、偏见或胡说八道的内容。
2. **有监督微调（SFT, Supervised Fine-Tuning）**：用人类标注好的高质量“问题-标准答案”数据集去微调模型，教会模型遵循指令。但 SFT 只是让模型“模仿标准答案”，很难学会区分“好答案”和“更好答案”之间的细微差别。
3. **基于人类反馈的强化学习（RLHF, Reinforcement Learning from Human Feedback）**：通过强化学习（如 PPO、REINFORCE 等），让模型自己生成回答、由评分系统打分，再反过来调整模型参数，使模型与人类价值观（Helpful & Harmless）进一步对齐（Alignment）。

### 1.2 RLHF 的基本直觉：学生做题 + 老师批改 + 学生订正
如果完全没学过强化学习，可以把一轮 RLHF 迭代想象成下面这个闭环：
1. **做题（Generation / Rollout）**：老师给出一批题目（Prompts），学生（Actor 模型）一个字一个字地写出一批完整答案（Responses）。
2. **批改与参考（Preparation）**：
   * 阅卷老师（Reward 模型）给每份答案打一个总分（Reward）。
   * 教研员（Critic 模型）评估答题过程中每一步的期望收益（Value）。
   * 教务处拿出学生入学前的原始答卷模板（Reference 模型），对比学生现在的写法是不是偏离正常语言习惯太远（计算 KL 散度惩罚，防止学生为了迎合打分器而“走火入魔”）。
3. **反思订正（Learning / Training）**：根据上面算出的“哪些地方比预期写得好、哪些地方写得差”（即**优势函数 Advantage**），学生（Actor）和教研员（Critic）同时更新自己的神经网络参数，准备迎接下一轮做题。

### 1.3 RLHF 中的四个核心模型角色（PPO 为例）
在最经典的 PPO 算法中，一轮训练会同时涉及 **4 个大语言模型**，它们的计算类型和显存占用完全不同：

| 模型名称 | 角色定位 | 参数是否更新 | 执行的计算类型 | 显存里需要存什么？ |
| :--- | :--- | :--- | :--- | :--- |
| **Actor（演员模型）** | 策略网络（Policy） | **更新** | 阶段 1：**自回归生成**（多个前向步）<br/>阶段 3：**训练**（前向 + 反向 + Adam 更新） | 模型参数 + 梯度 + 优化器状态 + 生成时用的 KVCache |
| **Critic（评论家模型）** | 价值网络（Value） | **更新** | 阶段 2：**推理**（单次前向）<br/>阶段 3：**训练**（前向 + 反向 + Adam 更新） | 模型参数 + 梯度 + 优化器状态 |
| **Reference（参考模型）** | 基准约束 | **冻结（不更新）** | 阶段 2：**推理**（单次前向） | **仅模型参数**（不需要梯度和优化器状态） |
| **Reward（奖励模型）** | 阅卷打分器 | **冻结（不更新）** | 阶段 2：**推理**（单次前向） | **仅模型参数** |

> **关键细节**：在论文（§2.3）中提到，Critic 和 Reward 模型甚至可能比 Actor 更大！例如可以用一个 7B 的 Actor 搭配 70B 的 Critic 和 Reward 模型，以获得更好的对齐效果。这种**异构的模型大小和计算负载**，决定了不同模型必须使用不同的分布式并行策略。

### 1.4 什么是 Dataflow（数据流）与“多对多通信”？
在传统深度学习或小模型强化学习（如 Atari 游戏里的 CNN/MLP 网络）中，训练流程可以建模为一张**有向无环图（DAG）**，即 **Dataflow（数据流）**：
* **节点（Node）**：代表一个神经网络的计算。
* **边（Edge）**：代表节点之间的数据依赖（上游的输出传给下游作输入）。

但在大模型 RLHF 中，Dataflow 的复杂度发生质变：
1. **每个节点不再是单卡小函数，而是一个分布式大模型程序**：7B～70B 的模型单卡装不下，一个节点背后可能横跨几十甚至上百张 GPU。
2. **每条边不再是内存拷贝，而是“多对多组播通信（Many-to-many Multicast）”**：比如 Actor 跑在 32 张卡上生成了一批数据，需要把这批数据切分并精准传给跑在 16 张卡上的 Critic 和跑在 8 张卡上的 Reward，这涉及到跨多组异构 GPU 集群的数据重新切分（Data Resharding）。

### 1.5 为什么一张 GPU 装不下大模型？3D 并行与 FSDP/ZeRO 原理
以一个 **70B（700 亿参数）** 的模型为例：
* 采用混合精度训练（参数 BF16 占 2 字节，梯度与 Adam 优化器状态 FP32 占 12～16 字节），仅静态存储就需要 **超过 1TB 的显存**，而单张 NVIDIA A100 只有 **80GB** 显存。因此必须把模型切分（Sharding）到多张 GPU 上：

1. **数据并行（DP, Data Parallelism）**：
   * 每张/每组 GPU 都有一份完整的模型副本（Replica），各自处理不同的输入数据子集，算完后通过 `All-Reduce` 汇总梯度更新参数。**DP 越大，模型副本越多，并发处理数据的能力越强，但每张卡的显存压力并没有减小。**
2. **ZeRO / FSDP（全分片数据并行）**：
   * 为了解决 DP 显存冗余问题，DeepSpeed ZeRO-3 和 PyTorch FSDP 把模型参数、梯度、优化器状态全部分片打散到所有 DP 卡上。每次计算某层前，临时通过 `All-Gather` 从其他卡收集该层完整参数，算完立刻释放。
3. **张量并行（TP, Tensor Parallelism）**：
   * 把模型每一层内部的矩阵乘法“横切或竖切”分给多张卡合力完成。因为每一层都要做卡间同步通信，**TP 对网络带宽要求极高**，通常只在单机 8 张 GPU 内部通过 NVLink（600GB/s）使用。
4. **流水线并行（PP, Pipeline Parallelism）**：
   * 把模型的不同层切分到不同 GPU 上（如卡 0 负责第 1～20 层，卡 1 负责第 21～40 层），像工厂流水线一样接力计算。
5. **3D 并行（PTD Parallelism）**：
   * 同时组合 **PP（`p`）、TP（`t`）、DP（`d`）**，总卡数 $N = p \times t \times d$。Megatron-LM 等框架即采用此架构。

### 1.6 核心矛盾：Actor“生成阶段”与“训练阶段”的冰火两重天
同一个 **Actor 模型**，在一轮 RLHF 中先后干两件硬件特性完全相反的活：

| 维度 | 阶段 1：生成阶段（Generation / Rollout） | 阶段 3：训练阶段（Training） |
| :--- | :--- | :--- |
| **计算特征** | 自回归解码：每次只预测 1 个新 token，串行跑成百上千次前向。 | 整段序列已知：一次性做 1 次前向 + 1 次反向传播。 |
| **硬件瓶颈** | **Memory-bound（访存密集型）**：GPU 算力严重吃不饱，时间全花在把权重和 **KVCache** 从显存搬运到计算核心上。 | **Compute-bound（计算密集型）**：大量高密度矩阵乘，算力利用率高，且显存需额外存梯度和优化器状态。 |
| **并行策略偏好** | **更小的 TP/PP + 更大的 DP（更多模型副本）**。论文指出：比如 7B 模型在 8 卡上用 TP=2、DP=4（切 2 份、复制 4 份）比 TP=8、DP=1 吞吐量高得多。 | **更大的模型并行度（TP/PP）**。比如 7B 模型在 8 卡上用 TP=8、DP=1，或 70B 模型用 TP=8、PP=8 来分摊巨大的训练显存与计算量。 |

**致命矛盾**：两个阶段各自最快的并行切分方式（`p-t-d`）不一样！因此每轮训练完更新参数后，Actor 必须把分散在各卡上的权重**重新洗牌、按推理的并行切法重新拼装**——即 **模型权重重分片（Model Weights Resharding）**。论文指出：如果直接把 70B 模型（140GB 权重）从训练设备传到生成设备，光同步权重就可能占掉一轮迭代 **36.4%** 的时间！

---

## 第二部分：论文摘要原文与逐句翻译

> **原文 1**：*Reinforcement Learning from Human Feedback (RLHF) is widely used in Large Language Model (LLM) alignment. Traditional RL can be modeled as a dataflow, where each node represents computation of a neural network (NN) and each edge denotes data dependencies between the NNs.*  
> **译文**：基于人类反馈的强化学习（RLHF）被广泛应用于大语言模型（LLM）的对齐中。传统的强化学习可以建模为一个数据流（Dataflow），其中每个节点代表一个神经网络的计算，每条边代表神经网络之间的数据依赖关系。
>
> **原文 2**：*RLHF complicates the dataflow by expanding each node into a distributed LLM training or generation program, and each edge into a many-to-many multicast. Traditional RL frameworks execute the dataflow using a single controller to instruct both intra-node computation and inter-node communication, which can be inefficient in RLHF due to large control dispatch overhead for distributed intra-node computation. Existing RLHF systems adopt a multi-controller paradigm, which can be inflexible due to nesting distributed computation and data communication.*  
> **译文**：RLHF 使这一数据流变得复杂：它将每个节点扩展为一个分布式的 LLM 训练或生成程序，并将每条边扩展为多对多的多播通信。传统的强化学习框架使用**单控制器**来执行数据流，同时指挥节点内部的计算与节点之间的通信；但在 RLHF 中，由于分布式节点内部计算的控制调度开销过大，这种方式效率低下。现有的 RLHF 系统采用**多控制器**范式，但由于将分布式计算与数据通信嵌套在一起，导致系统缺乏灵活性。
>
> **原文 3**：*We propose HybridFlow, which combines single-controller and multi-controller paradigms in a hybrid manner to enable flexible representation and efficient execution of the RLHF dataflow. We carefully design a set of hierarchical APIs that decouple and encapsulate computation and data dependencies in the complex RLHF dataflow, allowing efficient operation orchestration to implement RLHF algorithms and flexible mapping of the computation onto various devices.*  
> **译文**：我们提出了 **HybridFlow**，以混合方式结合单控制器与多控制器范式，从而实现 RLHF 数据流的灵活表达与高效执行。我们精心设计了一套**分层 API**，将复杂 RLHF 数据流中的计算与数据依赖解耦并封装起来，从而实现高效的操作编排以支持各类 RLHF 算法，并将计算灵活映射到不同的设备上。
>
> **原文 4**：*We further design a 3D-HybridEngine for efficient actor model resharding between training and generation phases, with zero memory redundancy and significantly reduced communication overhead. Our experimental results demonstrate $1.53\times \sim 20.57\times$ throughput improvement when running various RLHF algorithms using HybridFlow, as compared with state-of-the-art baselines.*  
> **译文**：此外，我们进一步设计了 **3D-HybridEngine**，用于在训练阶段与生成阶段之间高效地对 Actor 模型进行重分片，实现**零内存冗余**并显著降低通信开销。实验结果表明，与当前最先进的基线系统相比，使用 HybridFlow 运行多种 RLHF 算法时，吞吐量提升了 **$1.53\times \sim 20.57\times$**。

---

## 第三部分：第 1～2 节精讲——RLHF 数据流与现有系统的两难困境

### 3.1 【原图精讲】Figure 1：三种 RLHF 算法的数据流图

![Figure 1: Dataflow graph of 3 RLHF algorithms](./images/hybridflow/fig1_rlhf_dataflow.png)

**原图逐元素解析**：
* **顶部图例**：粉色圆圈代表 `actor`，黄色代表 `critic`，蓝色代表 `reference policy`，绿色代表 `reward model`，紫色代表 `cost model`。
* **纵轴三个虚线框（阶段 ①、②、③）**：
  * **① Generation（生成阶段）**：由 Actor 自回归生成回答。
  * **② Preparation（准备阶段）**：各个评估模型并行或依次做单次前向计算（`Fwd`），准备训练所需信号。
  * **③ Training（训练阶段）**：更新需要学习的模型参数。
* **三种算法的拓扑差异**：
  * **(a) PPO**：最经典结构。① Actor 生成 $\rightarrow$ ② Ref、RM、Critic 各自前向计算 $\rightarrow$ ③ Actor 和 Critic 一起训练更新。
  * **(b) Safe-RLHF**：为了兼顾“有用性”和“安全性”，在阶段 ② 多了一个紫色的 **Cost Fwd**（安全代价模型前向）；在阶段 ③ 多了一个 **Actor Fwd** 用来计算预训练损失 $\mathcal{L}_{ptx}$（防止对齐后通用能力退化），再送入 Actor Training。
  * **(c) ReMax**：为了省掉庞大的 Critic 模型，阶段 ③ 只有 Actor Training；但在阶段 ① 多出了**第二个 Actor Gen**（一个用采样解码生成回答，另一个用贪心解码 `do_sample=False` 生成基线回答），然后各自送入 RM Fwd 打分对比。

**核心结论**：不同 RLHF 算法的节点数和连线关系差异很大，系统必须具备极强的数据流表达灵活性。

---

### 3.2 【原图精讲】Figure 2：多控制器 vs HybridFlow 混合编程范式

![Figure 2: Multi-controller vs HybridFlow programming model](./images/hybridflow/fig2_programming_model.png)

**这张图是理解 HybridFlow 为什么能同时做到“灵活+高效”的关键**：

* **看图 (a) Existing RLHF frameworks（现有框架的多控制器实现）**：
  * 图右侧：Actor、Critic、Reward 各自是一组独立的分布式 Worker，**没有中央控制器**。
  * 图左侧代码框：
    * `Actor Model` 的代码里，黑色部分是本地计算和权重收集（`all_gather_weights()`、`logit = model(prompts)`），**蓝色部分是硬编码的跨模型点对点通信**（`all_gather_to_rank0(res)`、`send_critic(res)`、`send_rm(res)`）。
    * `Critic Model` 和 `Reward Model` 必须写一个 `while True:` 死循环，在精确的时机调用 `recv_actor()` 和 `broadcast(res)` 接数据。
  * **痛点总结（图右下角红叉 ❌）**：
    1. **不灵活（Inflexible）**：计算逻辑和数据依赖通信死死嵌套在一起，且深度耦合特定 LLM 系统。想把 PPO 改成 ReMax（去掉 Critic），Actor/RM 里的收发代码全得改！
    2. **低效（Inefficient）**：训练与生成切换开销大，且对模型放置（Placement）支持僵化。

* **看图 (b) HybridFlow（混合编程模型）**：
  * **顶层（红色框 `Inter-Node: Single-Controller`）**：只有一个单控制器，代码极其干净，只有 3 行：
    ```python
    responses = actor.gen(prompts)
    value = critic.comp_value(responses)
    reward = rm.comp_reward(responses)
    ```
  * **底层（绿色框 `Intra-Node: Multi-Controller`）**：`gen`、`comp_values`、`comp_reward` 内部依然是多控制器并行执行（`all_gather_weights()`、`model(...)`），但**完全不包含任何 `send_critic`、`recv_actor` 等跨模型通信代码**，算完直接 `return` 即可！
  * **优势总结（图右下角绿勾 ✅）**：
    1. **灵活（Flexible）**：计算与数据依赖彻底解耦，无缝集成任何现成 LLM 训练/推理框架（FSDP、Megatron-LM、vLLM）。
    2. **高效（Efficient）**：跨阶段切换零冗余，支持多种模型放置策略。

---

### 3.3 【原图精讲】Figure 3：模型放置策略与 GPU 空转现象

![Figure 3: Dataflow execution given a model placement plan](./images/hybridflow/fig3_placement_execution.png)

**原图逐元素解析**：
* **左图（Dataflow Graph）**：标准的 PPO 数据流。
* **中图（Placement）**：假设有 Machine A、B、C 三台机器共 6 张 GPU（编号 0～5）：
  * Actor 放在 Machine A 的 GPU 0-1；
  * Critic 放在 Machine B 的 GPU 2-3；
  * Reference（蓝）和 Reward（绿）**共置（Colocate）**在 Machine C 的 GPU 4-5 上。
* **右图（Execution Pattern 时间线）**：
  * 虚线框内的任务在不同 GPU 上可以**并行执行**（如 Ref 算完后，RM 在 C:4-5 算的同时，Critic 在 B:2-3 算 `Value`；最后 Actor Training 在 A:0-1 和 Critic Training 在 B:2-3 并行训练）。
  * **关键问题（为什么会空转？）**：因为 Ref 和 RM 共置在 C:4-5，它们只能分时串行执行（先蓝后绿）防止 OOM；而更致命的是，在 Actor 做 `Gen` 时，B:2-3 和 C:4-5 在干等；在 Actor/Critic 做 Training 时，C:4-5 也在干等。论文指出，图中的放置方式导致 Actor 和 Critic 各自有 **1/3 的 GPU 时间处于闲置（Idle）状态**！因此，**必须支持灵活切换不同的模型放置方案**，才能在不同集群规模下压榨出最高硬件利用率。

---

### 3.4 【原表精讲】Table 1：主流 RLHF 框架全维度对比

![Table 1: Comparison of RLHF frameworks](./images/hybridflow/table1_comparison.png)

**原表逐行解读**（底部 Execution Pattern 甘特图中，数字 `1～6` 分别代表：**1=生成回答，2=Reward 推理，3=Ref 推理，4=Critic 推理，5=Actor 训练，6=Critic 训练**）：

1. **DeepSpeed-Chat**：
   * **并行策略**：训练用 ZeRO，生成用 TP。
   * **权重切换**：每次从 ZeRO 重分片到 TP。
   * **放置策略**：**所有模型全部共置（Colocate）在同一批 GPU 上**。
   * **执行模式图**：所有 6 个步骤排成一队 `1 → 2 → 3 → 4 → 5 → 6` 顺序执行，没有并行，在超大集群上扩展性差。
2. **OpenRLHF**：
   * **并行策略**：训练用 ZeRO，生成用 TP。
   * **权重切换**：**训练和生成分别在不同 GPU 上存两份 Actor 权重**（内存冗余 + 频繁跨设备同步权重）。
   * **放置策略**：**完全分离（Standalone）**，每个模型独占一批 GPU。
   * **执行模式图**：步骤 `2, 3, 4` 可以并行，步骤 `5, 6` 可以并行；但在步骤 `1`（最耗时的 Actor 生成阶段）时，下面 4 组模型占用的 GPU **全部处于空转浪费状态**！
3. **NeMo-Aligner**：
   * **并行策略**：训练和生成强制使用**完全相同的 3D 并行配置**（共享权重，无需重分片）。
   * **缺陷**：生成阶段被迫用训练时的重度并行（比如大 TP/PP）且当时缺乏优化的推理引擎（无 KVCache），导致生成速度极慢（后续实验显示生成阶段占了它总迭代时间的 81.2%）。
   * **放置策略**：固定为 Actor/Ref 共置在一组卡，Critic/RM 共置在另一组卡（Split）。
4. **HybridFlow（本文方案）**：
   * **并行策略**：训练支持 **3D、ZeRO、FSDP**；生成支持 **3D 并行**（可与训练不同）。
   * **权重切换**：**零冗余模型重分片（3D-HybridEngine）**。
   * **放置与执行**：支持**任意模型放置策略**和**任意执行模式**，能根据模型大小和集群规模自动选择最优方案。

---

## 第四部分：第 3～4 节精讲——HybridFlow 整体架构与混合编程模型

### 4.1 【原图精讲】Figure 4：HybridFlow 系统整体架构

![Figure 4: Architecture of HybridFlow](./images/hybridflow/fig4_architecture.png)

**自顶向下的数据与控制流**：
1. **最顶层（User Input）**：用户只需提供三样东西——RLHF 数据流图（算法逻辑）、模型配置（各模型结构与并行策略 `(p, t, d)`）、设备配置（集群 GPU 数量）。
2. **左侧规划层（Auto Mapping → Resource Pool → Physical Devices）**：第 6 节的自动映射算法根据用户配置计算出最优的 `Model Placement`（放置方案），交由 `Resource Pool` 虚拟化物理 GPU 并完成设备分配（`Device Allocation`）。
3. **右侧执行层**：
   * **单控制器视角**：通过 `Transfer Protocol`（传输协议）协调跨模型的分布式数据重分片。
   * **多控制器视角**：`ParallelWorker`（包括 `3DParallelWorker`、`FSDPWorker`、`ZeROWorker`）在各自分配的设备上调用 `LLM Training Engine`（如 Megatron-LM、FSDP）和 `LLM Generation Engine`（如 vLLM）。
   * **核心桥梁**：Actor 节点内置 **3D-HybridEngine**，打通训练引擎与生成引擎之间的零冗余切换。

---

### 4.2 【原图精讲】Figure 5：分层 API 与异步数据重分片机制

![Figure 5: An illustration of hierarchical APIs](./images/hybridflow/fig5_hierarchical_apis.png)

**这是论文工程抽象最精华的一张图，分 `(a)` 和 `(b)` 两部分看**：

* **看图 (a) Actor model initialization（模型初始化）**：
  1. 用户定义一个 `ActorWorker` 类，继承自 `3DParallelWorker`（或 `FSDPWorker`），并在方法 `update_actor` 上加上装饰器 `@register(transfer_mode=3D_PROTO)`。
  2. 调用 `ResourcePool([n_gpus_per_machine] * n_machines)` 申请物理 GPU 资源池（例如图中 Machine 1 上的 6 张卡）。
  3. 调用 `ActorWorker(actor_config, resource_pool)` 将模型与资源池绑定，框架自动在底层建立好各组 GPUs 的 `TP/PP/DP` 通信组（图中 `DP0` 里的 `TP0,PP0` 和 `TP1,PP0`，以及 `DP1` 等）。

* **看图 (b) Data resharding and asynchronous execution（异步数据重分片，步骤 ①～⑥）**：
  假设上游 **Actor** 的并行配置是 `(p=1, t=2, d=3)`（共 6 张卡，3 个 DP 组），下游 **Critic** 的并行配置是 `(p=2, t=1, d=2)`（共 4 张卡，2 个 DP 组，且每个 DP 组有 2 个流水线阶段 PP0 和 PP1）。它们之间如何传数据？
  * **①-②**：Single Controller 调用 Actor，Actor 在 3 个 DP 组上并行计算，完成后**立即把“数据引用（Data Futures）”通过 `3D_PROTO` 的 `collect` 函数汇总返回给 Single Controller**（注意：此时真实的大张量还在 Actor 的 GPU 显存里，没有经过 Single Controller！）。
  * **③-④-⑤**：Single Controller 几乎零延迟地把这些 `Data Futures` 传给 Critic，Critic 通过 `3D_PROTO` 的 `distribute` 函数把 Futures 分发到自己的 `DP0` 和 `DP1` 组。
  * **⑥**：**真正的点对点张量传输只在 GPU 与 GPU 之间发生！** Critic 的每张 GPU 根据自己的 DP 编号，直接从 Actor 对应的 GPU 上拉取自己需要的那一小块局部数据（Local Batch），彻底避免了单控制器成为网络带宽瓶颈。同时，由于传递的是 `Data Future`，只要上游某部分数据就绪，下游就能异步触发执行。

---

### 4.3 论文附录核心表精讲：Table 3（传输协议）与 Table 4（模型原语 API）

论文在附录 A 和附录 B 给出了 HybridFlow 预置的 **传输协议（Table 3）** 和 **模型原语 API（Table 4）**，这里直接列出并解释其关键设计：

#### Table 3：HybridFlow 中的传输协议（Transfer Protocols）
在 3D 并行中，用 `(p, t, d)` 分别表示某张卡在流水线（PP）、张量（TP）、数据（DP）并行组中的编号：

| 协议名称 | `Distribute`（分发函数） | `Collect`（收集函数） | 典型使用场景 |
| :--- | :--- | :--- | :--- |
| **`ONE_TO_ALL`** | 将数据广播给所有 GPU Rank | 从所有 Rank 收集数据 | 所有 Worker 执行完全相同输入和代码的操作，例如模型初始化 |
| **`3D_PROTO`** | 按 DP 切分数据，分发给各 DP 组并在组内广播 | **只从每个 DP 组中最后一级流水线（`p=-1`）且 `t=0` 的卡上**收集并拼接输出 | 标准的 3D 并行训练/推理（如 Megatron-LM）。因为只有最后一层流水线才输出最终结果，且同一 DP 组内各 TP 卡结果相同，所以只取 `p=-1, t=0` 避免重复传输！ |
| **`3D_ALL_MICRO_DP`** | 按 Micro-DP 大小切分数据，分发给各 Micro-DP 组并在组内广播 | 从所有 Micro-DP 组中 `local_rank=0` 的卡上收集并拼接 | 配合 **3D-HybridEngine** 使用，处理 Actor 在训练与生成之间切换时的 Micro-DP 数据分发 |
| **`3D_PP_ONLY`** | 广播给所有 Rank | 只从 `t=0, d=0` 的所有 PP 卡收集拼接 | 用于检查各流水线阶段的模型权重名称（因为各 TP 和 DP 组权重名相同） |
| **`DP_PROTO`** | 按批次切分并分发给所有 DP Rank | 从所有 DP Rank 收集并拼接 | 纯数据并行（如 FSDP / ZeRO）训练 |
| **`ALL_TO_ALL`** | 无切分操作 | 收集所有 Rank 的输出 | 调试模式（允许用户手动给每个 Worker 指定不同输入并查看各自输出） |

#### Table 4：各模型类提供的原语 API
* **`Actor` 类**：
  * `generate_sequence`（自回归生成）：输入 Prompts，返回生成的 Responses 及每个 token 的对数概率。
  * `compute_log_prob`（单次前向）：计算 Prompt 和 Response 每个 token 的对数概率（PPO 中可选）。
  * `compute_loss`（单次前向）：计算预训练数据集上的交叉熵损失（用于 Safe-RLHF / PPO-ptx）。
  * `update_actor`（前向+反向+参数更新）：根据 Advantage、Return 和预训练损失更新 Actor 权重，已内置 PPO、Safe-RLHF、ReMax、GRPO 等多种损失函数。
* **`Critic` 类**：`compute_values`（前向算价值）、`update_critic`（均方误差损失更新 Critic）。
* **`Reference Policy` 类**：`compute_ref_log_prob`（前向算参考对数概率，用于 KL 约束）。
* **`Reward` 类**：`compute_reward`（前向计算 token 级或句子级奖励分）。
* **纯数值计算函数**：`compute_advantage`（无神经网络前向，直接根据 Value 和 Reward 计算 GAE 优势）。

---

### 4.4 【原图精讲】Figure 6：几行代码切换 PPO / ReMax / Safe-RLHF

![Figure 6: Implementation of PPO, ReMax, and Safe-RLHF](./images/hybridflow/fig6_algorithms_code.png)

**原图逐行解析**：
图中的白色底代码就是完整的 **PPO** 主循环（仅 8 行核心调用）：
1. Stage 1：`actor.generate_sequences(prompts)` 生成回答。
2. Stage 2：依次调用 `critic.compute_values`、`reference.compute_log_prob`、`reward.compute_reward`，然后 `compute_advantages`。
3. Stage 3：调用 `critic.update_critic` 和 `actor.update_actor` 更新参数。

**如何魔改算法？**
* **变成 Safe-RLHF（红色虚线框）**：只需初始化一个复用 `RewardWorker` 的 `cost` 模型，在 Stage 2 加一行 `cost.compute_cost(batch)`，在 Stage 3 加两行计算 `pretrain_loss` 塞进 `batch`，其余代码完全不动！
* **变成 ReMax（蓝色虚线框）**：在 Stage 1 多加一行 `actor.generate_sequences(prompts, do_sample=False)` 做贪心生成，然后把标蓝叉 `❌` 的两行 `critic` 相关代码删掉即可！

---

## 第五部分：第 5 节精讲——3D-HybridEngine（零内存冗余的重分片引擎）

### 5.1 并行组定义与核心数量关系公式
为了彻底消除传统框架（如 OpenRLHF）同时存两份 Actor 权重造成的显存翻倍，HybridFlow 坚持**让 Actor 的训练阶段和生成阶段共享同一批 $N_a$ 张 GPU，串行复用同一份权重**。

论文定义了两套 3D 并行符号：
* **训练阶段（`p-t-d`）**：$p$ 个流水线阶段、$t$ 个张量分片、$d$ 个训练数据并行副本，满足：
  $$N_a = p \times t \times d$$
* **生成阶段（`p_g-t_g-d_g-d`）**：$p_g$ 个生成流水线阶段、$t_g$ 个生成张量分片，以及新引入的**微数据并行组大小 $d_g$（Micro Data-Parallel Group）**。每个训练 DP 副本在生成阶段会被拆分成 $d_g$ 个独立的微数据并行副本，从而满足：
  $$N_a = p_g \times t_g \times d_g \times d \implies d_g = \frac{p \cdot t}{p_g \cdot t_g}$$

> **直觉例子**：假设 $N_a = 8$ 张卡，训练时用 `1-4-2`（$p=1, t=4, d=2$），生成时想用更小的 TP 来提高并发，设 `p_g=1, t_g=2`。代入公式得 $d_g = \frac{1 \times 4}{1 \times 2} = 2$。于是生成的并行配置就是 `1-2-2-2`：原本的 2 个训练 DP 副本，变成了 $2 \times 2 = 4$ 个独立生成副本，同时处理 4 份微批次（micro-batch）的 Prompt！

### 5.2 【原图精讲】Figure 7：3D-HybridEngine 单轮迭代 5 步工作流

![Figure 7: 3D-HybridEngine workflow in one RLHF iteration](./images/hybridflow/fig7_3d_hybridengine_workflow.png)

图中以 **4 张 GPU** 为例，训练配置为 `1-2-2`（`p-t-d`），生成配置为 `1-1-2-2`（`p_g-t_g-d_g-d`）：
* **① All Gather Model weights（权重重分片为生成模式）**：在每个 Micro-DP 组内（卡 `[1, 2]` 一组、卡 `[3, 4]` 一组），通过 `All-Gather` 聚齐上一轮训练更新后的完整模型权重。
* **② Load prompts（分发输入）**：DataLoader 将 `P1, P2, P3, P4` 分别加载到 4 个独立的 Micro-DP 生成副本上。
* **③ Generate and AllGather responses（生成并汇总回答）**：4 张卡各自高速生成 `R1～R4`，随后在每个 Micro-DP 组内做 `All-Gather` 汇总（使得同组内的卡 `[1, 2]` 都拿到 `P1 R1, P2 R2`）。
* **④ Partition weights to train mode（权重切分回训练模式）**：每张卡直接丢弃生成时临时聚齐的其他分片权重，**保留自己原本就有的那一半训练权重分片**（橙色半块），瞬间切回 `1-2-2` 训练模式（红色虚线表示 TP 组 `[1,2]` 和 `[3,4]`）。
* **⑤ Training（模型更新）**：计算损失并更新训练权重，随后进入下一轮迭代。

---

### 5.3 【原图精讲】Figure 8：HybridFlow-V vs HybridFlow 权重重分片对比（核心难点）

![Figure 8: Model weights resharding](./images/hybridflow/fig8_weights_resharding.png)

**这是整篇论文最精彩的系统工程设计**。图中展示 2 台机器共 8 张 GPU（G1～G8），训练采用 `1-4-2`（TP 组 `[G1..G4]`、`[G5..G8]`；DP 组 `[G1,G5]`、`[G2,G6]` 等），生成采用 `1-2-2-2`（需要 4 个 TP=2 的生成组）。

#### 先看图 (a) HybridFlow-V（朴素连续分组为什么会出问题？）
如果生成阶段按传统习惯把**相邻的卡**划成 TP 组（即 `[G1,G2]`、`[G3,G4]`、`[G5,G6]`、`[G7,G8]`）：
* **看橙色权重条的位置**：在训练时，G1 存第 1 份权重，G2 存第 2 份，G3 存第 3 份，G4 存第 4 份。
* 切到生成时，因为 TP=2，模型被切成两半（左半块和右半块）：
  * G1（组1左）需要左半块，正好包含它训练时的第 1 份；
  * **但 G2（组1右）需要右半块（第 3、4 份），和它自己训练时存的第 2 份完全不重合！**
  * **G3（组2左）需要左半块（第 1、2 份），和它自己训练时存的第 3 份也完全不重合！**
* **恶果**：
  1. **通信量巨大**：必须先在 `[G1..G4]` 之间做全量 `All-Gather` 聚齐整套权重（峰值显存直接飙到完整模型大小 $M$），再丢掉不用的部分；
  2. **存在显存冗余（图中灰色块）**：G2、G3、G6、G7 在生成期间还不得不额外占着灰色显存，专门用来备份它们原来的训练权重，否则训练时权重就丢了！

#### 再看图 (b) HybridFlow（优化后的跨步分组如何实现“零冗余”？）
HybridFlow 巧妙改变了生成阶段 TP/PP 组的选卡规则——**按步长 $\frac{t}{t_g}$ 隔位选卡形成生成 TP 组，并沿着生成 TP 维度连续选卡形成 Micro-DP 组**：
* 在图中 $\frac{t}{t_g} = \frac{4}{2} = 2$，于是生成 TP 组变成 **`[G1, G3]`、`[G2, G4]`、`[G5, G7]`、`[G6, G8]`**（虚线连接）；而 Micro-DP 组变成 **`[G1, G2]`、`[G3, G4]`、`[G5, G6]`、`[G7, G8]`**（彩色底框）。
* **奇迹发生了**：
  * 生成 TP 组 `[G1, G3]` 里，G1 训练时本来就存第 1 份（属于左半块），G3 本来就存第 3 份（属于右半块）！
  * 生成 TP 组 `[G2, G4]` 里，G2 本来就存第 2 份（属于左半块），G4 本来就存第 4 份（属于右半块）！
* **两大收益**：
  1. **零内存冗余（没有灰色块了！）**：每张卡在训练时存的那份权重，**100% 就是它生成时要用的权重的一部分**，直接原地复用，冗余显存严格为 **0**！
  2. **极小范围的并发 `All-Gather`**：切换时，只需要在极小的 Micro-DP 组内部（例如 `[G1, G2]` 之间、 `[G3, G4]` 之间）并发执行 2 张卡的 `All-Gather` 即可，通信量骤降！

---

### 5.4 【原表精讲】Table 2：训练-生成切换的通信量、峰值显存与冗余内存对比

![Table 2: Transition overhead between training and generation](./images/hybridflow/table2_transition_overhead.png)

设 Actor 模型总参数量为 $M$，使用 $N_a = t \cdot p \cdot d$ 张 GPU。Table 2 精确量化了三种设计的开销对比：

| 指标 | DeepSpeed-Chat | HybridFlow-V（朴素分组） | **HybridFlow（优化分组）** |
| :--- | :---: | :---: | :---: |
| **通信量（Comm. Vol）** | $\frac{tpd - 1}{tpd} M$ | $\frac{tp - 1}{tp} M$ | **$\frac{tp - t_g p_g}{t_g p_g t p} M$**（即 $\frac{d_g - 1}{tp} M$） |
| **峰值权重显存（Peak Mem.）** | $M$ | $M$ | **$\frac{1}{t_g p_g} M$**（仅等于单卡生成分片大小） |
| **冗余显存（Redundancy）** | $\frac{1}{tpd} M$ | $\frac{1}{tp} M$ | **$0$** |

**代入数字感受一下差距**：假设 70B 模型（$M = 140\text{GB}$），训练用 $t=8, p=8$（$tp=64$），生成用 $t_g=8, p_g=1$（$t_g p_g = 8, d_g = 8$）：
* DS-Chat 和 HybridFlow-V 每次切换每张卡峰值都要装下整整 **140GB** 的完整模型（极易 OOM，不得不拆成多层反复收集），通信量接近 $1 M$；
* 而 **HybridFlow** 的单卡峰值显存只有 $\frac{1}{8} M = \mathbf{17.5\text{GB}}$，冗余显存为 **0**，通信量也缩小了约 **8 倍**！

---

## 第六部分：第 6～7 节精讲——自动设备映射算法与工程实现

### 6.1 Algorithm 1 & Algorithm 2：如何自动寻找最优 GPU 放置与并行策略？
给定 RLHF 数据流图 $D$、包含 $k$ 个大模型 $[l_1, \dots, l_k]$、总 GPU 数 $N$ 和单卡显存容量 $Q$：
1. **枚举放置方案（`get_placements`）**：对于 PPO 的 4 个模型，把 4 个模型划分到若干个共置组（Colocated Set）中，本质上是集合划分问题（Bell 数），共有 **$B_4 = 15$ 种合法放置方案**（从“4 个全部共置在 1 组卡上”到“4 个完全分离在 4 组卡上”）。
2. **显存安全底线（`get_min_alloc`）**：对每种放置方案，计算每个共置组不发生 OOM 所需的最小 GPU 数量 $A_{min}$。
3. **搜索设备分配与最优并行策略（`auto_parallel` / Algorithm 2）**：从 $A_{min}$ 开始枚举分配给各组的卡数 $A$；对组内每个模型遍历可行的 `(p, t, d)` 组合，利用解析性能模拟器 `simu`（分别针对训练、推理和生成建立的 Roofline/耗时模型）估算各阶段延迟。
4. **计算端到端单轮耗时（`d_cost`）**：
   * **同一个共置组（Colocated Set）内**的模型如果处于同一阶段，它们分时串行执行，耗时**相加（`+`）**；
   * **不同共置组**的模型在同一阶段可以并行执行，该阶段总耗时取各组的**最大值（`max`）**。
   * 最终返回单轮总耗时最小的全局最优配置。

### 6.2 第 7 节：工程实现细节（1.2 万行代码构成）
* **混合编程模型（1.8k LoC）**：单控制器基于 **Ray** 的 RPC 协调执行顺序，中间数据封装在 `TensorDict` 中；在推理引擎 **vLLM** 中，将原本集中式的 KVCache 管理器改造为分布式管理器，以适配多控制器范式。
* **3D-HybridEngine（2.4k LoC）**：基于 Megatron-LM 和 vLLM 实现。训练与生成权重使用独立显存缓冲区，训练期间将生成缓冲区卸载至 CPU 内存，切换时重载并用 NCCL 在 Micro-DP 组内聚合；生成结束后将 KVCache 卸载到 CPU 并在下一轮重载。
* **自动映射算法（1.9k LoC）**：包含训练、推理、生成三个负载模拟器，在训练正式启动前于 CPU 上离线运行（即使对于 70B + 128 卡规模，通过缓存最优并行策略，搜索时间最多也不超过半小时，相比数天的 RLHF 训练可忽略不计）。

---

## 第七部分：第 8 节精讲——实验评估与实验图表全解

### 7.1 实验环境、数据集与基线系统
* **硬件集群**：16 台机器共 **128 张 NVIDIA A100-80GB GPU**（机内 600GB/s NVLink 互联，机间 200Gbps 网络）。
* **模型与数据**：Llama 系列 **7B、13B、34B、70B** 模型，使用 `Dahoas/full-hh-rlhf` 数据集；为保证公平对比，输入 Prompt 和生成 Response 长度均固定为 **1024**，Global Batch Size 为 **1024**。
* **基线系统**：DeepSpeed-Chat (v0.14.0)、OpenRLHF (v0.2.5)、NeMo-Aligner (v0.2.0)（注：NeMo-Aligner 不支持 ReMax）。
* **评测指标**：端到端 RLHF 吞吐量（Tokens / sec = 全局批次的总 Prompt+Response token 数 ÷ 单轮迭代时间）。

---

### 7.2 【原图精讲】Figure 9、Figure 10、Figure 11：PPO / ReMax / Safe-RLHF 端到端吞吐量

![Figure 9: PPO throughput](./images/hybridflow/fig9_ppo_throughput.png)

![Figure 10: ReMax throughput](./images/hybridflow/fig10_remax_throughput.png)

![Figure 11: Safe-RLHF throughput](./images/hybridflow/fig11_saferlhf_throughput.png)

**三组端到端实验的核心解读**：
1. **全面大幅领先**：绿色柱子（HybridFlow）在 7B、13B、34B、70B 以及从 8 卡到 128 卡的**所有测试点上均取得最高吞吐量**，整体实现 **$1.53\times \sim 20.57\times$** 的加速比：
   * 在 **PPO（Figure 9）** 上，相比 DeepSpeed-Chat 平均提速 **3.67×**（最高 7.84×），相比 OpenRLHF 平均提速 **3.25×**（最高 5.93×），相比 NeMo-Aligner 平均提速 **12.52×**（最高 **20.57×**）。
   * 在 **70B 大模型**上优势最为惊人，PPO 平均提速达 **9.64×**：一方面因为 HybridFlow 比 DS-Chat 和 OpenRLHF 分别减少了高达 **71.2%** 和 **89.1%** 的阶段切换开销；另一方面 DS-Chat/OpenRLHF 训练使用 ZeRO-3 会引发大量跨机通信。
   * **NeMo-Aligner 为什么特别慢？** 因为它在生成阶段缺少 KVCache（及高效推理引擎），导致生成阶段占用了整个 RLHF 迭代高达 **81.2%** 的时间。
2. **强扩展性（Strong Scaling）**：在固定 Global Batch Size=1024、集群从最小卡数扩展到 128 卡时，HybridFlow 的平均强扩展效率达到 **66.8%**。即使在 7B 模型扩展到 128 卡（单卡局部 batch 很小）的极端场景下，HybridFlow 仍能靠自动放置策略比最强基线 OpenRLHF 快 **1.53×～1.71×**。

---

### 7.3 【原图精讲】Figure 12 & Figure 13：不同模型放置策略的性能对比

![Figure 12 & 13: Placement comparison](./images/hybridflow/fig12_13_placement_ablation.png)

这两张图对比了 4 种放置策略：`Colocate`（DS-Chat 风格全共置）、`Split`（NeMo-Aligner 风格分组共置）、`Standalone`（OpenRLHF 风格全分离）、`HybridFlow`（Algorithm 1 自动寻优）：
* **同尺寸模型（Figure 12，13B 与 34B）**：
  * **中小集群（16～64 卡）**：`Colocate` 表现最好，因为此时每个模型都能吃满全部 GPU 算力，共置可以彻底消除闲置。
  * **大集群（96～128 卡）**：`Colocate` 反而变慢（因为 Global Batch Size 固定，卡太多导致单卡计算量太小、通信占比飙升），此时 `Split`（96 卡）或 `Standalone`（128 卡时分配 64 卡给 Actor、32 卡给 Critic、16+16 卡给 Ref 和 RM）实现多模型并发执行，反超全共置！而 `HybridFlow` 总能精准命中每档卡数下的最优策略。
* **异构尺寸模型（Figure 13，13B Actor/Ref + 70B Critic/Reward）**：
  * 64 卡以内仍是 `Colocate` 最优（平均高出 44.8%）；96 卡时 `Split` 最优；128 卡时，HybridFlow 找到的**混合非对称放置方案**（将 Actor、Ref、Reward 共置在 64 张卡上，把另外 64 张卡单独留给 70B Critic）吞吐量最高——因为 13B 的 Actor/Ref 算得很快，把 70B Reward 和它们放一起能填满 Preparation 阶段的空隙，同时让 Actor 和 Critic 在 Training 阶段并行更新。

---

### 7.4 【原图精讲】Figure 14 & Figure 15：3D-HybridEngine 切换耗时与生成并行度拆解

![Figure 14: Transition time between actor training and generation](./images/hybridflow/fig14_transition_time.png)

* **Figure 14（训练-生成切换耗时对比）**：
  * 横轴是 GPU 数量，纵轴是每次重分片/权重同步的时间（秒）。
  * 蓝色（OpenRLHF，跨机同步两份权重）和橙色（DS-Chat，全集群 `All-Gather`）耗时极长，在 70B 模型下甚至需要 **80～100 秒**，且由于显存不足不得不分多层反复收集；绿色（HybridFlow-V，训练 TP/PP 组内收集）仍需约 20～40 秒；而红色（**HybridFlow**）凭借微数据并行组内局部 `All-Gather` 与零内存冗余，**平均减少 55.2%（11.7s）的切换时间，在 70B 模型上最高减少 89.1%（78.2s）**，且在不同卡数下耗时保持稳定！

![Figure 15: Time breakdown on different generation parallel sizes](./images/hybridflow/fig15_gen_parallel_breakdown.png)

* **Figure 15（生成阶段不同 TP 切分大小的时间拆解）**：
  * 在 16 卡上固定训练并行度为 `1-8-2`（$T=8$），改变生成阶段张量并行度 $T_g$ 从 8 降到 1（相应微数据并行副本数 $D_g = 8 / T_g$ 从 1 增到 8）。
  * **核心发现**：
    1. 如果像 NeMo-Aligner 那样在生成阶段硬用和训练一样的 $T_g=8, D_g=1$，生成耗时（蓝色柱）是最长的！
    2. 减小 $T_g$、增大 $D_g$ 可以大幅压低生成耗时：7B 模型在 **$T_g=2, D_g=4$** 时最优（生成延迟降低 **60.3%**）；13B 模型在 **$T_g=4, D_g=2$** 时最优（生成延迟降低 **36.4%**）。
    3. **为什么 $T_g$ 不是越小越好（例如 $T_g=1$ 反而变慢）？** 因为 $T_g$ 太小时，每张卡上需要承载的 KVCache 显存比例变大，挤占了可用并发 Batch Size，反而导致吞吐下降。这进一步证明了 **3D-HybridEngine 支持在训练和生成阶段独立调节不同并行度** 的必要性。
