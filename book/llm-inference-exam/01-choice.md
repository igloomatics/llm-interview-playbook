# 第一部分：选择题（12 题，每题 5 分，共 60 分）

> 每小题给出四个选项，只有一项符合题意。**先盖住「答案与解析」自测，再对照。**

---

## 1. Self-Attention 的注意力计算复杂度

设序列长度为 $n$，模型隐藏维度为 $d$，则标准 Self-Attention 在单层前向传播中，注意力计算部分（即 $QK^\top$ 与 $\mathrm{softmax}(QK^\top)V$）的时间复杂度为

- (A) $O(nd)$
- (B) $O(n^2 d)$
- (C) $O(nd^2)$
- (D) $O(n^2 d^2)$

**答案：B**

> $QK^\top$ 得到的注意力矩阵形状为 $n\times n$，每个元素是两个 $d$ 维向量的内积、代价 $d$，故 $O(n^2 d)$；再乘 $V$ 同阶。
> A 是单个 attention 头内某一步的量级；C 是线性投影层（$X W$）的复杂度；D 把 $n,d$ 都当二次项，是极端高估。

---

## 2. KV Cache 的作用

关于 KV Cache 的作用，下列说法正确的是

- (A) KV Cache 主要用于降低 Prefill 阶段的计算量
- (B) KV Cache 通过缓存历史 token 的 $Q$ 向量避免重复计算
- (C) KV Cache 是自回归解码时降低每步时间复杂度从 $O(n^2 d)$ 到 $O(nd)$ 的关键
- (D) KV Cache 在 Decode 阶段可以被安全丢弃以节省显存

**答案：C**

> Decode 阶段每步若不缓存 KV，需要重新计算历史所有 token 的 $K,V$，复杂度 $O(n^2 d)$；缓存后只需当前 $q\cdot K$ 与 $\mathrm{softmax}\cdot V$，复杂度 $O(nd)$。
> 缓存的是 $K,V$ 而非 $Q$（B 错）；Decode 阶段恰恰**依赖** KV Cache，丢弃就得重算（D 错）；它服务 Decode 而非 Prefill（A 错）。

---

## 3. MHA / MQA / GQA 的 KV Cache 读取量

设模型有 $h=32$ 个注意力头，每头维度 $d_h=128$，序列长度 $L=2048$，使用 fp16 存储。关于 MHA、MQA、GQA（分组数 $G=8$）三种方案在**单条请求** Decode 阶段每步所需读取的 KV Cache 数据量（字节）大小关系，下列正确的是

- (A) MHA = GQA = MQA
- (B) MHA > GQA > MQA 且 GQA 介于二者之间
- (C) MQA > GQA > MHA
- (D) MHA > MQA > GQA

**答案：B**

> 单步 Decode 需读取全部 KV Cache：
> $\text{MHA}=2Lh\,d_h\cdot 2$ 字节，$\text{GQA}=2L\,h_{\text{KV}}\,d_h\cdot 2$ 字节，$\text{MQA}=2L\cdot 1\cdot d_h\cdot 2$ 字节。
> 因 KV 头数 $h > h_{\text{KV}}=G > 1$，故 MHA（8 MB 级）> GQA > MQA，三者显存占用与读取量同序。

---

## 4. RoPE 相对绝对正弦位置编码的优势（找错）

关于 RoPE（旋转位置编码）相对于绝对正弦位置编码的优势，下列说法**错误**的是

- (A) RoPE 仅作用于 $Q$、$K$ 而不作用于 $V$，相对位置信息通过旋转矩阵的内积自然得到
- (B) RoPE 具有远程衰减性质，有助于模型关注局部依赖
- (C) RoPE 可以通过调整旋转基 $\theta$ 的缩放因子（如 NTK-aware scaling）实现长度外推
- (D) RoPE 的引入使得注意力计算的时间复杂度从 $O(n^2 d)$ 上升至 $O(n^3)$

**答案：D**

> RoPE 只是在 $Q$、$K$ 上做旋转矩阵乘法，复杂度仍为 $O(nd)$；它**不改变**注意力 $O(n^2 d)$ 的复杂度结构。A、B、C 均为正确描述。

---

## 5. Prefill 与 Decode 的计算特性

关于 Prefill 阶段与 Decode 阶段的计算特性，下列判断正确的是

- (A) Prefill 通常是 Memory-bound，Decode 通常是 Compute-bound
- (B) Prefill 通常是 Compute-bound，Decode 通常是 Memory-bound
- (C) 两个阶段都是 Compute-bound
- (D) 两个阶段都是 Memory-bound

**答案：B**

> Prefill 阶段一次处理长 prompt，每 token 计算量 $O(nd)$，算术强度高 → **Compute-bound**；
> Decode 阶段每步只处理 1 个 token，但需读取全部 KV Cache，算术强度低 → **Memory-bound**。

---

## 6. PagedAttention 解决的显存问题（找不包括）

PagedAttention 主要解决的显存问题**不包括**

- (A) KV Cache 的内部碎片（Internal Fragmentation）
- (B) KV Cache 的外部碎片（External Fragmentation）
- (C) 请求序列长度差异导致的预分配浪费
- (D) Decode 阶段每步矩阵乘法的算子融合效率

**答案：D**

> PagedAttention 以固定大小 Block（如 16 token）组织 KV Cache，消除内部 / 外部碎片与预分配浪费；它并**不直接**优化算子融合效率（那是 kernel 层面的事）。

---

## 7. Static / Continuous / In-flight Batching（找对）

关于 Static Batching、Continuous Batching 与 In-flight Batching 的描述，**正确**的是

- (A) Static Batching 在请求长度差异时 GPU 利用率最高
- (B) Continuous Batching 允许在任意 token 边界插入新请求、踢出已完成请求
- (C) In-flight Batching 等价于 Continuous Batching，只是 NVIDIA 的命名
- (D) Continuous Batching 要求所有请求的 Prefill 必须同时完成才能进入 Decode

**答案：B**

> Continuous Batching（又称 Iteration-level Batching）以 token 为单位调度，请求完成后立即让出位置给新请求。
> In-flight Batching 是 NVIDIA TensorRT-LLM 中的实现名称，包含 Continuous Batching + 多模态 / 多请求 in-flight 优化，并非完全等价（C 错）。

---

## 8. GPTQ / AWQ / SmoothQuant 核心思想匹配（找对）

下列关于 GPTQ、AWQ、SmoothQuant 三种量化算法的核心思想匹配，**正确**的是

- (A) GPTQ 基于激活平滑迁移；AWQ 基于 Hessian；SmoothQuant 基于显著通道缩放
- (B) GPTQ 基于 Hessian；AWQ 基于显著通道缩放；SmoothQuant 基于激活平滑迁移
- (C) 三者都属于 QAT 量化感知训练方法
- (D) 三者都只量化权重而不量化激活值

**答案：B**

> GPTQ 基于 Hessian 二阶信息逐列量化权重；AWQ 通过识别显著权重通道并按缩放因子等效转移量化难度；SmoothQuant 通过 $S$ 矩阵将激活离群点平滑到权重。三者都是 **PTQ**（训练后量化，C 错）；SmoothQuant 正是为了同时量化激活（D 错）。

---

## 9. Activation 比 Weight 更难量化的根本原因

大模型中 Activation 比 Weight 更难量化的根本原因，**最准确**的描述是

- (A) 激活值的数值范围比权重大，但分布更均匀
- (B) 激活值在少数通道上存在显著的离群点（Outlier），导致整体量化误差被少数通道主导
- (C) 激活值的数量比权重多，量化开销大
- (D) 激活值只出现在推理时，权重出现在训练时

**答案：B**

> 激活值在少数通道（通常占 0.1%~1%）出现远大于其它通道的离群点（如 30×）；若用 per-tensor 量化，整体 scale 被离群点拉大，正常通道精度损失严重。

---

## 10. Speculative Decoding 的数学结论

关于 Speculative Decoding（推测解码）的"草稿模型—验证模型"机制，下列数学结论**正确**的是

- (A) 接受率越高，最终生成分布越偏离目标大模型
- (B) 草稿模型 $q$ 与目标模型 $p$ 不一致时，被接受的 token 服从 $p$ 的分布，被拒绝时无修正机制
- (C) 草稿模型 $q$ 与目标模型 $p$ 不一致时，通过拒绝采样与重新归一化，最终输出严格服从 $p$ 的分布
- (D) Speculative Decoding 只能加速 Greedy Search，不能加速 Top-p 采样

**答案：C**

> Speculative Decoding 通过拒绝采样：以 $\min(1,\,p/q)$ 接受草稿 token；若拒绝，则按 $(p-q)^+$ 归一化后重新采样。可以严格证明输出分布等于 $p$，对 Greedy 与 Top-p 均有效（详见解答题 23）。

---

## 11. FlashAttention 的 IO 复杂度

FlashAttention V1/V2 通过 Tiling（分块）与 Recomputation（重计算）显著降低了 HBM 读写量。设序列长度 $N$，头维度 $d$，SRAM 大小 $M$。关于其 IO 复杂度，下列**正确**的是

- (A) $O(N^2)$，与标准注意力相同
- (B) $O(N^2 d^2/M)$，相比标准注意力的 $O(N^2 + Nd)$ 在长序列时显著降低
- (C) $O(Nd)$，远低于标准注意力
- (D) $O(N^2 d/M)$，与序列长度线性相关

**答案：B**

> FlashAttention IO 复杂度 $O(N^2 d^2/M)$，其中 $M$ 为 SRAM 大小。当 $M$ 较大时可显著低于标准注意力的 $O(N^2 + Nd)$ HBM 访问量（详见解答题 21）。

---

## 12. TP / PP / SP 在推理场景的应用（找错）

下列关于 Tensor Parallelism（TP）、Pipeline Parallelism（PP）、Sequence Parallelism（SP）在**推理场景**下的应用，**错误**的是

- (A) TP 主要通过切分 Attention 与 MLP 的权重矩阵降低单卡显存与计算压力
- (B) PP 在推理时主要瓶颈是 Bubble 空闲与跨 stage 通信延迟，在低并发下效率较低
- (C) SP 主要用于切分 LayerNorm/Dropout 等非张量并行层的激活，降低长序列下激活显存
- (D) TP 通常在所有层（含 LayerNorm、Embedding、LM Head）都做切分，不存在复制层

**答案：D**

> TP **不切分** LayerNorm、RMSNorm 等层（这些层在 TP 中被复制到每个 rank 上）；Embedding / LM Head 可按词表维度切分。因此"所有层都做切分"是错误的。

---

## 选择题速查表

| 题号 | 答案 | 一句话考点 |
|:----:|:----:|------------|
| 1 | B | 注意力计算 $O(n^2d)$ |
| 2 | C | KV Cache 把每步从 $O(n^2d)$ 降到 $O(nd)$ |
| 3 | B | MHA > GQA > MQA（KV 头数决定） |
| 4 | D | RoPE 不改变 $O(n^2d)$ 复杂度 |
| 5 | B | Prefill 算力受限，Decode 带宽受限 |
| 6 | D | PagedAttention 治碎片，不治算子融合 |
| 7 | B | Continuous Batching = 迭代级调度 |
| 8 | B | GPTQ=Hessian / AWQ=显著通道 / SmoothQuant=平滑迁移 |
| 9 | B | 激活离群点主导量化误差 |
| 10 | C | 拒绝采样保证输出严格服从 $p$ |
| 11 | B | FlashAttention IO $O(N^2d^2/M)$ |
| 12 | D | TP 不切 LayerNorm，存在复制层 |

---

下一部分 → [第二部分：填空题](02-fill-blank.md)
