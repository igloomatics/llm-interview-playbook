# 第三部分：解答题（6 题，共 60 分）

> 解答应写出文字说明、证明过程或演算步骤。本部分给出完整参考解答与解析。

---

## 19. KV Cache 必要性推导（10 分）

设有一个 $L$ 层 Transformer 解码器进行自回归生成。已知：序列长度 $n$，隐藏维度 $d$，注意力头数 $h$，每头维度 $d_h=d/h$，使用 fp16 存储。

1. 推导**不使用** KV Cache 时，生成第 $n+1$ 个 token 所需的注意力浮点运算量（FLOPs）与 KV 矩阵构造所需的 FLOPs；（4 分）
2. 推导**使用** KV Cache 时，生成第 $n+1$ 个 token 所需的注意力 FLOPs，并据此说明 KV Cache 将每步复杂度从 $O(n^2 d)$ 降到 $O(nd)$ 的数学原因；（4 分）
3. 写出单条请求 KV Cache 的显存占用公式，并解释"显存带宽瓶颈"在 Decode 阶段为何尤其突出。（2 分）

### 参考解答

**(1) 不使用 KV Cache（4 分）**

生成第 $n+1$ 个 token，需要重新计算前 $n+1$ 个位置的 $K,V$：

$$
K = X_{1:n+1}W_K,\qquad V = X_{1:n+1}W_V,\qquad X\in\mathbb{R}^{(n+1)\times d}.
$$

两个矩阵乘法的 FLOPs 各为 $2(n+1)\cdot d\cdot d = 2(n+1)d^2$，合计 $4(n+1)d^2$。注意力计算

$$
S = QK^\top\in\mathbb{R}^{(n+1)\times(n+1)},\qquad O=\mathrm{softmax}(S)V
$$

的 FLOPs 为 $2(n+1)^2 d + 2(n+1)^2 d = 4(n+1)^2 d$。因此单步总 FLOPs $\approx O(n^2 d + nd^2)$，对长序列 $n\gg d$ 时主导项为 $O(n^2 d)$。

**(2) 使用 KV Cache（4 分）**

只需计算第 $n+1$ 个位置的 $q_{n+1}=x_{n+1}W_Q$，FLOPs 为 $2d^2$；而 $K,V$ 已缓存，只需读取。注意力计算：

$$
s = q_{n+1}K^\top\in\mathbb{R}^{1\times n},\qquad o=\mathrm{softmax}(s)V\in\mathbb{R}^{1\times d}.
$$

FLOPs $= 2nd + 2nd = 4nd$，即 $O(nd)$。相比 (1) 中的 $O(n^2 d)$，**下降了 $n$ 倍**。这正是 KV Cache 的核心价值：把"对全部历史 token 重复计算 $K,V$"换成"只算当前 $q$"，把二次项降为一次项。

**(3) 显存公式与带宽瓶颈（2 分）**

单条请求 KV Cache 显存：

$$
M_{\text{KV}} = 2\,(K{+}V)\times L\times n\times h\times d_h\times \text{bytes\_per\_scalar}.
$$

Decode 阶段每步 FLOPs 仅 $O(nd)$，但需读取 $O(L\cdot n\cdot h\cdot d_h)$ 字节的 KV Cache，算术强度（FLOPs/Byte）约 $1/d_h\sim1/128$，远低于 GPU Roofline 转折点（如 A100 约 100 FLOPs/Byte），因此 Decode 是 **Memory-bound**，显存带宽成为瓶颈。

---

## 20. RoPE 数学推导（10 分）

RoPE 对位置 $m$ 的向量 $\mathbf{x}=[x_0,x_1,\ldots,x_{d-1}]^\top\in\mathbb{R}^d$（$d$ 为偶数）的变换可写为：对每一对 $(x_{2i},x_{2i+1})$，

$$
\begin{pmatrix}x'_{2i}\\ x'_{2i+1}\end{pmatrix}
=\begin{pmatrix}\cos(m\theta_i) & -\sin(m\theta_i)\\ \sin(m\theta_i) & \cos(m\theta_i)\end{pmatrix}
\begin{pmatrix}x_{2i}\\ x_{2i+1}\end{pmatrix},
\qquad \theta_i = 10000^{-2i/d},\ i=0,1,\ldots,\tfrac{d}{2}-1.
$$

1. 设 query 在位置 $m$，key 在位置 $n$，写出 $\langle R_m\mathbf{q}, R_n\mathbf{k}\rangle$ 的展开形式，并证明其仅依赖于相对位置 $m-n$；（5 分）
2. 解释 RoPE 相对于绝对位置编码在长度外推（Length Extrapolation）上的优势，并说明 NTK-aware scaling 修改 $\theta_i$ 的方式及其直觉。（5 分）

### 参考解答

**(1) 内积仅依赖相对位置（5 分）**

对每一对维度 $(2i, 2i+1)$，记 $q_i=(q_{2i},q_{2i+1})^\top$，$k_i$ 同理。则

$$
\langle R_m q, R_n k\rangle = \sum_{i=0}^{d/2-1} q_i^\top R_{m,i}^\top R_{n,i}\, k_i.
$$

注意到旋转矩阵的群性质（旋转角相减）：

$$
R_{m,i}^\top R_{n,i} = \begin{pmatrix}\cos((n-m)\theta_i) & -\sin((n-m)\theta_i)\\ \sin((n-m)\theta_i) & \cos((n-m)\theta_i)\end{pmatrix} = R_{n-m,i}.
$$

因此

$$
\langle R_m q, R_n k\rangle = \sum_{i} q_i^\top R_{n-m,i}\, k_i,
$$

只依赖 $m-n$（$n-m$ 与 $m-n$ 仅符号之差，$\cos$ 偶函数、$\sin$ 奇函数）。这表明 RoPE 把"绝对位置编码"转化为"相对位置编码"，无需在 attention 中显式注入位置偏置。

**(2) 长度外推优势与 NTK-aware scaling（5 分）**

绝对位置编码训练到 $L_{\text{train}}$ 后，超出该长度时模型从未见过该位置的编码，外推性能急剧下降。RoPE 的相对性意味着只要相对距离的分布在训练范围内，模型即可处理；但 $m\theta_i$ 在 $m>L_{\text{train}}$ 时仍超出训练时的 $\theta$ 周期，故直接外推也有损失。

NTK-aware scaling 修改频率基底（核心是按维度对旋转频率做不均匀缩放）：

$$
\theta'_i = \text{base}^{-2i/d}\cdot s^{-2i/d},\qquad s=\frac{L_{\text{new}}}{L_{\text{train}}}.
$$

直觉：高频分量（小 $i$）几乎不缩放，保持训练时的精细相对位置感知；低频分量（大 $i$）按 $s$ 缩放，使其周期被拉长到新长度 $L_{\text{new}}$。这等价于"在频率空间做插值"，比线性位置插值（PI）保留更多高频信息。

---

## 21. FlashAttention 原理（10 分）

标准 Self-Attention 在硬件实现中受限于 HBM 带宽：需要将 $S, P\in\mathbb{R}^{n\times n}$ 写回 HBM 再读取。FlashAttention 通过 Tiling 与 Recomputation 改写了这一过程。

1. 写出标准注意力中 $S=QK^\top$、$P=\mathrm{softmax}(S)$、$O=PV$ 的 HBM 读写次数与数据量；（3 分）
2. 详细描述 FlashAttention 的 Tiling 策略：如何将 $Q,K,V$ 分块加载到 SRAM，如何用 running statistic $(m,\ell)$ 增量计算 softmax，并写出更新公式；（5 分）
3. 解释 Recomputation 在反向传播中为何能"以算代存"，并据此说明 FlashAttention 反向 IO 复杂度仍保持 $O(N^2 d^2/M)$ 的原因。（2 分）

### 参考解答

**(1) 标准注意力的 HBM 访问（3 分）**

记 $Q,K,V\in\mathbb{R}^{n\times d}$，$S,P,O\in\mathbb{R}^{n\times n}$（此处指中间矩阵）。标准实现：

- 读 $Q,K$：$2nd$ 字节；写 $S$：$n^2$ 字节；
- 读 $S$ 计算 softmax：$n^2$ 字节；写 $P$：$n^2$ 字节；
- 读 $P,V$：$n^2+nd$ 字节；写 $O$：$nd$ 字节。

总 HBM 访问 $\approx O(n^2 + nd)$，且当 $n\gg d$ 时由 $n^2$ 项主导，远高于 $O(nd)$ 的算术下界。

**(2) Tiling 与 running softmax（5 分）**

设 SRAM 大小 $M$，取 block size $B_r=\Theta(M/d)$（行块）、$B_c=\Theta(M/d)$（列块）。将 $Q$ 按 $B_r$ 分块 $Q_1,\ldots,Q_{T_r}$；$K,V$ 按 $B_c$ 分块 $K_1,\ldots,K_{T_c}$。

对每个 $Q_i$ 块，依次载入 $K_j,V_j$ 到 SRAM，计算局部 $S_{ij}=Q_iK_j^\top$（在 SRAM 内完成 softmax），更新输出 $O_i$。关键在于 softmax 的分母需要全局 $\max$ 与 $\sum$，故采用 running statistic：

$$
\begin{aligned}
m_{ij}^{\text{new}} &= \max\!\big(m_i^{\text{old}},\ \mathrm{rowmax}(S_{ij})\big),\\
\ell_{ij}^{\text{new}} &= e^{\,m_i^{\text{old}}-m_{ij}^{\text{new}}}\,\ell_i^{\text{old}} + \mathrm{rowsum}\!\big(e^{\,S_{ij}-m_{ij}^{\text{new}}}\big),\\
\tilde O_{ij}^{\text{new}} &= e^{\,m_i^{\text{old}}-m_{ij}^{\text{new}}}\,\tilde O_i^{\text{old}} + e^{\,S_{ij}-m_{ij}^{\text{new}}}V_j.
\end{aligned}
$$

最终 $O_i=\tilde O_i/\ell_i$。所有 $S,P$ 中间值都**不写回 HBM**，只把 $O$ 写回。HBM 访问次数：$Q$ 每块被 $T_c$ 次访问，$K,V$ 每块被 $T_r$ 次访问，总 $\approx O(N^2 d^2/M)$。

**(3) Recomputation 与反向 IO（2 分）**

反向传播时，FlashAttention **不存储** $S,P$，而是在反向时重新分块计算 $S_{ij}=Q_iK_j^\top$。代价：额外 $O(N^2 d)$ FLOPs（相对前向的 $O(N^2 d)$ 增加一倍），但 HBM 访问仍为 $O(N^2 d^2/M)$，避免了存储 $N^2$ 大的中间矩阵。在 HBM 带宽受限的现代 GPU 上，这是"以算代存"的典型优化。

---

## 22. SmoothQuant 等价变换（10 分）

SmoothQuant 针对大模型激活值存在通道方向离群点（Channel-wise Outliers）导致量化困难的问题，提出了一种数学等价变换。设原线性层为 $\mathbf{Y}=(\mathbf{X}\mathbf{W})$，其中 $\mathbf{X}\in\mathbb{R}^{n\times d_{\text{in}}}$，$\mathbf{W}\in\mathbb{R}^{d_{\text{in}}\times d_{\text{out}}}$。

1. 写出 SmoothQuant 引入的对角缩放矩阵 $S=\mathrm{diag}(s_1,\ldots,s_{d_{\text{in}}})$，并推导等价变换 $\mathbf{Y}=(\mathbf{X}S)(S^{-1}\mathbf{W})$ 的正确性；（4 分）
2. 给出 $s_j$ 的取值公式（设激活值通道 $j$ 的最大绝对值为 $c_j$，权重列 $j$ 的最大绝对值为 $w_j$，迁移强度 $\alpha\in(0,1]$），并解释 $\alpha=0$ 与 $\alpha=1$ 的物理含义；（3 分）
3. 论述为什么该变换能将"难量化的激活值"转化为"易量化的激活值"，而权重侧仍能保持较高量化精度。（3 分）

### 参考解答

**(1) 等价性推导（4 分）**

设 $S=\mathrm{diag}(s_1,\ldots,s_{d_{\text{in}}})$ 为可逆对角矩阵。则

$$
\mathbf{X}\mathbf{W} = \mathbf{X}\,\underbrace{SS^{-1}}_{=I}\,\mathbf{W} = (\mathbf{X}S)(S^{-1}\mathbf{W}).
$$

令 $\hat{\mathbf{X}}=\mathbf{X}S$，$\hat{\mathbf{W}}=S^{-1}\mathbf{W}$，则 $\mathbf{Y}=\hat{\mathbf{X}}\hat{\mathbf{W}}$，运算结果在浮点误差范围内严格相等。

**(2) $s_j$ 的取值与 $\alpha$ 含义（3 分）**

设 $c_j=\max|\mathbf{X}_{:,j}|$（激活通道 $j$ 最大绝对值），$w_j=\max|\mathbf{W}_{j,:}|$（权重行 $j$ 最大绝对值）。SmoothQuant 取

$$
s_j = \frac{c_j^{\alpha}}{w_j^{1-\alpha}},\qquad \alpha\in[0,1].
$$

- $\alpha=0$：$s_j=1/w_j$，等价于只对权重做缩放，激活不变；
- $\alpha=1$：$s_j=c_j$，把激活的离群点完全迁移到权重侧，激活变得"平坦"。

实践中 $\alpha\approx0.5$（如 OPT-175B 用 0.5）能取得激活与权重精度之间的平衡。

**(3) 离群点迁移机理（3 分）**

变换后 $\hat{\mathbf{X}}_{:,j}=s_j\mathbf{X}_{:,j}$，方差变为 $s_j^2\cdot\mathrm{Var}(\mathbf{X}_{:,j})$。由于 $s_j\propto c_j^{\alpha}/w_j^{1-\alpha}$，离群通道（$c_j$ 大）被 $s_j$ 缩小（当 $\alpha<1$），从而压低离群点幅度；权重侧 $\hat{\mathbf{W}}_{j,:}=\mathbf{W}_{j,:}/s_j$ 被相应放大，但权重分布本就较平坦（无离群点），放大后仍落在量化可表示范围内。这种"把难度从激活转移到权重"的等价变换让两侧都能用 INT8 高精度量化，从而支持 W8A8 全量化推理。

---

## 23. Speculative Decoding 数学保证（10 分）

Speculative Decoding 通过一个小的"草稿模型" $q_\theta$ 一次性生成 $k$ 个候选 token $\tilde x_1,\ldots,\tilde x_k$，再由目标大模型 $p_\phi$ 并行验证。

1. 写出第 $i$ 个候选 token 的接受概率 $r_i$ 表达式（用 $p_\phi$ 与 $q_\theta$ 的概率表示），并写出当 $r_i<1$ 时被拒绝后的修正采样分布；（4 分）
2. **证明**：经过上述接受/拒绝过程后，最终输出的 token 严格服从 $p_\phi$ 的分布，即推导 $P(\text{output}=x)=p_\phi(x)$；（4 分）
3. 设草稿模型与目标模型每步延迟分别为 $t_d$、$t_v$（验证 $k$ 个 token 的延迟与单步相当），接受率 $\alpha$。推导加速比 $S(k)$ 的表达式，并讨论 $k$ 的最优选择原则。（2 分）

### 参考解答

**(1) 接受/拒绝规则（4 分）**

对第 $i$ 个候选 token $\tilde x_i$，设目标模型分布 $p=p_\phi(\cdot\mid x_{<i})$，草稿模型分布 $q=q_\theta(\cdot\mid x_{<i})$。接受概率

$$
r_i = \min\!\left(1,\ \frac{p(\tilde x_i)}{q(\tilde x_i)}\right).
$$

以概率 $r_i$ 接受 $\tilde x_i$；若拒绝，则按修正分布

$$
p_{\text{resample}}(x) = \frac{\max\!\big(0,\ p(x)-q(x)\big)}{\sum_{x'}\max\!\big(0,\ p(x')-q(x')\big)}
$$

重新采样一个 token，并停止本轮验证。

**(2) 输出分布等于 $p$ 的证明（4 分）**

只需证明 $P(\text{output}=x)=p(x)$。考虑单个位置：

$$
\begin{aligned}
P(\text{output}=x)
&= \underbrace{P(\text{accept } x)}_{\text{草稿提出 } x \text{ 且接受}} + \underbrace{P(\text{reject and resample } x)}_{\text{拒绝某 token 后采样到 } x}\\
&= q(x)\cdot\min\!\left(1,\frac{p(x)}{q(x)}\right) + \sum_{x'} q(x')\left(1-\min\!\left(1,\frac{p(x')}{q(x')}\right)\right)\cdot p_{\text{resample}}(x)\\
&= \min(q(x),p(x)) + \left[\sum_{x'}(q(x')-p(x'))^+\right]\cdot p_{\text{resample}}(x).
\end{aligned}
$$

注意到 $\sum_{x'}(q(x')-p(x'))^+ = \sum_{x'}(p(x')-q(x'))^+ =: Z$（因 $\sum q=\sum p=1$），且 $p_{\text{resample}}(x)=(p(x)-q(x))^+/Z$。代入：

$$
P(\text{output}=x) = \min(q(x),p(x)) + (p(x)-q(x))^+ = p(x).
$$

即证。该结论对任意分布 $p$（含 Top-p 截断后的分布）成立。

**(3) 加速比与 $k$ 的选择（2 分）**

单轮 Speculative Decoding 总延迟 $\approx t_d + t_v$（草稿 $k$ 步 + 验证 1 步）；期望产出 $\mathbb{E}[\text{tokens}]=\alpha(1-\alpha^k)/(1-\alpha)$。加速比

$$
S(k) = \frac{\mathbb{E}[\text{tokens}]\cdot t_v}{t_d + t_v} = \frac{\alpha(1-\alpha^k)}{1-\alpha}\cdot\frac{t_v}{t_d+t_v}.
$$

$k$ 选择原则：$k$ 增大 → 期望 token 增多但草稿延迟线性增加；最优 $k^*$ 满足 $\partial S/\partial k=0$，即 $\alpha^k(-\ln\alpha)(t_d+t_v)\approx t_v\cdot\alpha^k$（边际产出等于边际成本）。工程上常根据在线 Acceptance Rate 动态调整 $k\in\{2,3,4,8\}$。

---

## 24. 压轴题：系统级综合优化（10 分）

某 LLM 推理服务部署在单卡 A100-80GB 上，模型为 70B 参数量（fp16），同时承担在线对话（请求长度差异大，平均 2k tokens，峰值 32k tokens）与离线长文档摘要（128k tokens）两类负载。系统观察到：

- (a) 长 Prefill 请求会导致在线 Decode 请求的 P99 延迟毛刺；
- (b) 并发提升后 GPU SM 占用率仅 45%；
- (c) 128k 摘要任务因 OOM 频繁失败。

1. 分析现象 (a) 的根因，并说明 Chunked Prefill 是如何缓解该问题的（包括 chunk 大小选择、调度器与 Continuous Batching 的协同机制）；（3 分）
2. 分析现象 (b) 的根因，列出至少 3 项可能的优化方向，并说明每项为何能提升 SM 占用率；（3 分）
3. 针对现象 (c)，设计一套包含"PagedAttention + KV Cache Offloading + Prefix Caching"的混合方案，画出/描述数据流并量化预期收益（显存/吞吐）。要求给出量化计算过程。（4 分）

### 参考解答

**(1) Chunked Prefill 缓解延迟毛刺（3 分）**

**根因**：长 Prefill 请求（如 32k tokens）以单次大 batch 形式提交，GPU 需数十毫秒才能完成，期间 Decode 请求被阻塞在调度队列中，造成 P99 毛刺。这是典型的"长 Compute-bound 任务阻塞 Memory-bound 任务"问题。

**Chunked Prefill 方案**：将长度 $L$ 的 Prefill 切分为若干 chunk（如 512/1024 tokens），每步只处理一个 chunk，并将其与现有 Decode 请求同 batch 调度。具体协同：

- **Chunk 大小选择**：取使得单 chunk 计算时间 $\le$ Decode 步调度间隔（约 10–20 ms），通常 512–2048 tokens；
- **与 Continuous Batching 协同**：调度器每 iter 优先保证 Decode 请求的 KV Cache 命中，剩余预算分配给 Prefill chunk；新到达的短请求可插队；
- **KV Cache 衔接**：chunk 之间共享 KV Cache，每个 chunk 的输出 $K,V$ 累加到 PagedAttention 的 block table 中。

预期效果：P99 毛刺从"阻塞 30 ms+"降到"恒定 5–10 ms"，吞吐基本无损失。

**(2) SM 占用率低的优化方向（3 分）**

**根因**：Decode 阶段 batch 内每条请求只算 1 个 token，GEMM 退化为 GEMV，计算密度低；同时不同请求长度差异导致 padding 浪费。

**优化方向（至少 3 项）**：

- **提高并发（Max-Num-Seqs ↑）**：通过 PagedAttention 让更多请求共享同 batch，使 GEMV 变 GEMV-batch → GEMM，SM 利用率上升；
- **GQA / MQA**：减少 KV Cache 读取量，让单步 Decode 从纯 Memory-bound 逐渐向 Compute-bound 靠拢，SM 持续有任务；
- **Chunked Prefill 同 batch**：将 Compute-bound 的 Prefill chunk 与 Memory-bound 的 Decode 混合，平衡算术强度，SM 同时被两类任务填满；
- **CUDA Graph / 算子融合**：减少 kernel launch 开销，使 SM 不被空隙浪费；融合 RMSNorm+Residual、QKV projection、Rotary+Attention 等；
- **Prefix Caching**：复用 System Prompt 的 KV，减少冷启动的算子开销，让有效 batch 提高。

**(3) 长文本 OOM 的混合方案（4 分）**

**设计思路**：将"显存—内存—SSD"组织为三级存储，KV Cache 按热度在三级间流动。

**数据流**：

1. **PagedAttention（GPU 显存）**：只保留当前 Decode 窗口与高频请求的 KV，按 block（16 token）分页；
2. **KV Cache Offloading（CPU 内存）**：长上下文中"久未访问"的 block 通过 PCIe 异步 prefetch/evict 到 CPU 内存（FlexGen 思想）；
3. **NVMe SSD 兜底**：超长（>128k）任务的远端 block 落盘，CPU 内存作为缓存层；
4. **Prefix Caching**：System Prompt 与共享文档前缀级在所有请求间复用，避免重复计算与存储。

**量化收益估算**（70B 模型，$L=80$，$h=64$，$d_h=128$，fp16）：

$$
\text{单 token KV 显存} = 2\cdot 80\cdot 64\cdot 128\cdot 2\,\text{B} \approx 2.6\,\text{MB/token}.
$$

128k 任务总 KV $\approx 128000\times 2.6\,\text{MB} \approx 332\,\text{GB}$，远超 80 GB 单卡。

采用方案后：

- GPU 显存仅保留近 4k token：$\approx 10\,\text{GB}$；
- CPU 内存（256 GB）存放中段 100k token：$\approx 260\,\text{GB}$；
- 剩余 24k token 落 NVMe：$\approx 60\,\text{GB}$；
- 若 10 条并发请求共享同一 System Prompt（4k token），Prefix Caching 节省 $9\times 10\,\text{GB}=90\,\text{GB}$ 显存；
- 综合后单卡可承载 128k 任务并发数从 0 提升到约 5–10，吞吐量提升 5× 以上。

关键瓶颈在于 PCIe 带宽（A100 PCIe 4.0 $\approx 64\,\text{GB/s}$ 单向），需配合预取（lookahead）与异步流（CUDA stream）掩盖传输延迟，使 Decode 计算与 KV 拷贝重叠。

---

## 解答题考点地图

| 题号 | 主题 | 核心结论 |
|:----:|------|----------|
| 19 | KV Cache 必要性 | 把 $O(n^2d)$ 重算降为 $O(nd)$，Decode 为 Memory-bound |
| 20 | RoPE 数学 | 内积只依赖 $m-n$；NTK-aware 在频域插值外推 |
| 21 | FlashAttention | 不物化 $n\times n$，IO $O(N^2d^2/M)$，反向以算代存 |
| 22 | SmoothQuant | 对角等价变换把激活离群点迁移到权重，支持 W8A8 |
| 23 | 投机解码 | 拒绝采样严格保证输出服从 $p$；加速比含 $\alpha,k,t_d,t_v$ |
| 24 | 系统综合 | Chunked Prefill + 提并发 + 三级 KV 存储 + Prefix Caching |

---

上一部分 ← [第二部分：填空题](02-fill-blank.md) ｜ 返回 → [小册子首页](README.md)
