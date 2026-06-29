# 第二部分：填空题（6 题，每题 5 分，共 30 分）

> 填空题考"记忆 + 估算"。每题给出空格答案与推导思路。

---

## 13. $QK^\top$ 的时间与空间复杂度

> 设 Self-Attention 序列长度为 $n$，隐藏维度为 $d$，则前向计算 $QK^\top$ 的时间复杂度为 ____，空间复杂度（即注意力分数矩阵所需显存）为 ____。

**答案：** 时间 $O(n^2 d)$ ；空间 $O(n^2)$。

> $QK^\top$ 产生 $n\times n$ 的注意力分数矩阵，每个元素是 $d$ 维内积 → 时间 $O(n^2 d)$；
> 矩阵本身要驻留在显存里 → 空间 $O(n^2)$。这也是标准注意力长序列爆显存的根源（FlashAttention 正是要消掉这个 $n\times n$ 的物化）。

---

## 14. 单条请求的完整 KV Cache 显存

> 设模型层数 $L=32$，注意力头数 $h=32$，每头维度 $d_h=128$，采用 MHA 与 fp16 存储。对于一条长度 $n=4096$ 的请求，其完整 KV Cache 占用显存为 ____ 字节（用 $2^k$ 形式表示）。

**答案：** $2^{36}$ 字节 $= 64\,\text{GB}$。

$$
M_{\text{KV}} = 2\,(K{+}V)\cdot L\cdot n\cdot h\cdot d_h\cdot 2\,\text{B}
= 2\times 32\times 4096\times 32\times 128\times 2 = 2^{36}\ \text{字节} = 64\,\text{GB}.
$$

> 拆成 2 的幂：$2\times 2^5\times 2^{12}\times 2^5\times 2^7\times 2^1 = 2^{1+5+12+5+7+1}=2^{36}$。
> 这道题的"震撼点"在于：单条 4k 请求、单层 32 头的 MHA 就要 64 GB —— 这正是 GQA/MQA、PagedAttention、KV Offloading 存在的理由。

---

## 15. GQA 的共享比例与退化条件

> 在 GQA 中，若模型有 $h=40$ 个 Query 头，KV 头数 $h_{\text{KV}}=8$，则每个 KV 头被 ____ 个 Query 头共享；当 $h_{\text{KV}}=$ ____ 时，GQA 退化为 MQA。

**答案：** 每个 KV 头被 $h/h_{\text{KV}}=40/8=5$ 个 Query 头共享 ；当 $h_{\text{KV}}=1$ 时退化为 MQA。

> $h_{\text{KV}}=h$ 时是 MHA（每个 Query 头独享一组 KV），$h_{\text{KV}}=1$ 时是 MQA（所有 Query 头共享一组 KV），中间即 GQA。

---

## 16. Top-p（Nucleus）采样的核集定义

> 在 Top-p（Nucleus）采样中，设当前步 logits 经 softmax 后概率分布为 $\{(w_i, p_i)\}_{i=1}^{V}$，且 $p_i$ 已按降序排列。则核集 $V_p$ 定义为 ____；之后从该集合中按归一化概率 ____ 进行采样。

**答案：**

$$
V_p = \min\Big\{\, k \ \Big|\ \sum_{i=1}^{k} p_i \ge p \,\Big\}
\quad(\text{即累积概率首次达到 } p \text{ 的最小前缀集合});
\qquad
\frac{p_i}{\sum_{w_j\in V_p} p_j}.
$$

> 先按概率降序累加，取到累积概率刚好 $\ge p$ 的最小前缀作为候选集 $V_p$；再在 $V_p$ 内**重新归一化**后采样。Top-p 与 Top-k 的区别在于候选集大小随分布动态变化。

---

## 17. RoPE 的块对角旋转矩阵

> RoPE 对位置 $m$ 的 query/key 向量 $\mathbf{x}\in\mathbb{R}^{2d}$ 的旋转作用可以写成块对角矩阵 $R_m = $ ____，使得 $\langle R_m\mathbf{q}, R_n\mathbf{k}\rangle$ 仅依赖于相对位置 ____。

**答案：**

$$
R_m = \mathrm{diag}\!\left(
\begin{pmatrix}\cos m\theta_0 & -\sin m\theta_0\\ \sin m\theta_0 & \cos m\theta_0\end{pmatrix},
\ \ldots,\
\begin{pmatrix}\cos m\theta_{d/2-1} & -\sin m\theta_{d/2-1}\\ \sin m\theta_{d/2-1} & \cos m\theta_{d/2-1}\end{pmatrix}
\right);
\qquad m-n.
$$

> 把 $2d$ 维向量两两配对，每一对用一个 $2\times2$ 旋转子块，旋转角为 $m\theta_i$。两个旋转矩阵内积时旋转角相减，结果只依赖 $m-n$（详见解答题 20 的证明）。

---

## 18. Speculative Decoding 的期望接受数

> 在 Speculative Decoding 中，设草稿模型一次提议 $k$ 个 token，每个 token 的接受概率独立为 $\alpha$，则期望接受的 token 数为 ____；若目标是在每轮解码中稳定得到 2 个有效 token，则需要 $\alpha\ge$ ____（取 $k=4$，结果保留两位小数）。

**答案：**

$$
\mathbb{E}[\text{接受数}] = \sum_{i=1}^{k}\alpha^i = \frac{\alpha(1-\alpha^k)}{1-\alpha}
\quad(\text{独立近似下约 } k\alpha);
\qquad \boxed{\alpha \ge 0.54}.
$$

> 第 $i$ 个 token 被接受要求前 $i$ 个都被接受，概率 $\alpha^i$，求和得几何级数 $\dfrac{\alpha(1-\alpha^k)}{1-\alpha}$。
> 粗略地用 $2\approx k\alpha=4\alpha$ 得 $\alpha\approx0.50$；按几何级数精确解 $\dfrac{\alpha(1-\alpha^4)}{1-\alpha}\ge 2$，得 $\alpha\gtrsim 0.54$，故取 $\alpha\ge 0.54$。

---

## 填空题速查表

| 题号 | 答案要点 |
|:----:|----------|
| 13 | 时间 $O(n^2d)$，空间 $O(n^2)$ |
| 14 | $2^{36}$ 字节 = 64 GB |
| 15 | 共享 5 个；$h_{\text{KV}}=1$ 退化 MQA |
| 16 | $V_p=\min\{k\mid\sum p_i\ge p\}$，组内归一化 $p_i/\sum_{V_p}p_j$ |
| 17 | 块对角旋转矩阵；依赖 $m-n$ |
| 18 | $\frac{\alpha(1-\alpha^k)}{1-\alpha}$；$\alpha\ge 0.54$ |

---

上一部分 ← [第一部分：选择题](01-choice.md) ｜ 下一部分 → [第三部分：解答题](03-essay.md)
