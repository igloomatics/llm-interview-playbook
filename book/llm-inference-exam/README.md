# 《大模型推理与部署·期末试卷精解》

> 一本把"大模型推理与部署"核心考点一次讲透的题解小册子。
> 12 道选择 + 6 道填空 + 6 道解答，**每题都把题目、答案与解析放在一起**，
> 覆盖 Attention 复杂度、KV Cache、MHA/MQA/GQA、RoPE、Prefill/Decode、PagedAttention、
> Continuous Batching、量化（GPTQ/AWQ/SmoothQuant）、Speculative Decoding、FlashAttention、
> TP/PP/SP 并行与系统级综合优化。

满分 150 分，考试时间 150 分钟。本册整理自《大模型推理与部署期末试卷》及其参考答案与解析。

---

## 为什么做这本小册子

这套试卷把"大模型推理与部署"这门课最值得考的点几乎都覆盖了：

- **理论**：Self-Attention 复杂度、softmax 在线计算、拒绝采样的分布等价性证明；
- **系统**：Memory-bound vs Compute-bound、显存带宽 Roofline、KV Cache 三级存储；
- **算法**：RoPE 相对位置 / 长度外推、SmoothQuant 难度迁移、Speculative Decoding 加速比；
- **工程**：Chunked Prefill、Continuous Batching、PagedAttention、KV Offloading、Prefix Caching。

刷题时如果只看"选 B 还是 C"，知识是散的。本册把**每道题对应的原理与陷阱**补全，
让你从一道题反推回一整块知识，把试卷变成一份"推理部署 checklist"。

---

## 符号约定

试卷与本册统一使用以下记号（如无特殊说明）：

| 符号 | 含义 |
|------|------|
| $d$ | 自注意力 / 隐藏维度 |
| $n$ 或 $L$ | 序列长度 |
| $h$ | 注意力头数 |
| $d_h = d/h$ | 每头维度 |
| $B$ | 批大小（batch size） |
| $V$ | 词表大小 |
| — | KV Cache 中每个标量为 fp16（2 字节） |

---

## 目录

- [第一部分：选择题（12 题，60 分）](01-choice.md)
  —— Attention 复杂度、KV Cache、MHA/MQA/GQA、RoPE、Prefill/Decode、PagedAttention、Batching、量化、投机解码、FlashAttention、并行
- [第二部分：填空题（6 题，30 分）](02-fill-blank.md)
  —— 复杂度、KV Cache 显存估算、GQA 退化、Top-p 核采样、RoPE 块对角、投机解码期望接受数
- [第三部分：解答题（6 题，60 分）](03-essay.md)
  —— KV Cache 必要性推导、RoPE 数学推导、FlashAttention 原理、SmoothQuant 等价变换、投机解码分布证明、系统级综合优化（压轴）

---

## 使用建议

| 你是谁 | 推荐用法 |
|--------|----------|
| 期末备考 | 先盖住答案做一遍，再对照解析查漏 |
| 面试突击 | 直接读解析，重点记"陷阱选项为什么错" |
| 系统 / 推理工程师 | 精读第三部分 19、21、24，把公式与显存估算手推一遍 |
| 想建立体系 | 配合本仓库刷题站与 [《MoE 完全指南》](../moe/README.md) 一起读 |

> 选择题考"判断"，填空题考"记忆与估算"，解答题考"推导与设计"。三类题都吃透，才算真懂推理部署。
