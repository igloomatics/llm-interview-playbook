const questionsData = [
    {
        "id": 9001,
        "type": "简介",
        "topic": "PG(策略梯度)",
        "difficulty": "简介",
        "question": "策略梯度(Policy Gradient)方法概述",
        "explanation": "## 策略梯度(Policy Gradient)方法\n\n**发明年份**：1992年\n**发明人**：Ronald J. Williams\n**论文**：Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning\n\n### 解决的问题\n\n传统值函数方法(如Q-learning)存在以下限制：\n- 只能处理离散动作空间\n- 难以学习随机策略\n- 探索效率低\n\n策略梯度方法**直接优化策略参数**，可以：\n- ✅ 处理连续动作空间\n- ✅ 学习随机策略\n- ✅ 更好的收敛性\n\n### 核心数学公式\n\n**策略梯度定理**：\n$$\\nabla_\\theta J(\\theta) = E_{\\tau \\sim \\pi_\\theta}\\left[\\sum_{t=0}^T \\nabla_\\theta \\log \\pi_\\theta(a_t|s_t) G_t\\right]$$\n\n其中：\n- $\\theta$ 是策略参数\n- $\\pi_\\theta(a|s)$ 是策略函数\n- $G_t$ 是从时间t开始的回报\n\n### 主要变体\n\n**1. REINFORCE (1992)**\n- 最基础的策略梯度算法\n- 使用蒙特卡洛回报估计\n- 更新公式：$\\theta \\leftarrow \\theta + \\alpha \\nabla_\\theta \\log \\pi_\\theta(a_t|s_t) G_t$\n\n**2. Actor-Critic (1999)**\n- 结合值函数和策略梯度\n- 用Critic估计优势函数减少方差\n- $A(s,a) = Q(s,a) - V(s)$\n\n**3. Natural Policy Gradient (2002)**\n- 使用Fisher信息矩阵\n- 在策略空间中进行梯度更新\n- 更稳定的训练过程"
    },
    {
        "id": 9002,
        "type": "简介",
        "topic": "策略优化",
        "difficulty": "简介",
        "question": "策略优化方法发展历程",
        "explanation": "## 策略优化方法发展\n\n策略优化是强化学习的核心任务，按时间顺序介绍三个重要算法：\n\n---\n\n### TRPO (2015年)\n\n**Trust Region Policy Optimization**\n\n**作者**：John Schulman等 (UC Berkeley)\n\n**核心思想**：通过信赖域约束保证策略单调改进\n\n**数学表达**：\n$$\\max_\\theta E[A(s,a)] \\quad \\text{s.t.} \\quad KL(\\pi_{old} || \\pi_\\theta) \\leq \\delta$$\n\n**特点**：\n- ✅ 理论保证单调改进\n- ✅ 训练稳定\n- ❌ 计算复杂(二阶优化)\n\n---\n\n### PPO (2017年)\n\n**Proximal Policy Optimization**\n\n**作者**：John Schulman等 (OpenAI)\n\n**核心思想**：用clipping机制简化TRPO\n\n**数学表达**：\n$$L^{CLIP}(\\theta) = E\\left[\\min(r_t(\\theta)A_t, \\text{clip}(r_t(\\theta), 1-\\epsilon, 1+\\epsilon)A_t)\\right]$$\n\n其中 $r_t(\\theta) = \\frac{\\pi_\\theta(a_t|s_t)}{\\pi_{old}(a_t|s_t)}$，$\\epsilon=0.2$\n\n**特点**：\n- ✅ 简单易实现\n- ✅ 效果接近TRPO\n- ✅ 超参数鲁棒\n- 🎯 ChatGPT使用PPO训练\n\n---\n\n### GRPO (2024年)\n\n**Group Relative Policy Optimization**\n\n**应用**：DeepSeek R1等大语言模型\n\n**核心思想**：无需Critic网络，使用群组相对奖励\n\n**数学表达**：\n对同一prompt采样N个响应，计算：\n$$A_i^{group} = \\frac{r_i - \\bar{r}}{\\sigma_r}$$\n\n**特点**：\n- ✅ 无需Critic(省50%参数)\n- ✅ 特别适合LLM\n- ✅ 训练简单\n\n---\n\n### 对比总结\n\n| 算法 | 年份 | 复杂度 | 适用场景 |\n|------|------|--------|----------|\n| TRPO | 2015 | 高 | 通用RL |\n| PPO | 2017 | 中 | 通用RL(主流) |\n| GRPO | 2024 | 低 | LLM对齐 |"
    },
    {
        "id": 9003,
        "type": "简介",
        "topic": "人类对齐",
        "difficulty": "简介",
        "question": "人类对齐技术概述",
        "explanation": "## 人类对齐(Human Alignment)\n\n让AI系统行为符合人类价值观和偏好的技术。\n\n---\n\n### RLHF - 人类反馈强化学习\n\n**Reinforcement Learning from Human Feedback**\n\n**三阶段流程**：\n\n**1. 监督微调(SFT)**\n- 在高质量示例上训练\n- 建立基本能力\n\n**2. 奖励建模(RM)**\n- 训练奖励模型学习人类偏好\n- 输入：(prompt, response_好, response_差)\n- 输出：奖励分数\n\n**3. PPO优化**\n- 使用奖励模型优化策略\n- 添加KL散度约束防止偏离\n\n**应用**：ChatGPT、Claude、GPT-4\n\n---\n\n### DPO - 直接偏好优化\n\n**Direct Preference Optimization (2023)**\n\n**核心思想**：跳过奖励模型，直接优化偏好\n\n**损失函数**：\n$$L_{DPO} = -E\\left[\\log \\sigma\\left(\\beta \\log \\frac{\\pi_\\theta(y_w|x)}{\\pi_{ref}(y_w|x)} - \\beta \\log \\frac{\\pi_\\theta(y_l|x)}{\\pi_{ref}(y_l|x)}\\right)\\right]$$\n\n**优势**：\n- ✅ 简化流程(SFT→DPO)\n- ✅ 训练稳定\n- ✅ 效果接近RLHF\n\n**应用**：Llama 3、Mistral\n\n---\n\n### RLVR - 可验证奖励强化学习\n\n**Reinforcement Learning from Verifiable Rewards (2024)**\n\n**核心思想**：使用可自动验证的奖励\n\n**适用场景**：\n- ✅ 数学推理(可验证正确性)\n- ✅ 代码生成(可运行测试)\n- ✅ 格式遵循(可检查结构)\n- ❌ 创意写作(主观评判)\n- ❌ 开放对话(无标准答案)\n\n**应用**：DeepSeek R1\n- GSM8K: 58%→79%\n- MATH: 28%→51%\n\n---\n\n### 技术对比\n\n| 方法 | 复杂度 | 数据需求 | 适用场景 |\n|------|--------|----------|----------|\n| RLHF | 高(3阶段) | 人类偏好 | 通用对话 |\n| DPO | 中(2阶段) | 人类偏好 | 通用对话 |\n| RLVR | 低 | 可验证任务 | 数学/代码 |"
    },
    {
        "id": 1,
        "type": "选择",
        "topic": "Transformer入门",
        "difficulty": "easy",
        "question": "Transformer模型最初是为哪个任务设计的？",
        "options": [
            "A. 图像分类",
            "B. 机器翻译",
            "C. 语音识别",
            "D. 目标检测"
        ],
        "correct": 1,
        "explanation": "Transformer最初在论文《Attention is All You Need》(2017)中提出，是为了解决机器翻译任务。它完全抛弃了RNN和CNN，仅使用注意力机制，在WMT 2014英德和英法翻译任务上取得了SOTA性能。"
    },
    {
        "id": 2,
        "type": "选择",
        "topic": "Transformer入门",
        "difficulty": "easy",
        "question": "Self-Attention机制的核心优势是什么？",
        "options": [
            "A. 减少模型参数",
            "B. 可以并行计算，捕捉长距离依赖",
            "C. 降低计算复杂度",
            "D. 避免梯度消失"
        ],
        "correct": 1,
        "explanation": "Self-Attention的核心优势是：1) 可以并行计算所有位置的关系，不像RNN需要顺序处理；2) 任意两个位置之间都可以直接交互，路径长度为O(1)，轻松捕捉长距离依赖。这使得Transformer训练更快，效果更好。"
    },
    {
        "id": 3,
        "type": "选择",
        "topic": "Transformer入门",
        "difficulty": "easy",
        "question": "Transformer的Encoder和Decoder各由几个相同的层堆叠而成？",
        "options": [
            "A. 4层",
            "B. 6层",
            "C. 8层",
            "D. 12层"
        ],
        "correct": 1,
        "explanation": "原始Transformer论文(Attention is All You Need)中，Encoder和Decoder都是6层。这个数字是一个超参数，BERT-base使用12层，BERT-large使用24层，GPT-3使用96层。层数越多，模型容量越大，但计算成本也越高。"
    },
    {
        "id": 4,
        "type": "选择",
        "topic": "Transformer入门",
        "difficulty": "easy",
        "question": "为什么Transformer需要位置编码(Positional Encoding)？",
        "options": [
            "A. 增加模型容量",
            "B. Self-Attention本身不包含位置信息",
            "C. 防止过拟合",
            "D. 加速训练"
        ],
        "correct": 1,
        "explanation": "Self-Attention计算时对输入顺序是不敏感的（置换不变性），即[A,B,C]和[C,B,A]会得到相同的结果。但序列的顺序信息非常重要（如\"猫吃鱼\"和\"鱼吃猫\"意思完全不同），因此需要通过位置编码将位置信息注入到模型中。"
    },
    {
        "id": 5,
        "type": "选择",
        "topic": "Transformer入门",
        "difficulty": "easy",
        "question": "Multi-Head Attention中，原始论文使用了多少个attention头？",
        "options": [
            "A. 4个",
            "B. 8个",
            "C. 16个",
            "D. 32个"
        ],
        "correct": 1,
        "explanation": "原始Transformer使用8个attention头。多头机制将d_model维度的特征分成h个头，每个头的维度是d_k=d_model/h。多个头可以学习不同的表示子空间，捕捉不同类型的依赖关系，类似于CNN中的多个卷积核。"
    },
    {
        "id": 6,
        "type": "选择",
        "topic": "Transformer入门",
        "difficulty": "easy",
        "question": "Scaled Dot-Product Attention中，为什么要除以√d_k进行缩放？",
        "options": [
            "A. 加快计算速度",
            "B. 防止点积值过大导致softmax梯度消失",
            "C. 减少内存占用",
            "D. 增加模型非线性"
        ],
        "correct": 1,
        "explanation": "当d_k较大时，Q和K的点积值会变得很大，导致softmax函数进入饱和区，梯度变得非常小（梯度消失）。除以√d_k可以将方差控制在1左右，使得softmax的输入保持在合理范围内，梯度更健康，训练更稳定。"
    },
    {
        "id": 7,
        "type": "选择",
        "topic": "Transformer入门",
        "difficulty": "easy",
        "question": "Feed-Forward Network (FFN)的隐藏层维度通常是输入维度的多少倍？",
        "options": [
            "A. 1倍",
            "B. 2倍",
            "C. 4倍",
            "D. 8倍"
        ],
        "correct": 2,
        "explanation": "FFN的隐藏层维度通常是d_model的4倍。例如d_model=512时，FFN的隐藏层是2048。这个\"瓶颈-扩展-瓶颈\"的结构提供了更大的表示空间，使模型能学习更复杂的变换。FFN的参数量通常占Transformer总参数的2/3左右。"
    },
    {
        "id": 8,
        "type": "选择",
        "topic": "Transformer入门",
        "difficulty": "easy",
        "question": "Decoder中的Masked Self-Attention的作用是什么？",
        "options": [
            "A. 过滤无关信息",
            "B. 防止看到未来的信息，确保自回归生成",
            "C. 减少计算量",
            "D. 增强模型泛化能力"
        ],
        "correct": 1,
        "explanation": "Decoder使用Masked Self-Attention确保在预测位置i时，只能看到位置i及之前的信息，不能看到未来（位置i+1之后）的信息。这对于自回归生成至关重要，否则模型在训练时就能\"作弊\"看到答案，测试时无法正确生成。"
    },
    {
        "id": 9,
        "type": "选择",
        "topic": "Transformer入门",
        "difficulty": "easy",
        "question": "BERT和GPT最主要的架构区别是什么？",
        "options": [
            "A. BERT使用CNN，GPT使用RNN",
            "B. BERT使用Encoder，GPT使用Decoder",
            "C. BERT是判别式模型，GPT是生成式模型",
            "D. BERT是单向的，GPT是双向的"
        ],
        "correct": 1,
        "explanation": "BERT使用Transformer的Encoder部分，可以双向看到上下文，适合理解任务（分类、问答等）。GPT使用Decoder部分，只能看到之前的token，适合生成任务。BERT通过MLM进行预训练，GPT通过自回归语言模型进行预训练。选项C也对但不是架构区别。"
    },
    {
        "id": 10,
        "type": "选择",
        "topic": "Transformer入门",
        "difficulty": "easy",
        "question": "在Transformer中，残差连接(Residual Connection)的主要作用是什么？",
        "options": [
            "A. 增加模型深度",
            "B. 缓解梯度消失，使深层网络更容易训练",
            "C. 减少参数量",
            "D. 提高推理速度"
        ],
        "correct": 1,
        "explanation": "残差连接通过x + Sublayer(x)的形式，为梯度提供了一条直接的反向传播路径。这使得即使网络很深（如BERT的24层），梯度也能有效地流回浅层，避免梯度消失问题。残差连接是训练深层Transformer的关键技术。"
    },
    {
        "id": 11,
        "type": "选择",
        "topic": "Transformer入门",
        "difficulty": "easy",
        "question": "Dropout在Transformer中的主要作用是什么？",
        "options": [
            "A. 加速训练",
            "B. 防止过拟合，提高模型泛化能力",
            "C. 减少内存占用",
            "D. 提高模型精度"
        ],
        "correct": 1,
        "explanation": "Dropout通过在训练时随机丢弃一部分神经元（将其输出置为0），迫使网络不能过度依赖某些特定的神经元，从而提高模型的泛化能力，防止过拟合。在Transformer中，Dropout通常应用在：1) 注意力权重上（对softmax后的权重进行dropout）；2) 残差连接之前；3) FFN的激活函数之后。典型的dropout率为0.1。"
    },
    {
        "id": 12,
        "type": "选择",
        "topic": "Transformer入门",
        "difficulty": "easy",
        "question": "Dropout是如何操作的？",
        "options": [
            "A. 随机删除一些神经元",
            "B. 训练时以概率p将神经元输出置为0，并缩放剩余值；测试时不使用dropout",
            "C. 永久删除一些参数",
            "D. 随机改变权重的值"
        ],
        "correct": 1,
        "explanation": "Dropout的具体操作：\n\n**训练时**：\n```python\n# 假设dropout_rate=0.1\nmask = torch.rand(x.shape) > 0.1  # 90%概率保留\nx = x * mask / (1 - 0.1)  # 乘以mask并缩放\n```\n以概率p丢弃神经元（置0），保留的神经元输出需要除以(1-p)进行缩放，保证期望值不变。\n\n**测试时**：\n不使用dropout，所有神经元都参与计算，使用完整网络进行推理。\n\n**为什么要缩放**：\n训练时只有(1-p)的神经元活跃，为了保持期望值一致，需要将输出放大1/(1-p)倍。这样训练和测试时的期望输出保持一致。"
    },
    {
        "id": 13,
        "type": "选择",
        "topic": "Transformer入门",
        "difficulty": "easy",
        "question": "超参数和参数的主要区别是什么？",
        "options": [
            "A. 超参数需要手动设置，参数通过训练学习得到",
            "B. 超参数是可学习的，参数是固定的",
            "C. 它们没有区别",
            "D. 超参数比参数更重要"
        ],
        "correct": 0,
        "explanation": "**参数（Parameters）**：\n• 通过训练自动学习得到\n• 例如：权重矩阵W、偏置b\n• 使用梯度下降优化\n• 模型的核心组成部分\n\n**超参数（Hyperparameters）**：\n• 训练前人工设定\n• 不通过梯度下降学习\n• 需要手动调优或使用超参数搜索\n• 控制模型结构和训练过程\n\n**类比**：\n参数就像学生在学习中获得的知识，超参数就像学习方法和环境（学习时间、学习速率等）。"
    },
    {
        "id": 14,
        "type": "选择",
        "topic": "Transformer入门",
        "difficulty": "easy",
        "question": "Transformer中的超参数包括以下哪些？",
        "options": [
            "A. 学习率、层数、注意力头数、d_model",
            "B. W_Q、W_K、W_V矩阵",
            "C. 词嵌入向量",
            "D. 注意力权重"
        ],
        "correct": 0,
        "explanation": "**Transformer的超参数**（需要手动设置）：\n• **学习率**：控制参数更新步长\n• **层数**：Encoder/Decoder的层数（如6层）\n• **注意力头数**：Multi-Head Attention的头数（如8）\n• **d_model**：模型维度（如512）\n• **d_ff**：FFN的隐藏层维度（如2048）\n• **dropout率**：防止过拟合（如0.1）\n• **batch size**：每批训练样本数\n• **warmup steps**：学习率预热步数\n• **max_length**：最大序列长度\n\n**Transformer的参数**（通过训练学习）：\n• **W_Q, W_K, W_V, W_O**：注意力机制的投影矩阵\n• **FFN的权重和偏置**\n• **词嵌入矩阵**\n• **位置编码**（如果是可学习的）\n• **LayerNorm的缩放和偏移参数**\n\n选项B、C、D都是可学习的参数，不是超参数。"
    },
    {
        "id": 15,
        "type": "选择",
        "topic": "Transformer入门",
        "difficulty": "easy",
        "question": "Scaled Dot-Product Attention的完整计算公式是什么？",
        "options": [
            "A. Attention(Q,K,V) = softmax(QK^T)V",
            "B. Attention(Q,K,V) = softmax(QK^T / √d_k)V",
            "C. Attention(Q,K,V) = QK^TV / √d_k",
            "D. Attention(Q,K,V) = softmax(Q+K)V"
        ],
        "correct": 1,
        "explanation": "**Scaled Dot-Product Attention完整公式**：\n\n```\nAttention(Q, K, V) = softmax(QK^T / √d_k) V\n```\n\n**公式详解**：\n\n**步骤1**：计算注意力分数\n```\nscores = QK^T\n```\n• Q的形状：(batch, seq_len, d_k)\n• K^T的形状：(batch, d_k, seq_len)\n• scores形状：(batch, seq_len, seq_len)\n\n**步骤2**：缩放\n```\nscaled_scores = scores / √d_k\n```\n• 防止点积过大导致梯度消失\n• d_k是K的维度\n\n**步骤3**：Softmax归一化\n```\nattn_weights = softmax(scaled_scores)\n```\n• 转换为概率分布，每行和为1\n• 表示每个query对各个key的注意力分配\n\n**步骤4**：加权求和\n```\noutput = attn_weights × V\n```\n• 用注意力权重对Value进行加权\n• 得到最终的注意力输出\n\n**为什么除以√d_k**：\n当d_k很大时，点积的方差会变大，导致softmax进入饱和区，梯度接近0。除以√d_k可以控制方差在1左右，保持训练稳定。"
    },
    {
        "id": 307,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "medium",
        "question": "Transformer的时间复杂度和空间复杂度分别是多少？（序列长度n，模型维度d）",
        "options": [
            "A. 时间O(n²d)，空间O(nd)",
            "B. 时间O(n²d)，空间O(n²)",
            "C. 时间O(nd²)，空间O(n²)",
            "D. 时间O(n³)，空间O(nd)"
        ],
        "correct": 1,
        "explanation": "**Transformer复杂度分析**：\n\n**时间复杂度O(n²d)**：\n• Self-Attention需要计算n×n的注意力矩阵\n• 每个元素需要d维的点积计算\n• 总计算量：n² × d\n\n**空间复杂度O(n²)**：\n• 注意力权重矩阵：n×n\n• 这是主要的内存瓶颈\n• 限制了处理长序列的能力\n\n**对比RNN**：\n• RNN时间：O(nd²)（顺序计算n步，每步d²）\n• RNN空间：O(d)（只需保存隐状态）\n• Transformer用空间换时间，实现并行\n\n**长序列问题**：\n• n=512时，注意力矩阵：512×512=256K\n• n=2048时，注意力矩阵：2048×2048=4M\n• 这就是为什么需要Sparse Attention、Linformer等优化"
    },
    {
        "id": 308,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "medium",
        "question": "为什么Transformer使用Layer Normalization而不是Batch Normalization？",
        "options": [
            "A. Layer Norm计算更快",
            "B. Layer Norm对batch size不敏感，适合NLP的可变长度序列",
            "C. Layer Norm参数更少",
            "D. Batch Norm在Transformer中效果更好"
        ],
        "correct": 1,
        "explanation": "**Layer Norm vs Batch Norm**：\n\n**Batch Norm的问题**：\n1. **依赖batch统计**：需要足够大的batch size\n2. **序列长度不一致**：NLP中序列长度差异大，padding会影响统计\n3. **推理时不稳定**：需要保存训练时的统计量\n\n**Layer Norm的优势**：\n1. **独立于batch**：在特征维度上归一化，每个样本独立\n2. **适合序列**：不受序列长度影响\n3. **训练=推理**：不需要额外统计量\n4. **稳定性好**：对batch size不敏感\n\n**数学上**：\n• Batch Norm：E[x]和Var[x]在batch维度计算\n• Layer Norm：E[x]和Var[x]在特征维度计算\n\n**位置**：\n• Post-LN：x = LN(x + Sublayer(x))\n• Pre-LN：x = x + Sublayer(LN(x))（更稳定）\n\n现代大模型（GPT、BERT）都用Layer Norm。"
    },
    {
        "id": 309,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "medium",
        "question": "Transformer训练时的学习率策略通常使用warmup，原因是什么？",
        "options": [
            "A. 防止一开始学习率过大导致梯度爆炸",
            "B. 加速收敛",
            "C. 减少过拟合",
            "D. 提高最终精度"
        ],
        "correct": 0,
        "explanation": "**Warmup策略**：\n\n**为什么需要warmup**：\n1. **参数初始化随机**：刚开始时，参数方差较大\n2. **Adam优化器**：依赖二阶矩估计，刚开始不准确\n3. **梯度不稳定**：大学习率会导致训练发散\n4. **LayerNorm影响**：初期统计量不稳定\n\n**Warmup过程**：\n```\nlr = d_model^(-0.5) * min(step^(-0.5), step * warmup_steps^(-1.5))\n```\n\n**典型设置**：\n• warmup_steps = 4000（原始论文）\n• 线性增长到峰值，然后平方根衰减\n\n**效果**：\n• 前期小学习率：稳定训练\n• 后期大学习率：快速收敛\n• 最后衰减：精细优化\n\n**不用warmup的后果**：\n• 训练初期loss震荡\n• 可能无法收敛\n• 最终效果差\n\n现代几乎所有Transformer都使用warmup（BERT、GPT等）。"
    },
    {
        "id": 310,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "medium",
        "question": "关于Transformer的位置编码，以下哪种说法是错误的？",
        "options": [
            "A. 可以使用可学习的位置编码代替固定的sin/cos编码",
            "B. 位置编码使得模型能够利用序列的顺序信息",
            "C. sin/cos位置编码可以外推到训练时未见过的序列长度",
            "D. 位置编码必须和token embedding相乘"
        ],
        "correct": 3,
        "explanation": "**选项D是错误的**：位置编码是**相加**而非相乘！\n\n**位置编码详解**：\n\n**1. 固定式（sin/cos）**：\n```python\nPE(pos, 2i) = sin(pos / 10000^(2i/d_model))\nPE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))\n```\n• 优点：可外推到更长序列\n• 缺点：不能学习任务特定的位置模式\n\n**2. 可学习式**：\n• BERT使用：nn.Embedding(max_len, d_model)\n• 优点：可学习最优位置表示\n• 缺点：无法外推到>max_len的序列\n\n**3. 相对位置编码**：\n• Transformer-XL、T5使用\n• 编码相对距离而非绝对位置\n• 泛化性更好\n\n**4. RoPE (Rotary Position Embedding)**：\n• 旋转位置编码，用于GPT-3等\n• 通过旋转矩阵注入位置信息\n• 效果更好，外推能力强\n\n**关键**：位置编码是**加**到token embedding上，公式：\n```\noutput = token_emb + pos_emb\n```\n而不是相乘！"
    },
    {
        "id": 311,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "medium",
        "question": "Flash Attention的核心优化思想是什么？",
        "options": [
            "A. 减少attention head的数量",
            "B. 使用稀疏attention矩阵",
            "C. 通过分块计算和kernel fusion减少HBM访问",
            "D. 用线性attention替代softmax"
        ],
        "correct": 2,
        "explanation": "**Flash Attention核心思想**：\n\n**问题**：标准attention的瓶颈在于**内存访问**而非计算\n• GPU的HBM（高带宽内存）访问很慢\n• 注意力矩阵n×n需要频繁读写HBM\n\n**Flash Attention优化**：\n\n**1. Tiling（分块）**：\n• 将Q、K、V分成小块\n• 每块可以放入SRAM（快速内存）\n• 避免整个矩阵的HBM读写\n\n**2. Kernel Fusion**：\n• 将多个操作融合到一个CUDA kernel\n• Softmax、dropout、matmul融合\n• 减少中间结果的HBM访问\n\n**3. Recomputation**：\n• 反向传播时重新计算attention\n• 而不是保存整个n×n矩阵\n• 用计算换内存\n\n**效果**：\n• 2-4倍训练加速\n• 10-20倍内存减少\n• 支持更长序列（如16K tokens）\n\n**对比其他方法**：\n• Sparse Attention（选项B）：改变计算模式\n• Linear Attention（选项D）：改变attention机制\n• Flash Attention：保持原始attention，只优化实现\n\n被GPT-4、LLaMA等大模型广泛采用。"
    },
    {
        "id": 16,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "medium",
        "question": "Transformer的Decoder在训练和推理时有什么重要区别？",
        "options": [
            "A. 训练时使用teacher forcing，推理时自回归生成",
            "B. 训练时使用梯度下降，推理时使用贪心搜索",
            "C. 训练时需要mask，推理时不需要",
            "D. 没有区别"
        ],
        "correct": 0,
        "explanation": "**训练 vs 推理的关键区别**：\n\n**训练时（Teacher Forcing）**：\n• 输入：完整的目标序列（ground truth）\n• 过程：一次性计算所有位置的loss\n• Mask：使用causal mask防止看到未来\n• 并行：所有位置并行计算\n• 速度：快，利用GPU并行\n\n**示例**：\n```\n输入：[BOS] I love you\n目标：I love you [EOS]\nMask：下三角矩阵，确保t时刻只看到≤t的token\n```\n\n**推理时（Autoregressive）**：\n• 输入：逐步生成，从[BOS]开始\n• 过程：生成一个token，加入序列，继续生成\n• Mask：自然causal（只能看到已生成的）\n• 顺序：必须顺序生成，无法并行\n• 速度：慢，n步生成n个token\n\n**推理过程**：\n```\nStep 1: [BOS] → predict \"I\"\nStep 2: [BOS] I → predict \"love\"\nStep 3: [BOS] I love → predict \"you\"\nStep 4: [BOS] I love you → predict [EOS]\n```\n\n**Teacher Forcing的优势**：\n• 训练快：并行计算\n• 稳定：不累积误差\n\n**Exposure Bias问题**：\n• 训练时总是看到正确的历史\n• 推理时可能生成错误，误差累积\n• 解决：Scheduled Sampling等技术"
    },
    {
        "id": 17,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "medium",
        "question": "为什么Transformer的FFN隐藏层维度通常是d_model的4倍？",
        "options": [
            "A. 这是理论证明的最优值",
            "B. 经验值，提供足够的表达能力同时不过于庞大",
            "C. 为了匹配attention层的参数量",
            "D. 必须是4倍才能训练"
        ],
        "correct": 1,
        "explanation": "**FFN维度选择的考量**：\n\n**为什么是4倍（d_ff = 4 × d_model）**：\n\n**1. 经验性选择**：\n• 原始论文：d_model=512, d_ff=2048\n• 不是理论推导，而是实验得出\n• 在效果和效率间取得平衡\n\n**2. 表达能力**：\n• FFN提供非线性变换\n• 更大的隐藏层 = 更强的表达能力\n• 4倍提供足够的\"瓶颈-扩展-瓶颈\"空间\n\n**3. 参数分配**：\n• FFN参数：2 × d_model × d_ff = 8 × d_model²\n• Attention参数：4 × d_model² (Q,K,V,O四个矩阵)\n• FFN约占总参数的2/3\n\n**4. 不同模型的选择**：\n• BERT：4倍（768→3072）\n• GPT-2/3：4倍\n• LLaMA：采用SwiGLU，约2.7倍\n• GLM：更大的比例\n\n**太小的问题**：\n• 表达能力不足\n• 模型欠拟合\n\n**太大的问题**：\n• 参数暴增\n• 训练和推理变慢\n• 可能过拟合\n\n**结论**：4倍是个\"甜点\"，但不是硬性规定。现代模型会根据需求调整。"
    },
    {
        "id": 18,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "medium",
        "question": "Pre-LN和Post-LN的主要区别是什么？",
        "options": [
            "A. Pre-LN在残差之前做归一化，训练更稳定",
            "B. Post-LN效果更好但训练困难",
            "C. Pre-LN不需要warmup",
            "D. 以上都对"
        ],
        "correct": 3,
        "explanation": "**Pre-LN vs Post-LN**：\n\n**Post-LN（原始Transformer）**：\n```python\nx = x + Sublayer(x)\nx = LayerNorm(x)\n```\n• 先残差，后归一化\n• 优点：理论上梯度流动更好\n• 缺点：训练不稳定，需要warmup\n• 深层模型难以训练\n\n**Pre-LN（现代主流）**：\n```python\nx = x + Sublayer(LayerNorm(x))\n```\n• 先归一化，后残差\n• 优点：训练非常稳定\n• 优点：可以不用warmup\n• 优点：更容易训练深层模型\n• 缺点：理论上最终效果可能略差\n\n**为什么Pre-LN更稳定**：\n1. **梯度范数更稳定**：LN控制了输入范围\n2. **残差路径干净**：梯度可以直接通过残差回传\n3. **初始化不敏感**：对参数初始化要求低\n\n**实践中**：\n• GPT-2/3：Post-LN + 小心调参\n• BERT：Post-LN + warmup\n• GPT-Neo, OPT：Pre-LN\n• LLaMA：Pre-LN + RMSNorm\n\n**趋势**：现代大模型几乎都用Pre-LN，训练更容易，效果也不差。\n\n所以选项A、B、C都正确，答案是D！"
    },
    {
        "id": 19,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "medium",
        "question": "关于Transformer的并行化，以下说法错误的是：",
        "options": [
            "A. Self-Attention层内所有位置可以并行计算",
            "B. FFN层内所有位置可以并行计算",
            "C. 训练时Encoder和Decoder可以完全并行",
            "D. 多个Encoder层之间必须顺序计算"
        ],
        "correct": 2,
        "explanation": "**选项C是错误的**：Encoder和Decoder不能完全并行！\n\n**Transformer的并行性分析**：\n\n**可以并行的部分**：\n\n**1. Self-Attention内部（选项A ✓）**：\n• 所有位置的Q、K、V可以并行计算\n• 注意力权重矩阵可以并行计算\n• 这是Transformer相比RNN的巨大优势\n\n**2. FFN内部（选项B ✓）**：\n• 每个位置的FFN独立\n• 所有位置可以并行\n• Position-wise的含义\n\n**3. 训练时的并行**：\n• Encoder：所有位置并行\n• Decoder：teacher forcing，所有位置并行\n• 但Encoder必须先完成，Decoder才能开始（选项C ✗）\n\n**必须顺序的部分**：\n\n**1. Encoder/Decoder层之间（选项D ✓）**：\n• Layer 1 → Layer 2 → ... → Layer N\n• 每层依赖上一层的输出\n• 无法并行\n\n**2. Encoder → Decoder**：\n• Decoder的Cross-Attention需要Encoder输出\n• Encoder必须完全计算完\n• 不能并行\n\n**3. 推理时的Decoder**：\n• 自回归生成，必须顺序\n• t时刻依赖t-1的输出\n\n**总结**：\n• 横向（位置间）：可以并行 ⚡\n• 纵向（层间）：必须顺序 🔄\n• Encoder → Decoder：必须顺序 🔄"
    },
    {
        "id": 20,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "medium",
        "question": "Sparse Attention的主要目的是什么？",
        "options": [
            "A. 减少参数量",
            "B. 降低计算和空间复杂度，处理更长序列",
            "C. 提高模型精度",
            "D. 加速训练"
        ],
        "correct": 1,
        "explanation": "**Sparse Attention的动机**：\n\n**标准Attention的问题**：\n• 时间复杂度：O(n²d)\n• 空间复杂度：O(n²)\n• n=1024时，需要1M的注意力矩阵\n• n=4096时，需要16M的注意力矩阵！\n\n**Sparse Attention的思想**：\n不是每个位置都需要attend到所有其他位置\n\n**常见的Sparse模式**：\n\n**1. Local Attention（局部注意力）**：\n• 只attend到附近k个位置\n• 复杂度：O(nkd)\n• 适合：文本具有局部性\n\n**2. Strided Attention（跨步注意力）**：\n• 每隔s个位置attend一次\n• 捕捉长距离依赖\n• Sparse Transformer使用\n\n**3. Block Sparse Attention**：\n• 将序列分块，块内dense，块间sparse\n• BigBird使用\n\n**4. Random Attention**：\n• 随机选择一些位置attend\n• Longformer使用\n\n**5. Learned Sparsity**：\n• 学习哪些位置重要\n• Routing Transformer\n\n**效果**：\n• 复杂度从O(n²)降到O(n log n)或O(n)\n• 可以处理4K-64K长度的序列\n• 性能损失很小（<1%）\n\n**应用**：\n• Longformer：文档理解\n• BigBird：长文本处理\n• Sparse Transformer：音频、图像生成"
    },
    {
        "id": 21,
        "type": "多选",
        "topic": "Transformer进阶",
        "difficulty": "medium",
        "question": "关于Transformer的正则化技术，以下哪些是常用的？（多选）",
        "options": [
            "A. Dropout",
            "B. Weight Decay",
            "C. Label Smoothing",
            "D. Data Augmentation"
        ],
        "correct": [
            0,
            1,
            2,
            3
        ],
        "explanation": "**Transformer的正则化技术（全部都用！）**：\n\n**A. Dropout ✓**：\n• **位置**：Attention后、FFN后、Embedding后\n• **比例**：通常0.1-0.3\n• **作用**：防止过拟合，增强泛化\n• **注意**：推理时关闭\n\n**B. Weight Decay ✓**：\n• **也叫L2正则化**\n• **作用**：限制参数范数，防止过拟合\n• **值**：通常0.01-0.1\n• **Adam优化器**：AdamW将weight decay解耦\n\n**C. Label Smoothing ✓**：\n• **原理**：软化one-hot标签\n• **公式**：y = (1-ε)×one_hot + ε/K\n• **作用**：防止模型过度自信\n• **ε**：通常0.1\n• **效果**：提升泛化性能\n\n**D. Data Augmentation ✓**：\n• **NLP中的方法**：\n  - 同义词替换\n  - 回译（back translation）\n  - 随机删除/插入\n  - Mixup（句子级别混合）\n• **作用**：增加训练数据多样性\n• **效果**：显著提升鲁棒性\n\n**其他技术**：\n• **Gradient Clipping**：防止梯度爆炸\n• **Early Stopping**：防止过拟合\n• **Stochastic Depth**：随机丢弃层\n\n**实践中**：\n• BERT：Dropout + Weight Decay + Label Smoothing\n• GPT：Dropout + Weight Decay\n• T5：所有技术组合使用\n\n所以答案是ABCD全选！正则化是训练好模型的关键。"
    },
    {
        "id": 22,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "hard",
        "question": "Transformer中Query、Key、Value的物理意义是什么？",
        "options": [
            "A. Query是查询，Key是键，Value是值，类似字典结构",
            "B. Query是当前位置的需求，Key是其他位置的特征，Value是要提取的信息",
            "C. Query、Key、Value只是数学符号，没有特殊含义",
            "D. Query和Key用于计算相似度，Value包含实际内容"
        ],
        "correct": 3,
        "explanation": "**QKV的深层理解**：\n\n**最佳理解（选项D）**：\n\n**Query（查询）**：\n• 代表**当前位置的信息需求**\n• \"我想关注什么？\"\n• 来自：当前token的表示 × W_Q\n\n**Key（键）**：\n• 代表**其他位置的索引/特征**\n• \"我能提供什么信息？\"\n• 来自：所有token的表示 × W_K\n• 用于与Query匹配\n\n**Value（值）**：\n• 代表**实际要提取的内容**\n• \"我的具体信息是什么？\"\n• 来自：所有token的表示 × W_V\n• 根据attention权重被加权求和\n\n**计算过程**：\n```python\n# 1. 计算相似度（Q和K的匹配度）\nscores = Q @ K.T / sqrt(d_k)\n\n# 2. 归一化为权重\nweights = softmax(scores)\n\n# 3. 加权求和Value\noutput = weights @ V\n```\n\n**类比**：\n1. **信息检索**：\n   - Query：搜索词\n   - Key：文档标题/关键词\n   - Value：文档内容\n\n2. **数据库**：\n   - Query：WHERE条件\n   - Key：索引列\n   - Value：数据列\n\n**为什么要分离QKV**：\n1. **灵活性**：不同的投影矩阵学习不同方面\n2. **表达能力**：三个独立空间，表达力更强\n3. **解耦**：相似度计算（Q·K）和内容提取（V）分离\n\n**Self-Attention vs Cross-Attention**：\n• Self：Q、K、V都来自同一个序列\n• Cross：Q来自目标，K、V来自源（如翻译）"
    },
    {
        "id": 23,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "hard",
        "question": "为什么Transformer能够并行训练但RNN不行？本质原因是什么？",
        "options": [
            "A. Transformer使用GPU优化算法",
            "B. Transformer的计算图不依赖时序，每个位置可以独立计算",
            "C. RNN参数太多",
            "D. Transformer使用了特殊的硬件加速"
        ],
        "correct": 1,
        "explanation": "**本质区别：计算依赖关系**\n\n**RNN的顺序依赖**：\n```python\nh_1 = f(x_1, h_0)      # 必须先算h_1\nh_2 = f(x_2, h_1)      # 依赖h_1\nh_3 = f(x_3, h_2)      # 依赖h_2\n...\n```\n• **数据依赖**：h_t依赖h_{t-1}\n• **无法并行**：必须等前一步完成\n• **顺序瓶颈**：即使有无限GPU也无法加速\n\n**Transformer的并行性**：\n```python\n# 所有位置同时计算\nQ = X @ W_Q  # 矩阵运算，并行\nK = X @ W_K\nV = X @ W_V\nAttention = softmax(Q @ K.T / sqrt(d)) @ V\n```\n• **无数据依赖**：每个位置的计算独立\n• **完全并行**：n个位置同时算\n• **时间不变**：O(1)时间（理想情况）\n\n**关键insight**：\n\n**RNN**：\n• 隐状态**串行传递**信息\n• 时间步t到t+1有因果依赖\n• 这是架构的本质限制\n\n**Transformer**：\n• 通过**全局注意力**一次性获取信息\n• 所有位置**直接交互**\n• 用位置编码代替顺序计算\n\n**训练时的对比**：\n• RNN：必须算n步，时间O(n)\n• Transformer：一次前向，时间O(1)（忽略矩阵乘法）\n\n**推理时**：\n• RNN：仍然顺序\n• Transformer：编码器并行，解码器顺序（自回归）\n\n**为什么Transformer能并行训练解码器**：\n• Teacher Forcing：已知完整目标序列\n• 用Mask实现因果性\n• 所有位置的loss同时计算\n\n这就是Transformer革命性的地方：**用空间（注意力矩阵）换时间（并行训练）**！"
    },
    {
        "id": 24,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "hard",
        "question": "Attention中的温度参数(temperature)如何影响分布？",
        "options": [
            "A. 温度越高，分布越平滑（接近均匀分布）",
            "B. 温度越高，分布越尖锐（接近one-hot）",
            "C. 温度不影响分布",
            "D. 温度只影响梯度"
        ],
        "correct": 0,
        "explanation": "**Temperature Scaling in Attention**\n\n**标准Softmax**：\n```python\nattention = softmax(Q @ K.T / sqrt(d_k))\n```\n\n**带温度的Softmax**：\n```python\nattention = softmax(Q @ K.T / (sqrt(d_k) * T))\n```\n\n**温度T的效果**：\n\n**T → 0（温度低）**：\n• Softmax变得**极其尖锐**\n• 接近argmax（one-hot）\n• 只关注最相关的位置\n• 示例：[0.05, 0.90, 0.05] → [0.0, 1.0, 0.0]\n\n**T = 1（标准）**：\n• 正常的softmax分布\n• 平衡的注意力分配\n\n**T → ∞（温度高）**：\n• Softmax变得**非常平滑**\n• 接近均匀分布\n• 关注所有位置\n• 示例：[0.3, 0.4, 0.3] → [0.33, 0.34, 0.33]\n\n**数学原理**：\n```python\nsoftmax(x/T) = exp(x_i/T) / Σexp(x_j/T)\n```\n• T↓：指数差异放大，分布更尖锐\n• T↑：指数差异缩小，分布更平滑\n\n**应用场景**：\n\n**1. 训练稳定性**：\n• 高温度：探索更多，避免过早收敛\n• 低温度：exploit最优路径\n\n**2. 生成采样**：\n• T=0.7：创造性生成（多样性）\n• T=0：确定性生成（贪心）\n• GPT系列常用此技巧\n\n**3. 蒸馏（Knowledge Distillation）**：\n• 教师模型用高温度输出soft target\n• 学生模型学习平滑分布\n\n**4. Attention Entropy**：\n• 高温：高熵，不确定性大\n• 低温：低熵，确定性强\n\n**Transformer中**：\n• √d_k相当于固定温度\n• 有些工作尝试可学习的温度\n\n记忆技巧：**高温 = 热情均分 = 平滑；低温 = 冷酷专注 = 尖锐**"
    },
    {
        "id": 25,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "hard",
        "question": "为什么Transformer需要多头注意力（Multi-Head Attention）而不是单个大的注意力？",
        "options": [
            "A. 多头可以并行计算，加速训练",
            "B. 多头可以学习不同表示子空间的依赖关系，增强表达能力",
            "C. 多头减少参数量",
            "D. 多头防止过拟合"
        ],
        "correct": 1,
        "explanation": "**Multi-Head Attention的深层原因**\n\n**为什么需要多头？（选项B正确）**\n\n**单头的局限性**：\n• 只有一个Q、K、V投影\n• 只能学习一种类型的依赖关系\n• 表达能力受限\n\n**多头的优势**：\n\n**1. 多种表示子空间**：\n```python\n# 每个头学习不同方面\nhead_1: 学习句法依赖（主谓宾）\nhead_2: 学习语义相关性\nhead_3: 学习共指关系\nhead_4: 学习位置邻近性\n...\n```\n\n**2. 类比CNN的多个卷积核**：\n• CNN：多个filter学习不同特征\n• Multi-Head：多个头学习不同注意力模式\n• 都是增强表达能力的方式\n\n**3. 参数不变**：\n```python\n单头：d_model × d_model = 512 × 512\n多头(8头)：8 × (64 × 512) = 8 × 32K = 256K ≈ 512×512\n```\n• 参数量相同！\n• 但表达能力更强\n\n**4. 梯度多样性**：\n• 不同头的梯度不同\n• 降低梯度方差\n• 训练更稳定\n\n**实验证据**：\n\n**可视化发现**：\n• Head 1：关注主语和动词\n• Head 2：关注定语和中心词\n• Head 3：关注长距离依赖\n• 每个头关注不同语言现象！\n\n**消融实验**：\n• 单头（大维度）：BLEU 25.3\n• 8头（分割维度）：BLEU 27.3\n• 多头显著更好\n\n**错误选项分析**：\n\n**A. 并行计算**：\n• 多头确实可以并行\n• 但这不是主要原因\n• 单头也能并行计算不同样本\n\n**C. 减少参数**：\n• 错！参数量基本相同\n• 甚至可能略多（多个投影矩阵）\n\n**D. 防止过拟合**：\n• 不是主要作用\n• Dropout才是防过拟合的\n\n**现代趋势**：\n• BERT-base：12头\n• GPT-3：96头\n• LLaMA：32头\n• 头数随模型增大而增加\n\n**总结**：Multi-Head = Ensemble of Attention，用多样性换表达力！"
    },
    {
        "id": 26,
        "type": "多选",
        "topic": "Transformer进阶",
        "difficulty": "easy",
        "question": "Transformer相比RNN的优势有哪些？（多选）",
        "options": [
            "A. 可以并行训练，训练速度快",
            "B. 长距离依赖建模能力强",
            "C. 参数量更少",
            "D. 更容易捕捉全局信息"
        ],
        "correct": [
            0,
            1,
            3
        ],
        "explanation": "**Transformer vs RNN 全面对比**\n\n**A. 并行训练 ✓**\n• **Transformer**：所有位置同时计算\n• **RNN**：必须顺序计算t₁→t₂→...→tₙ\n• **结果**：Transformer训练快10-100倍\n• **例子**：BERT训练4天 vs LSTM训练数周\n\n**B. 长距离依赖 ✓**\n• **Transformer**：任意两个位置直接交互，路径O(1)\n• **RNN**：信息需传递n步，路径O(n)\n• **结果**：Transformer轻松建模长距离\n• **例子**：LSTM难以跨越100+词，Transformer可以512+\n\n**C. 参数量更少 ✗**\n• **错误**！Transformer参数通常**更多**\n• **BERT-base**：110M参数\n• **LSTM（相似容量）**：~50M参数\n• **原因**：\n  - 多头注意力：4个投影矩阵\n  - FFN：占2/3参数\n  - 多层堆叠\n• **但**：Transformer用参数换效果和速度\n\n**D. 全局信息 ✓**\n• **Transformer**：Self-Attention看到整个序列\n• **RNN**：隐状态容量有限，远距离信息衰减\n• **结果**：Transformer捕捉全局模式更好\n• **例子**：文档级理解、长文摘要\n\n**其他对比**：\n\n**梯度流动**：\n• Transformer：残差连接，梯度直达\n• RNN：BPTT，梯度消失/爆炸\n\n**可解释性**：\n• Transformer：可视化attention权重\n• RNN：隐状态难以解释\n\n**扩展性**：\n• Transformer：容易扩展到数十亿参数\n• RNN：扩展困难\n\n**推理速度**：\n• Transformer编码：快（并行）\n• Transformer解码：慢（自回归）\n• RNN：都慢（顺序）\n\n**内存占用**：\n• Transformer：O(n²)，长序列问题\n• RNN：O(n)，内存友好\n\n**总结**：\n✓ 并行训练\n✓ 长距离依赖\n✓ 全局信息\n✗ 参数更少\n\n答案是**ABD**！"
    },
    {
        "id": 27,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "easy",
        "question": "RNN为什么比不过Transformer？",
        "options": [
            "A. RNN参数量更大，更容易过拟合",
            "B. RNN必须顺序计算无法并行，且长距离依赖建模困难",
            "C. RNN的激活函数选择有限",
            "D. RNN无法处理长序列"
        ],
        "correct": 1,
        "explanation": "RNN的两个致命弱点：1) **无法并行化**：必须t₁→t₂→...→tₙ顺序计算，训练慢；2) **长距离依赖困难**：信息需要逐步传递，容易衰减。Transformer通过Self-Attention解决了这两个问题：所有位置可以并行计算，任意两个位置直接交互。"
    },
    {
        "id": 28,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "hard",
        "question": "Transformer的位置编码为什么使用sin和cos函数？",
        "options": [
            "A. 计算速度快",
            "B. 可以表示相对位置关系，且能外推到更长序列",
            "C. 随机选择的",
            "D. 为了归一化"
        ],
        "correct": 1,
        "explanation": "**Sin/Cos位置编码的设计理由**：\n\n**公式回顾**：\n```python\nPE(pos, 2i) = sin(pos / 10000^(2i/d_model))\nPE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))\n```\n\n**为什么选择sin/cos？**\n\n**1. 相对位置关系**：\n• 三角函数恒等式：\n  ```\n  sin(α+β) = sin(α)cos(β) + cos(α)sin(β)\n  ```\n• PE(pos+k)可以表示为PE(pos)的线性组合\n• 模型可以学习相对位置\n\n**2. 外推能力**：\n• sin/cos是周期函数\n• 可以计算任意位置的编码\n• 训练长度512，推理可以到1024+\n• 可学习编码无法外推\n\n**3. 有界性**：\n• 值域[-1, 1]，稳定\n• 不会随位置增长而爆炸\n\n**4. 不同频率**：\n• 不同维度使用不同频率\n• 从10000^0到10000^1\n• 低维：高频，捕捉局部\n• 高维：低频，捕捉全局\n\n**可视化理解**：\n```\n维度0-1: ∿∿∿∿∿∿ (高频，短周期)\n维度2-3: ∿ ∿ ∿ ∿ (中频)\n维度510-511: ∿   ∿  (低频，长周期)\n```\n\n**对比其他方法**：\n\n**可学习位置编码**：\n• BERT使用：nn.Embedding(max_len, d_model)\n• 优点：可学习最优编码\n• 缺点：无法外推到>max_len\n• 缺点：需要训练\n\n**RoPE（旋转位置编码）**：\n• 更现代的方法\n• 通过旋转矩阵注入位置\n• 外推性能更好\n• GPT-NeoX、LLaMA使用\n\n**ALiBi（Attention with Linear Biases）**：\n• 在attention分数上加bias\n• 不需要位置编码\n• 外推能力极强\n\n**实验发现**：\n• Sin/cos vs 可学习：效果相当\n• 但sin/cos泛化更好\n• 对于固定长度任务，可学习可能略好\n\n**总结**：Sin/cos是优雅的数学解决方案，平衡了表达能力和泛化性！"
    },
    {
        "id": 29,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "hard",
        "question": "Transformer训练时的梯度裁剪(Gradient Clipping)主要防止什么问题？",
        "options": [
            "A. 梯度消失",
            "B. 梯度爆炸",
            "C. 过拟合",
            "D. 欠拟合"
        ],
        "correct": 1,
        "explanation": "**梯度裁剪的作用**：\n\n**梯度爆炸问题**：\n• **现象**：梯度范数突然变得极大\n• **后果**：\n  - 参数更新幅度过大\n  - 模型发散，loss变NaN\n  - 训练崩溃\n\n**在Transformer中**：\n• 残差连接传播梯度\n• 多层堆叠可能累积误差\n• Attention的softmax可能数值不稳定\n• 特别是训练初期\n\n**梯度裁剪方法**：\n\n**1. 按值裁剪（Clip by Value）**：\n```python\ngrad = torch.clamp(grad, -clip_value, clip_value)\n```\n• 简单粗暴\n• 不常用\n\n**2. 按范数裁剪（Clip by Norm）**：\n```python\ngrad_norm = grad.norm()\nif grad_norm > max_norm:\n    grad = grad * (max_norm / grad_norm)\n```\n• 保持梯度方向\n• 只限制大小\n• **最常用**\n\n**典型设置**：\n• BERT：max_norm = 1.0\n• GPT-2：max_norm = 1.0\n• Transformer原论文：未明确说明\n\n**为什么不能防止梯度消失**：\n• 梯度消失：梯度变得极小\n• Clipping只限制上界，不能放大梯度\n• 梯度消失需要：\n  - 残差连接\n  - LayerNorm\n  - 合适的初始化\n\n**实践经验**：\n• 大模型训练：必须用梯度裁剪\n• 小模型：可能不需要\n• 训练不稳定：先尝试裁剪\n\n**监控指标**：\n```python\ngrad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)\nif grad_norm > 10 * max_norm:\n    print(\"Warning: Large gradient!\")\n```\n\n**与其他技术配合**：\n• Gradient Clipping：防爆炸\n• Residual Connection：防消失\n• LayerNorm：稳定训练\n• Warmup：初期稳定\n\n答案是**B：梯度爆炸**！"
    },
    {
        "id": 30,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "hard",
        "question": "关于Transformer的Decoder，训练时使用Teacher Forcing可能导致什么问题？",
        "options": [
            "A. 训练速度变慢",
            "B. Exposure Bias：训练和推理的分布不匹配",
            "C. 参数量增加",
            "D. 无法收敛"
        ],
        "correct": 1,
        "explanation": "**Exposure Bias详解**：\n\n**Teacher Forcing训练**：\n```python\n# 训练时：输入总是ground truth\nInput:  [BOS] I love you\nTarget:  I love you [EOS]\nModel总是看到正确的历史\n```\n\n**自回归推理**：\n```python\n# 推理时：输入是模型自己生成的\nStep 1: [BOS] → \"I\"\nStep 2: [BOS] I → \"love\" (如果第1步错了，这步也会错)\nStep 3: [BOS] I love → \"you\"\n错误会累积！\n```\n\n**Exposure Bias问题**：\n\n**1. 分布不匹配**：\n• 训练：模型从未见过错误的输入\n• 推理：模型可能生成错误token\n• 结果：遇到自己的错误时不知所措\n\n**2. 误差累积**：\n• 第1步小错误 → 第2步概率分布偏移\n• 第2步错误 → 第3步更偏\n• 雪崩效应\n\n**3. 过度自信**：\n• 训练时总是对的，模型变得\"自大\"\n• 推理时遇到意外情况表现差\n\n**实例**：\n```\n正确：The cat sits on the mat\n训练完美，推理可能生成：\nThe cat sits om the mat  (错一个)\nThe cat sits om tge mat  (越来越离谱)\nThe cat sits om tge nsd  (完全崩溃)\n```\n\n**解决方法**：\n\n**1. Scheduled Sampling**：\n• 训练时随机使用模型预测代替ground truth\n• 概率从0逐渐增加到0.5\n• 让模型学会处理自己的错误\n\n**2. Curriculum Learning**：\n• 从简单到困难\n• 逐步增加自回归步数\n\n**3. Reinforcement Learning**：\n• 用RL微调，直接优化生成质量\n• 如RLHF（ChatGPT使用）\n\n**4. 数据增强**：\n• 训练数据加入噪声\n• 模拟推理时的错误\n\n**5. 更好的解码策略**：\n• Beam Search：保留多个候选\n• Nucleus Sampling：避免低质量token\n\n**为什么还用Teacher Forcing**：\n• 训练快：并行计算\n• 收敛稳定\n• 大多数情况够用\n• Exposure Bias影响有限（高质量数据）\n\n**现代趋势**：\n• 预训练阶段：Teacher Forcing\n• 微调阶段：加入Scheduled Sampling或RL\n\n答案是**B：Exposure Bias**！"
    },
    {
        "id": 31,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "easy",
        "question": "Transformer的Cross-Attention和Self-Attention的主要区别是什么？",
        "options": [
            "A. Cross-Attention的Q、K、V来自不同序列",
            "B. Cross-Attention不需要mask",
            "C. Cross-Attention参数量更少",
            "D. Cross-Attention计算更快"
        ],
        "correct": 0,
        "explanation": "**Self-Attention vs Cross-Attention**：\n\n**Self-Attention（自注意力）**：\n```python\n# Q、K、V都来自同一个序列\nQ = X @ W_Q\nK = X @ W_K  # 同一个X\nV = X @ W_V  # 同一个X\nAttention(Q, K, V)\n```\n• **作用**：序列内部建模依赖\n• **场景**：Encoder、Decoder的第一层\n• **例子**：\"I love NLP\" → 每个词关注其他词\n\n**Cross-Attention（交叉注意力）**：\n```python\n# Q来自目标，K、V来自源\nQ = Decoder_X @ W_Q  # 来自目标序列\nK = Encoder_X @ W_K  # 来自源序列\nV = Encoder_X @ W_V  # 来自源序列\nAttention(Q, K, V)\n```\n• **作用**：两个序列之间建模依赖\n• **场景**：Decoder的第二层（Encoder-Decoder Attention）\n• **例子**：翻译中，目标语言关注源语言\n\n**具体例子（机器翻译）**：\n\n**输入**：\n• 源：\"I love NLP\" (Encoder处理)\n• 目标：\"我爱自然\" (Decoder生成)\n\n**Decoder的三层**：\n1. **Masked Self-Attention**：\n   - \"我\" 关注 \"我\"\n   - \"爱\" 关注 \"我\", \"爱\"\n   - 内部依赖\n\n2. **Cross-Attention**：\n   - \"我\" 关注 \"I\" (Q from \"我\", K/V from \"I love NLP\")\n   - \"爱\" 关注 \"love\"\n   - \"自然\" 关注 \"NLP\"\n   - **跨语言对齐**\n\n3. **FFN**：非线性变换\n\n**数学形式**：\n\n**Self-Attention**：\n```\nAttention(X, X, X)\n所有来自同一个X\n```\n\n**Cross-Attention**：\n```\nAttention(X_target, X_source, X_source)\nQ从目标，K/V从源\n```\n\n**参数量**：\n• 两者参数量相同（3个投影矩阵）\n• 选项C错误\n\n**Mask**：\n• Self-Attention：Decoder需要causal mask\n• Cross-Attention：通常只mask padding\n• 选项B不完全正确\n\n**计算复杂度**：\n• 都是O(n·m·d)，n和m是序列长度\n• 选项D错误\n\n**应用**：\n• **机器翻译**：源语言 → 目标语言\n• **图像描述**：图像特征 → 文本描述\n• **VQA**：图像+问题 → 答案\n• **多模态**：视觉 ↔ 语言\n\n**现代变体**：\n• **BERT**：只有Self-Attention（单模态）\n• **GPT**：只有Self-Attention（自回归）\n• **T5**：Self + Cross（Encoder-Decoder）\n• **CLIP**：两个模态分别Self，然后Cross\n\n答案是**A：Q、K、V来自不同序列**！"
    },
    {
        "id": 32,
        "type": "多选",
        "topic": "Transformer进阶",
        "difficulty": "hard",
        "question": "以下哪些是Transformer的有效优化技术？（多选）",
        "options": [
            "A. Mixed Precision Training (FP16/BF16)",
            "B. Gradient Accumulation",
            "C. Gradient Checkpointing",
            "D. Dynamic Padding"
        ],
        "correct": [
            0,
            1,
            2,
            3
        ],
        "explanation": "**Transformer训练优化技术（全选！）**：\n\n**A. Mixed Precision Training ✓**\n\n**原理**：\n• 用FP16（半精度）代替FP32（全精度）\n• 关键操作（如loss）保持FP32\n\n**优势**：\n• **速度**：2-3倍训练加速\n• **内存**：减半内存占用（16bit vs 32bit）\n• **吞吐**：可用更大batch size\n\n**实现**：\n```python\nfrom torch.cuda.amp import autocast, GradScaler\nscaler = GradScaler()\n\nwith autocast():\n    output = model(input)\n    loss = criterion(output, target)\n\nscaler.scale(loss).backward()\nscaler.step(optimizer)\nscaler.update()\n```\n\n**注意**：\n• 需要Loss Scaling防止underflow\n• BF16（Brain Float16）更稳定，无需scaling\n\n---\n\n**B. Gradient Accumulation ✓**\n\n**问题**：GPU内存不够，batch size太小\n\n**解决**：\n```python\naccumulation_steps = 4\nfor i, (input, target) in enumerate(dataloader):\n    output = model(input)\n    loss = criterion(output, target) / accumulation_steps\n    loss.backward()  # 累积梯度\n    \n    if (i + 1) % accumulation_steps == 0:\n        optimizer.step()  # 更新参数\n        optimizer.zero_grad()  # 清空梯度\n```\n\n**效果**：\n• 等效大batch训练\n• batch_size=8 × 4 steps = 等效32\n• 内存只需要8的大小\n\n---\n\n**C. Gradient Checkpointing ✓**\n\n**问题**：前向传播需要保存激活值供反向用，内存爆炸\n\n**解决**：\n• **不保存**所有激活值\n• 反向传播时**重新计算**\n• Trade-off：用时间换空间\n\n**实现**：\n```python\nfrom torch.utils.checkpoint import checkpoint\n\nclass TransformerLayer(nn.Module):\n    def forward(self, x):\n        # 使用checkpoint包装\n        x = checkpoint(self.attention, x)\n        x = checkpoint(self.ffn, x)\n        return x\n```\n\n**效果**：\n• 内存减少50-70%\n• 训练时间增加20-30%\n• 可以训练更大模型或更长序列\n\n---\n\n**D. Dynamic Padding ✓**\n\n**问题**：\n• 固定长度padding：短句浪费计算\n• Batch内序列长度不一致\n\n**解决**：\n```python\n# 按长度排序\nsamples.sort(key=lambda x: len(x))\n\n# Batch内使用最长句的长度padding\nfor batch in batches:\n    max_len = max(len(s) for s in batch)\n    # 只pad到max_len，不是全局max\n    padded = pad_sequence(batch, max_len)\n```\n\n**优势**：\n• 减少无效计算（padding位置）\n• 加速10-30%\n• 内存节省\n\n**变体**：\n• **Bucketing**：相似长度的放一起\n• **Pack Sequences**：多个短句拼成长句\n\n---\n\n**其他优化技术**：\n\n**E. Flash Attention**：\n• 减少HBM访问\n• 2-4倍加速\n\n**F. Fused Kernels**：\n• LayerNorm + Dropout融合\n• 减少kernel launch开销\n\n**G. ZeRO Optimizer**：\n• 分布式训练优化\n• 优化器状态分片\n\n**H. Pipeline Parallelism**：\n• 模型分层到多GPU\n• 流水线并行\n\n**综合使用**：\n```python\n# 现代训练配置\n- Mixed Precision (BF16)\n- Gradient Accumulation (4 steps)\n- Gradient Checkpointing (内存<16GB)\n- Dynamic Padding\n- Flash Attention\n= 可在单个A100训练大模型！\n```\n\n答案是**ABCD全选**！这些都是必备技术！"
    },
    {
        "id": 33,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "hard",
        "question": "在Transformer中，为什么要在Softmax之前除以√d_k？如果不除会怎样？",
        "options": [
            "A. 让计算更快",
            "B. 点积值可能很大，导致softmax梯度接近0（梯度消失）",
            "C. 为了归一化",
            "D. 数学推导要求"
        ],
        "correct": 1,
        "explanation": "**Scaling的数学原理**：\n\n**问题引入**：\n假设Q和K的每个元素是独立同分布，均值0，方差1\n\n**点积的方差**：\n```\nQ·K = Σ(q_i × k_i)  (i=1 to d_k)\n\n每一项：E[q_i×k_i] = 0, Var[q_i×k_i] = 1\n点积：Var[Q·K] = Σ Var[q_i×k_i] = d_k\n```\n• 点积的方差是d_k\n• d_k越大，点积值越分散\n\n**不除以√d_k的后果**：\n\n**1. Softmax饱和**：\n```python\n# 假设d_k=64，点积可能很大\nscores = [50, 48, 2, 1]  # 数值范围大\nsoftmax([50, 48, 2, 1]) ≈ [0.88, 0.12, 0.0, 0.0]\n# 几乎变成one-hot！\n```\n\n**2. 梯度消失**：\n```\nsoftmax的导数：p_i(1-p_i)\n\n当p_i接近1或0时：\np_i(1-p_i) ≈ 0\n梯度消失！\n```\n\n**3. 训练不稳定**：\n• 极端的attention权重\n• 模型过度依赖少数位置\n• 泛化能力差\n\n**除以√d_k之后**：\n```python\nscores = scores / sqrt(d_k)\nVar[scores] = d_k / d_k = 1\n# 方差归一化到1\n\nscores = [6.25, 6.0, 0.25, 0.125]  # 数值温和\nsoftmax(scores) ≈ [0.52, 0.40, 0.05, 0.03]\n# 分布更平滑！\n```\n\n**数学直觉**：\n• **不缩放**：d_k=64时，点积~N(0, 64)，范围很大\n• **缩放后**：点积/√64 ~ N(0, 1)，范围可控\n\n**实验验证**：\n\n**d_k=64，不缩放**：\n```\nAttention entropy: 0.3  (非常低，接近确定)\nGradient norm: 0.001   (梯度消失)\nTraining: 不收敛\n```\n\n**d_k=64，缩放**：\n```\nAttention entropy: 2.5  (分布合理)\nGradient norm: 0.1     (健康)\nTraining: 正常收敛\n```\n\n**对比其他方法**：\n\n**不缩放**：\n• Additive Attention (Bahdanau)：scores = V^T tanh(W[Q;K])\n• 使用tanh限制范围\n• 但计算复杂\n\n**Transformer的√d_k**：\n• 简单优雅\n• 数学上合理\n• 计算高效\n\n**温度参数**：\n有些工作使用可学习的温度T：\n```python\nscores = scores / (sqrt(d_k) * T)\n```\n更灵活，但通常√d_k够用\n\n**代码示例**：\n```python\n# 错误：不缩放\nscores = torch.matmul(Q, K.transpose(-1, -2))\nattn = F.softmax(scores, dim=-1)  # 梯度消失！\n\n# 正确：缩放\nscores = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(d_k)\nattn = F.softmax(scores, dim=-1)  # 健康梯度\n```\n\n**结论**：√d_k缩放是Transformer稳定训练的关键，防止softmax饱和导致梯度消失！\n\n答案是**B**！"
    },
    {
        "id": 34,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "hard",
        "question": "Beam Search在Transformer解码时的作用是什么？",
        "options": [
            "A. 加速推理",
            "B. 保留多个候选序列，找到更好的输出",
            "C. 减少内存占用",
            "D. 防止过拟合"
        ],
        "correct": 1,
        "explanation": "**Beam Search深度解析**：\n\n**问题背景**：\n自回归生成需要选择每一步的token\n\n**Greedy Decoding（贪心）**：\n```python\n每步选择概率最高的token\n\nStep 1: P(I)=0.8, P(The)=0.2 → 选\"I\"\nStep 2: P(love)=0.7, P(like)=0.3 → 选\"love\"\n结果：\"I love you\"\n\n问题：局部最优 ≠ 全局最优\n可能错过：\"The cat sat\"（整体概率更高）\n```\n\n**Beam Search**：\n```python\n保留top-k个候选（beam width=k）\n\nBeam=2的例子：\n\nStep 1:\n  [BOS] → I (0.8)     ← beam 1\n  [BOS] → The (0.2)   ← beam 2\n\nStep 2:\n  I → love (0.8×0.7=0.56)    ← beam 1\n  I → like (0.8×0.3=0.24)    \n  The → cat (0.2×0.9=0.18)   ← beam 2\n  The → dog (0.2×0.1=0.02)   丢弃\n\nStep 3:\n  继续扩展top-2...\n\n最终选择总概率最高的序列\n```\n\n**关键参数**：\n\n**Beam Width (k)**：\n• k=1：贪心搜索\n• k=5-10：常用值\n• k=50：高质量但慢\n• k→∞：理论上找到全局最优（不现实）\n\n**Length Penalty**：\n```python\nscore = log P(y) / length^α\n```\n• α=0：无惩罚，偏向短句\n• α=0.6-1.0：平衡长短\n• α>1：偏向长句\n\n**优势**：\n1. **更好的输出**：考虑多个路径\n2. **减少错误**：不会因为一步错误完全偏离\n3. **质量提升**：BLEU分数+2-5分\n\n**劣势**：\n1. **速度慢**：k倍计算量\n2. **内存增加**：需要保存k个候选\n3. **不保证全局最优**：仍然是启发式搜索\n\n**变体**：\n\n**Diverse Beam Search**：\n• 惩罚相似候选\n• 增加多样性\n\n**Constrained Beam Search**：\n• 强制包含特定词\n• 用于受控生成\n\n**Top-k/Top-p Sampling**：\n• 随机采样而非确定\n• 更有创造性\n• GPT系列常用\n\n**实际应用**：\n\n**机器翻译**：\n• Beam=5-10\n• 显著提升BLEU\n\n**摘要生成**：\n• Beam=4-8\n• 平衡质量和多样性\n\n**对话生成**：\n• 较小beam或sampling\n• 避免枯燥回复\n\n**代码示例**：\n```python\ndef beam_search(model, src, beam_width=5, max_len=100):\n    # 初始化beam\n    beams = [(torch.tensor([BOS]), 0.0)]  # (sequence, score)\n    \n    for _ in range(max_len):\n        candidates = []\n        for seq, score in beams:\n            if seq[-1] == EOS:\n                candidates.append((seq, score))\n                continue\n                \n            # 模型预测\n            probs = model(src, seq)\n            top_k = probs.topk(beam_width)\n            \n            # 扩展beam\n            for prob, token in zip(top_k.values, top_k.indices):\n                new_seq = torch.cat([seq, token])\n                new_score = score + math.log(prob)\n                candidates.append((new_seq, new_score))\n        \n        # 保留top-k\n        beams = sorted(candidates, key=lambda x: x[1], reverse=True)[:beam_width]\n    \n    return beams[0][0]  # 返回最佳序列\n```\n\n**何时使用**：\n• 质量要求高：用Beam Search\n• 速度要求高：用Greedy\n• 创造性要求高：用Sampling\n\n答案是**B：保留多个候选，找到更好的输出**！"
    },
    {
        "id": 35,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "hard",
        "question": "Transformer的参数初始化为什么重要？以下哪种初始化最合适？",
        "options": [
            "A. 全部初始化为0",
            "B. 全部初始化为小随机值",
            "C. Xavier/Glorot初始化",
            "D. 全部初始化为1"
        ],
        "correct": 2,
        "explanation": "**参数初始化的重要性**：\n\n**为什么初始化重要**：\n1. **影响训练速度**：好的初始化快速收敛\n2. **影响最终效果**：差的初始化可能陷入局部最优\n3. **影响稳定性**：防止梯度爆炸/消失\n\n**错误初始化的后果**：\n\n**全0初始化（选项A）**：\n```python\n所有权重=0\n→ 所有神经元输出相同\n→ 梯度相同\n→ 对称性问题\n→ 无法学习！\n```\n\n**全1初始化（选项D）**：\n```python\n所有权重=1\n→ 激活值爆炸\n→ 梯度爆炸\n→ NaN loss\n```\n\n**小随机值（选项B）**：\n```python\nW ~ U(-0.01, 0.01)\n→ 可能太小，信号衰减\n→ 或太大，梯度爆炸\n→ 不稳定\n```\n\n**Xavier/Glorot初始化（选项C ✓）**：\n\n**原理**：\n保持前向和反向传播时的方差稳定\n\n**公式**：\n```python\n# Xavier Uniform\nW ~ U(-sqrt(6/(fan_in + fan_out)), \n       sqrt(6/(fan_in + fan_out)))\n\n# Xavier Normal  \nW ~ N(0, 2/(fan_in + fan_out))\n```\n\n**fan_in/fan_out**：\n• fan_in：输入维度\n• fan_out：输出维度\n\n**为什么有效**：\n```\nVar[output] = fan_in × Var[W] × Var[input]\n\n如果Var[W] = 1/fan_in：\nVar[output] = Var[input]\n→ 方差稳定传播！\n```\n\n**Transformer各层初始化**：\n\n**1. Embedding层**：\n```python\nnn.Embedding.weight ~ N(0, 0.02)\n# 或用预训练embedding\n```\n\n**2. Linear层（Attention, FFN）**：\n```python\ntorch.nn.init.xavier_uniform_(linear.weight)\ntorch.nn.init.zeros_(linear.bias)\n```\n\n**3. LayerNorm**：\n```python\ngamma初始化为1\nbeta初始化为0\n```\n\n**现代变体**：\n\n**Kaiming/He初始化**：\n```python\n# 适合ReLU激活\nW ~ N(0, 2/fan_in)\n```\n\n**GPT-2/3初始化**：\n```python\n# 残差层需要缩放\nW_residual = W_xavier / sqrt(2*num_layers)\n# 防止深层网络方差爆炸\n```\n\n**T5/BERT初始化**：\n```python\n# 标准差与模型维度相关\nstd = 1 / sqrt(d_model)\n```\n\n**实验对比**：\n\n**全0**：不收敛\n**全1**：NaN loss\n**小随机U(-0.01,0.01)**：收敛慢，效果差\n**Xavier**：正常收敛，BLEU 27.3\n**Xavier + 残差缩放**：更稳定，BLEU 27.8\n\n**代码示例**：\n```python\ndef init_weights(module):\n    if isinstance(module, nn.Linear):\n        torch.nn.init.xavier_uniform_(module.weight)\n        if module.bias is not None:\n            torch.nn.init.zeros_(module.bias)\n    elif isinstance(module, nn.Embedding):\n        torch.nn.init.normal_(module.weight, mean=0, std=0.02)\n    elif isinstance(module, nn.LayerNorm):\n        module.bias.data.zero_()\n        module.weight.data.fill_(1.0)\n\ntransformer.apply(init_weights)\n```\n\n**最佳实践**：\n1. **Linear层**：Xavier/Glorot\n2. **Embedding**：小方差正态N(0, 0.02)\n3. **LayerNorm**：γ=1, β=0\n4. **深层模型**：残差路径需要缩放\n5. **使用Pre-LN**：对初始化更鲁棒\n\n**工具支持**：\n```python\n# PyTorch默认初始化通常就是Xavier\ntransformer = nn.Transformer()  # 自动Xavier初始化\n```\n\n答案是**C：Xavier/Glorot初始化**！\n\n好的初始化是成功训练的第一步！"
    },
    {
        "id": 36,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "hard",
        "question": "Transformer在推理时可以使用KV Cache优化，这是什么原理？",
        "options": [
            "A. 缓存之前计算的Key和Value，避免重复计算",
            "B. 缓存attention权重",
            "C. 缓存模型参数",
            "D. 缓存输入数据"
        ],
        "correct": 0,
        "explanation": "**KV Cache优化原理**：\n\n**自回归生成的问题**：\n```python\n# 生成过程\nStep 1: [BOS] → predict \"I\"\nStep 2: [BOS, I] → predict \"love\"\nStep 3: [BOS, I, love] → predict \"you\"\n\n每一步都要重新计算所有历史token的K和V！\n浪费！\n```\n\n**没有KV Cache**：\n```python\n# Step 3计算\ninput = [BOS, I, love]  # length=3\n\n# 计算所有位置的K,V\nK = input @ W_K  # [3, d_k]\nV = input @ W_V  # [3, d_k]\n\n# Query只需要最后一个位置\nQ = input[-1] @ W_Q  # [1, d_k]\n\n# Attention\nattn = softmax(Q @ K.T) @ V\n\n问题：每次都重新算K和V，前面的token已经算过了！\n```\n\n**使用KV Cache**：\n```python\n# 初始化cache\nK_cache = []\nV_cache = []\n\n# Step 1\nK_new = token_BOS @ W_K\nV_new = token_BOS @ W_V\nK_cache.append(K_new)\nV_cache.append(V_new)\n\n# Step 2  \nK_new = token_I @ W_K      # 只算新token\nV_new = token_I @ W_V\nK_cache.append(K_new)      # 添加到cache\nV_cache.append(V_new)\n\n# Step 3\nK_new = token_love @ W_K   # 只算新token\nV_new = token_love @ W_V\nK_cache.append(K_new)\nV_cache.append(V_new)\n\n# Attention计算\nQ = token_love @ W_Q\nK_all = torch.cat(K_cache)  # 从cache取\nV_all = torch.cat(V_cache)\nattn = softmax(Q @ K_all.T) @ V_all\n\n优化：旧token的K,V不再重复计算！\n```\n\n**加速效果**：\n\n**计算量对比**：\n• 无cache：每步计算t个token的K,V → O(t²)\n• 有cache：每步只算1个token的K,V → O(t)\n• **加速：5-10倍**（长序列更明显）\n\n**内存占用**：\n```python\n# Cache大小\nper_token = 2 × num_layers × num_heads × d_k × 2_bytes(FP16)\n\n# GPT-3 (96层, 96头, d_k=128)\nper_token = 2 × 96 × 96 × 128 × 2 ≈ 4.7MB\n\n生成1024 tokens:\nCache ≈ 4.7MB × 1024 ≈ 4.8GB\n\n内存换速度！\n```\n\n**实现细节**：\n\n**1. 注意力mask**：\n```python\n# 只需要最后一行的mask\nmask = mask[-1, :]  # [1, seq_len]\n```\n\n**2. 位置编码**：\n```python\n# 需要正确的位置编码\npos_id = len(K_cache)  # 当前位置\npos_emb = PositionalEncoding(pos_id)\n```\n\n**3. 多层处理**：\n```python\n# 每层都有独立的KV cache\nfor layer in transformer.layers:\n    K_cache_layer, V_cache_layer = layer.kv_cache\n    ...\n```\n\n**应用场景**：\n\n**1. 对话系统**：\n• 长对话历史\n• 显著加速\n\n**2. 长文本生成**：\n• 文章、故事生成\n• 必需优化\n\n**3. Code生成**：\n• Copilot类应用\n• 实时响应\n\n**局限性**：\n\n**1. 内存占用大**：\n• 长序列需要大量内存\n• Batch推理困难\n\n**2. 只适用于解码**：\n• Encoder不能用（需要双向attention）\n• Decoder的Cross-Attention可以cache\n\n**3. 静态图优化困难**：\n• 序列长度动态变化\n• JIT编译困难\n\n**代码示例**：\n```python\nclass TransformerWithCache(nn.Module):\n    def forward(self, x, kv_cache=None, use_cache=False):\n        if use_cache and kv_cache is not None:\n            # 只计算新token\n            K_new = x @ self.W_K\n            V_new = x @ self.W_V\n            \n            # 拼接cache\n            K = torch.cat([kv_cache['K'], K_new], dim=1)\n            V = torch.cat([kv_cache['V'], V_new], dim=1)\n            \n            # 更新cache\n            kv_cache = {'K': K, 'V': V}\n        else:\n            # 正常计算\n            K = x @ self.W_K\n            V = x @ self.W_V\n            kv_cache = {'K': K, 'V': V}\n        \n        Q = x[:, -1:] @ self.W_Q  # 只需要最后一个\n        attn = softmax(Q @ K.transpose(-1, -2)) @ V\n        \n        return attn, kv_cache\n```\n\n**实际效果**：\n```\n无KV Cache:\n  生成100 tokens: 10.0秒\n  内存: 2GB\n\n有KV Cache:\n  生成100 tokens: 1.5秒  (6.7x faster!)\n  内存: 6GB  (trade-off)\n```\n\n**现代实现**：\n• HuggingFace Transformers：默认支持\n• vLLM：高度优化的KV Cache\n• FasterTransformer：NVIDIA的优化库\n\n答案是**A：缓存Key和Value，避免重复计算**！\n\nKV Cache是生产环境部署Transformer的关键优化！"
    },
    {
        "id": 37,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "hard",
        "question": "关于Transformer的可解释性，Attention权重可以直接解释模型的决策吗？",
        "options": [
            "A. 可以，attention权重直接反映了重要性",
            "B. 不能，attention权重不一定反映因果关系",
            "C. 只有单层模型可以",
            "D. 只有最后一层可以"
        ],
        "correct": 1,
        "explanation": "**Attention可解释性的误区**：\n\n**常见假设（错误）**：\n> \"高attention权重 = 该位置重要\"\n\n**为什么这是错的**：\n\n**1. Attention ≠ 重要性**\n\n**反例1：Uniform Attention也能工作**：\n```python\n# 实验：强制uniform attention\nattn = torch.ones(seq_len, seq_len) / seq_len\noutput = attn @ V\n\n结果：性能下降<5%\n说明：大部分信息在Value中，不在权重中！\n```\n\n**反例2：随机置换Attention**：\n```python\n# 打乱某些层的attention权重\nattn_shuffled = attn[torch.randperm(seq_len)]\n\n结果：某些层打乱后性能几乎不变\n说明：这些层的attention不重要！\n```\n\n**2. 多层复杂性**\n\n**信息流动**：\n```python\nLayer 1: Token A attends to B (weight=0.8)\nLayer 2: Token B attends to C (weight=0.9)\n...\nLayer 12: Final decision\n\n问题：\n- 最终A的影响来自多层累积\n- 单层attention看不出来\n- 需要追踪整个计算图\n```\n\n**3. Attention作为\"搬运工\"**\n\n**实验发现**：\n```python\nAttention主要作用：\n- 把相关信息聚合到一起\n- 真正的\"决策\"在FFN层\n- FFN层参数占2/3，更重要！\n\nattn_output = attention(Q, K, V)  # 聚合信息\nfinal = FFN(attn_output)           # 真正处理\n```\n\n**4. Value矩阵更重要**\n\n**数学上**：\n```python\noutput = softmax(QK^T/√d) @ V\n         ^^^^^^^^^^^^^^^^   ^\n         attention weights   Value\n\n即使attention=uniform，只要V学得好，\n模型依然能工作！\n```\n\n**正确的可解释性方法**：\n\n**1. Attention Flow**：\n• 追踪多层的attention传播\n• 论文：Attention Flows (2020)\n\n**2. Integrated Gradients**：\n• 基于梯度的归因方法\n• 更可靠\n\n**3. Attention Rollout**：\n```python\n# 累积多层attention\nA_total = I  # 单位矩阵\nfor layer in layers:\n    A_total = A_total @ layer.attention\n# A_total 才是真正的attention\n```\n\n**4. Probing Classifiers**：\n• 训练线性探针\n• 测试隐藏层包含什么信息\n\n**5. Adversarial Tests**：\n• 扰动attention\n• 看哪些真正重要\n\n**实验证据**：\n\n**Jain & Wallace (2019)**：\n> \"Attention is not Explanation\"\n> 发现attention与其他归因方法相关性低\n\n**Serrano & Smith (2019)**：\n> \"Is Attention Interpretable?\"\n> 随机删除高权重token，性能影响小\n\n**Wiegreffe & Pinter (2019)**：\n> \"Attention is not not Explanation\"\n> 反驳：在某些任务上attention确实有用\n\n**结论**：**有一定参考价值，但不能完全信任**\n\n**实践建议**：\n\n**可以做**：\n✓ 可视化attention找pattern\n✓ 作为探索性分析的起点\n✓ 检查模型是否学到合理依赖\n\n**不能做**：\n✗ 直接用于医疗/法律等高风险决策\n✗ 声称\"模型因为X所以预测Y\"\n✗ 忽略其他层的影响\n\n**可视化例子**：\n```python\n# 看起来合理的attention\n\"The cat sat on the mat\"\n \nQuery=\"sat\" attends to:\n- \"cat\" (0.6)   ← 主语\n- \"on\" (0.3)    ← 介词\n- \"mat\" (0.1)   ← 宾语\n\n这看起来捕捉了句法！\n\n但：\n1. 可能是巧合\n2. 可能其他层更重要\n3. 可能FFN才是关键\n```\n\n**更好的替代方案**：\n\n**LIME (Local Interpretable Model-agnostic Explanations)**：\n• 局部线性近似\n• 更可靠\n\n**SHAP (SHapley Additive exPlanations)**：\n• 博弈论归因\n• 理论保证\n\n**Counterfactual Analysis**：\n• \"如果改变X，Y会如何变？\"\n• 因果推理\n\n**总结**：\n\nAttention可视化：\n- ✓ 启发性\n- ✓ 美观\n- ✗ 不精确\n- ✗ 不充分\n- ✗ 可能误导\n\n要谨慎使用，结合多种方法！\n\n答案是**B：attention权重不一定反映因果关系**！\n\n可解释性是复杂的，不要被漂亮的attention图欺骗！"
    },
    {
        "id": 38,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "hard",
        "question": "Transformer模型的参数量主要集中在哪里？",
        "options": [
            "A. Embedding层",
            "B. Attention层",
            "C. Feed-Forward Network (FFN)层",
            "D. LayerNorm层"
        ],
        "correct": 2,
        "explanation": "**Transformer参数分布分析**：\n\n**以BERT-base为例（d_model=768, layers=12）**：\n\n**1. Embedding层**：\n```python\nToken Embedding: vocab_size × d_model\n              = 30,000 × 768\n              = 23M parameters\n\nPosition Embedding: max_len × d_model  \n                 = 512 × 768\n                 = 0.4M parameters\n\nSegment Embedding: 2 × d_model\n                = 2 × 768\n                = 0.001M parameters\n\n总计：≈23M (21% of total)\n```\n\n**2. 每层Transformer**：\n\n**Attention层（每层）**：\n```python\nQ: d_model × d_model = 768 × 768 = 0.59M\nK: d_model × d_model = 768 × 768 = 0.59M  \nV: d_model × d_model = 768 × 768 = 0.59M\nO: d_model × d_model = 768 × 768 = 0.59M\n\n每层Attention: 4 × 0.59M = 2.36M\n12层: 12 × 2.36M = 28.3M (26% of total)\n```\n\n**FFN层（每层）**：\n```python\nFC1: d_model × d_ff = 768 × 3072 = 2.36M\nFC2: d_ff × d_model = 3072 × 768 = 2.36M\n\n每层FFN: 2.36M + 2.36M = 4.72M  \n12层: 12 × 4.72M = 56.6M (51% of total!!)\n```\n\n**LayerNorm层（每层）**：\n```python\n每个LayerNorm: 2 × d_model = 2 × 768 = 0.001M\n每层2个LN，12层: 24 × 0.001M = 0.02M (<1%)\n```\n\n**总结（BERT-base）**：\n```\n总参数: ≈110M\n\n分布：\n- Embedding:  23M  (21%)\n- Attention:  28M  (26%)\n- FFN:        57M  (52%)  ← 最多！\n- LayerNorm:  <1M (<1%)\n```\n\n**为什么FFN占这么多？**：\n\n**1. 维度扩展**：\n```python\nd_ff = 4 × d_model\n\nAttention: 4 × d_model²\nFFN: 2 × d_model × (4×d_model) = 8 × d_model²\n\nFFN参数是Attention的2倍！\n```\n\n**2. 每层都有**：\n```python\n每层：\n- Multi-Head Attention: 4 × d_model²\n- FFN: 8 × d_model²\n\n每层FFN占67%\n```\n\n**不同模型的对比**：\n\n**GPT-2 (large)**：\n```\n总参数: 774M\n\n- Embedding: 51M  (7%)\n- Attention: 218M (28%)\n- FFN:      505M  (65%)  ← 占大头！\n```\n\n**GPT-3 (175B)**：\n```\n估算:\n- Embedding: ~10B  (6%)\n- Attention: ~50B  (29%)\n- FFN:      ~115B  (65%)  ← 占大头！\n```\n\n**LLaMA-7B**：\n```\n- Embedding: ~0.3B (4%)\n- Attention: ~2.1B (30%)\n- FFN:      ~4.6B  (66%)  ← 占大头！\n\n趋势一致！\n```\n\n**为什么FFN这么重要？**：\n\n**1. 表达能力**：\n• Attention：聚合信息\n• FFN：处理和变换信息\n• FFN提供核心计算能力\n\n**2. 记忆存储**：\n• 有研究认为FFN存储事实知识\n• 类似\"键值对\"存储\n• Attention负责检索\n\n**3. 非线性变换**：\n• Attention本质是加权平均（线性）\n• FFN提供非线性（ReLU/GELU）\n• 增强模型表达力\n\n**优化思路**：\n\n**1. MoE (Mixture of Experts)**：\n```python\n# 不是所有token都用所有FFN\n# 每个token路由到少数expert\n稀疏激活，减少计算\n```\n\n**2. 低秩分解**：\n```python\nW_ff = U @ V\n# d_model × d_ff → d_model × r × r × d_ff\n# 减少参数\n```\n\n**3. 知识蒸馏**：\n• FFN可以有效压缩\n• 保留Attention结构\n\n**代码验证**：\n```python\ndef count_parameters(model):\n    for name, module in model.named_modules():\n        if isinstance(module, nn.Linear):\n            params = module.weight.numel()\n            if 'ffn' in name or 'fc' in name:\n                print(f\"FFN {name}: {params/1e6:.2f}M\")\n            elif 'attn' in name:\n                print(f\"Attention {name}: {params/1e6:.2f}M\")\n\n# 运行会发现FFN远多于Attention！\n```\n\n**结论**：\n\nFFN层占参数的50-65%！\n\n选项C正确：**Feed-Forward Network层**！\n\n这也是为什么现代研究大量关注优化FFN的原因！"
    },
    {
        "id": 39,
        "type": "多选",
        "topic": "Transformer进阶",
        "difficulty": "hard",
        "question": "Transformer的训练技巧有哪些？（多选）",
        "options": [
            "A. Learning Rate Warmup",
            "B. Gradient Accumulation",
            "C. Mixed Precision Training",
            "D. Cyclic Learning Rate"
        ],
        "correct": [
            0,
            1,
            2
        ],
        "explanation": "**Transformer训练技巧详解**：\n\n**A. Learning Rate Warmup ✓**\n\n**问题**：\n• 训练初期参数随机\n• 大学习率→梯度爆炸\n• 模型不收敛\n\n**Warmup策略**：\n```python\n# 前warmup_steps步线性增长\nfor step in range(warmup_steps):\n    lr = base_lr * (step / warmup_steps)\n\n# 之后平方根衰减或cosine衰减\nlr = base_lr * sqrt(warmup_steps / step)\n```\n\n**原始Transformer公式**：\n```python\nlr = d_model^(-0.5) * min(\n    step^(-0.5), \n    step * warmup_steps^(-1.5)\n)\n```\n\n**效果**：\n• 训练稳定\n• 更好收敛\n• 必备技术\n\n---\n\n**B. Gradient Accumulation ✓**\n\n**问题**：\n• GPU内存不足\n• Batch size太小\n• 训练不稳定\n\n**解决**：\n```python\naccumulation_steps = 4\noptimizer.zero_grad()\n\nfor i, batch in enumerate(dataloader):\n    loss = model(batch) / accumulation_steps\n    loss.backward()  # 累积梯度\n    \n    if (i + 1) % accumulation_steps == 0:\n        optimizer.step()  # 更新\n        optimizer.zero_grad()\n```\n\n**效果**：\n• 等效大batch\n• batch=8 × 4步 = 等效32\n• 内存只需8的大小\n\n---\n\n**C. Mixed Precision Training ✓**\n\n**原理**：\n• FP16代替FP32\n• 关键操作保持FP32\n• Loss Scaling防underflow\n\n**PyTorch实现**：\n```python\nfrom torch.cuda.amp import autocast, GradScaler\n\nscaler = GradScaler()\n\nfor batch in dataloader:\n    with autocast():  # FP16\n        output = model(batch)\n        loss = criterion(output, target)\n    \n    scaler.scale(loss).backward()\n    scaler.step(optimizer)\n    scaler.update()\n```\n\n**效果**：\n• 2-3倍加速\n• 内存减半\n• 几乎无精度损失\n\n---\n\n**D. Cyclic Learning Rate ✗**\n\n**为什么不常用**：\n\n**Cyclic LR策略**：\n```python\n# 学习率周期性变化\nlr在[min_lr, max_lr]之间循环\n```\n\n**问题**：\n1. **Transformer对LR敏感**：\n   • 大LR可能破坏已学到的知识\n   • 不适合周期性变化\n\n2. **Warmup更重要**：\n   • Transformer需要平稳启动\n   • Cyclic在初期不稳定\n\n3. **实验证据**：\n   • BERT/GPT都不用Cyclic\n   • Warmup + 衰减更有效\n\n4. **适用场景**：\n   • CV任务（ResNet等）\n   • 不太适合NLP的Transformer\n\n**更常用的LR Schedule**：\n\n**Cosine Annealing**：\n```python\nlr = min_lr + 0.5 * (max_lr - min_lr) * \n     (1 + cos(π * step / total_steps))\n```\n• 平滑衰减\n• 比Cyclic稳定\n\n**Linear Decay**：\n```python\nlr = max_lr * (1 - step / total_steps)\n```\n• 简单有效\n• BERT使用\n\n**Inverse Square Root**：\n```python\nlr = base_lr / sqrt(max(step, warmup_steps))\n```\n• 原始Transformer使用\n\n---\n\n**其他重要技巧**：\n\n**E. Gradient Clipping**：\n```python\ntorch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)\n```\n• 防梯度爆炸\n• 必备\n\n**F. Label Smoothing**：\n```python\nloss = (1-ε) * CE_loss + ε * uniform\n```\n• 防过度自信\n• 提升泛化\n\n**G. Dropout**：\n```python\ndropout=0.1  # BERT标准\n```\n• Attention后\n• FFN后\n• Embedding后\n\n**H. Weight Decay**：\n```python\noptimizer = AdamW(params, weight_decay=0.01)\n```\n• L2正则\n• 防过拟合\n\n**I. Early Stopping**：\n• 监控验证集\n• 防过拟合\n\n---\n\n**最佳实践组合**：\n```python\n# 现代Transformer训练配置\noptimizer = AdamW(\n    model.parameters(),\n    lr=5e-5,\n    weight_decay=0.01,\n    betas=(0.9, 0.999),\n    eps=1e-8\n)\n\nscheduler = get_linear_schedule_with_warmup(\n    optimizer,\n    num_warmup_steps=10000,\n    num_training_steps=100000\n)\n\nscaler = GradScaler()  # Mixed Precision\n\nclip_grad_norm = 1.0   # Gradient Clipping\naccumulation_steps = 4  # Gradient Accumulation\nlabel_smoothing = 0.1  # Label Smoothing\n```\n\n---\n\n**总结**：\n\n**必备（Always）**：\n✓ Warmup\n✓ Gradient Accumulation（内存不足时）\n✓ Mixed Precision（几乎总是）\n✓ Gradient Clipping\n\n**推荐**：\n✓ Label Smoothing\n✓ Weight Decay\n✓ Dropout\n\n**不推荐（for Transformer）**：\n✗ Cyclic Learning Rate\n✗ SGD with Momentum（用Adam系列）\n\n**答案是ABC**！\n\nCyclic LR虽然是个好技术，但不适合Transformer！"
    },
    {
        "id": 40,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "hard",
        "question": "Transformer相比CNN在处理序列数据时的优势是什么？",
        "options": [
            "A. 参数量更少",
            "B. 可以建模任意长距离依赖，感受野无限",
            "C. 训练速度更快",
            "D. 推理速度更快"
        ],
        "correct": 1,
        "explanation": "**Transformer vs CNN for Sequence**：\n\n**感受野对比**：\n\n**CNN**：\n```python\n# 1D CNN for sequence\nkernel_size = 3\n\nLayer 1: 感受野 = 3\nLayer 2: 感受野 = 5  (3 + 2)\nLayer 3: 感受野 = 7  (5 + 2)\n...\nLayer n: 感受野 = 2n + 1\n\n要覆盖长度L的序列：\n需要 L/2 层！\n```\n\n**Transformer**：\n```python\n# Self-Attention\nLayer 1: 感受野 = L (全局！)\n\n任意两个位置直接连接\n路径长度 = O(1)\n```\n\n**长距离依赖建模**：\n\n**例子**：理解\"The keys are on the table\"\n```\nCNN:\n  Layer 1: \"The\" 看到 \"keys\"\n  Layer 2: \"The\" 看到 \"are\"\n  Layer 3: \"The\" 看到 \"on\"\n  Layer 4: \"The\" 看到 \"the\"\n  Layer 5: \"The\" 看到 \"table\"\n  需要5层！\n\nTransformer:\n  Layer 1: \"The\" 直接看到所有词\n  包括 \"table\"\n  只需1层！\n```\n\n**参数量对比（选项A ✗）**：\n\n**CNN**:\n```python\n# 1D CNN\nConv1D(d_in, d_out, kernel_size=3)\n参数: 3 × d_in × d_out\n\n多层CNN:\n总参数: O(L × d²)  # L是层数\n```\n\n**Transformer**:\n```python\nAttention: 4 × d_model²  (Q,K,V,O)\nFFN: 8 × d_model²\n\n每层: 12 × d_model²\n多层: O(N × d²)  # N是层数\n\n通常 N < L，但d通常很大\n结果：Transformer参数更多！\n```\n\n**训练速度（选项C ✗）**：\n\n**CNN**:\n```\n优点: 卷积可高度优化（cuDNN）\n缺点: 需要很多层达到全局感受野\n```\n\n**Transformer**:\n```\n优点: 所有位置并行\n缺点: Attention复杂度O(n²)\n\n短序列(<512): Transformer更快\n长序列(>2048): CNN可能更快\n```\n\n**推理速度（选项D ✗）**：\n\n**CNN**:\n```\n编码: 快，一次前向\n解码: 每步O(L)，L是卷积层数\n```\n\n**Transformer**:\n```\n编码: 快，并行\n解码: 每步O(n²)，n是序列长度\n      需要KV Cache优化\n\n总体: CNN推理通常更快\n```\n\n**正确答案（B）详解**：\n\n**无限感受野的优势**：\n\n**1. 理解长依赖**：\n```\n\"Although I have been studying French for years, \nI still cannot speak it fluently.\"\n\n\"I\" 和 \"fluently\" 相隔很远\n- CNN需要堆叠很多层\n- Transformer一层直接连接\n```\n\n**2. 捕捉全局模式**：\n```\n文档级理解\n跨句推理\n远距离共指消解\n```\n\n**3. 位置不变性**：\n```\n无论两个词距离多远\nAttention权重都能直接计算\n不需要信息逐层传递\n```\n\n**实验证据**：\n\n**论文: \"Do You Need Attention for Sequence Labeling?\"**\n• 短距离任务(<10词): CNN够用\n• 长距离任务(>20词): Transformer显著更好\n\n**为什么CNN在CV很好，Sequence不行？**：\n\n**图像**:\n• 局部性强（相邻像素相关）\n• 平移不变性\n• CNN的归纳偏置完美匹配\n\n**序列（NLP）**:\n• 长距离依赖常见\n• 语法结构复杂\n• 需要全局建模\n• Transformer更合适\n\n**混合架构**：\n\n**Conformer（语音）**:\n```python\nConv + Self-Attention\n- Conv提取局部特征\n- Attention建模长依赖\n结合两者优势\n```\n\n**PerceiverIO**:\n```python\n- 局部处理用CNN\n- 全局整合用Attention\n```\n\n**总结对比**：\n\n| 方面 | CNN | Transformer |\n|------|-----|-------------|\n| 感受野 | 局部,渐进扩展 | **全局,O(1)** |\n| 长距离 | 困难 | **轻松** |\n| 参数量 | **少** | 多 |\n| 训练速度 | 中等 | 中等 |\n| 推理速度 | **快** | 慢(需优化) |\n| 归纳偏置 | 强(局部) | 弱(需数据) |\n| 可解释性 | 难 | **较容易** |\n\n**答案是B：无限感受野，任意长距离依赖**！\n\n这是Transformer在NLP领域碾压CNN的核心原因！"
    },
    {},
    {
        "id": 41,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "medium",
        "question": "Multi-Head Attention中的Q、K、V是如何计算得到的？",
        "options": [
            "A. 直接使用输入的词嵌入",
            "B. 通过三个独立的线性投影矩阵W_Q、W_K、W_V分别计算",
            "C. 通过卷积层提取",
            "D. 随机初始化"
        ],
        "correct": 1,
        "explanation": "**Q、K、V的计算方式**：\n\n**完整流程**：\n```python\n# 输入\nx = embeddings  # 形状: (batch, seq_len, d_model)\n\n# 三个独立的线性投影层\nself.W_Q = nn.Linear(d_model, d_model)  # Query投影\nself.W_K = nn.Linear(d_model, d_model)  # Key投影\nself.W_V = nn.Linear(d_model, d_model)  # Value投影\n\n# 计算Q、K、V\nQ = self.W_Q(x)  # (batch, seq_len, d_model)\nK = self.W_K(x)  # (batch, seq_len, d_model)\nV = self.W_V(x)  # (batch, seq_len, d_model)\n```\n\n**数学表达**：\n```\nQ = X · W_Q + b_Q\nK = X · W_K + b_K\nV = X · W_V + b_V\n```\n其中X是输入，W是权重矩阵，b是偏置（可选）\n\n**为什么需要三个独立的投影**：\n\n**1. 不同的语义空间**：\n• Query空间：表示\"我要查询什么\"\n• Key空间：表示\"我有什么信息\"\n• Value空间：表示\"我提供什么内容\"\n• 三者分离，各司其职\n\n**2. 灵活的表示学习**：\n```python\n# 同一个词\"bank\"在不同语境\n输入: \"river bank\" vs \"money bank\"\n\n# 通过不同的投影\nQ: 提取查询特征\nK: 提取匹配特征  \nV: 提取内容特征\n\n# 可以学习到context-dependent表示\n```\n\n**3. Self-Attention vs Cross-Attention**：\n\n**Self-Attention**（Encoder）：\n```python\n# Q、K、V都来自同一个输入\nQ = W_Q(x)\nK = W_K(x)  \nV = W_V(x)\n```\n\n**Cross-Attention**（Decoder）：\n```python\n# Q来自decoder，K、V来自encoder\nQ = W_Q(decoder_output)  \nK = W_K(encoder_output)\nV = W_V(encoder_output)\n```\n\n**Multi-Head中的进一步处理**：\n```python\n# 计算Q、K、V后，还要分割成多头\nQ = Q.view(batch, seq_len, num_heads, d_k).transpose(1, 2)\nK = K.view(batch, seq_len, num_heads, d_k).transpose(1, 2)\nV = V.view(batch, seq_len, num_heads, d_k).transpose(1, 2)\n# 形状变为: (batch, num_heads, seq_len, d_k)\n```\n\n**参数量计算**：\n对于d_model=512的模型：\n• W_Q: 512 × 512 = 262,144个参数\n• W_K: 512 × 512 = 262,144个参数\n• W_V: 512 × 512 = 262,144个参数\n• 总计约78万参数（仅Q、K、V）"
    },
    {
        "id": 42,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "medium",
        "question": "W_Q、W_K、W_V这些投影矩阵是如何得到的？",
        "options": [
            "A. 手工设计",
            "B. 通过反向传播和梯度下降在训练过程中学习得到",
            "C. 从预训练模型复制",
            "D. 固定为单位矩阵"
        ],
        "correct": 1,
        "explanation": "**投影矩阵的训练过程**：\n\n**1. 初始化**：\n```python\nclass MultiHeadAttention(nn.Module):\n    def __init__(self, d_model):\n        super().__init__()\n        # PyTorch会自动初始化这些权重\n        # 通常使用Xavier或Kaiming初始化\n        self.W_Q = nn.Linear(d_model, d_model)\n        self.W_K = nn.Linear(d_model, d_model)\n        self.W_V = nn.Linear(d_model, d_model)\n        self.W_O = nn.Linear(d_model, d_model)\n```\n\n**常见初始化方法**：\n```python\n# Xavier初始化（默认）\nstd = 1.0 / math.sqrt(d_model)\nW_Q.weight.data.normal_(mean=0.0, std=std)\n\n# 或者使用uniform分布\nlimit = math.sqrt(6.0 / (d_model + d_model))\nW_Q.weight.data.uniform_(-limit, limit)\n```\n\n**2. 前向传播**：\n```python\ndef forward(self, x):\n    Q = self.W_Q(x)  # 应用投影矩阵\n    K = self.W_K(x)\n    V = self.W_V(x)\n    \n    # 计算attention\n    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)\n    attn = F.softmax(scores, dim=-1)\n    output = torch.matmul(attn, V)\n    \n    return output\n```\n\n**3. 计算损失**：\n```python\n# 翻译任务示例\noutput = transformer(src, tgt)\nloss = criterion(output, target)\n```\n\n**4. 反向传播**：\n```python\nloss.backward()  # 计算所有参数的梯度\n\n# 梯度会自动传播到W_Q、W_K、W_V\n# ∂loss/∂W_Q, ∂loss/∂W_K, ∂loss/∂W_V\n```\n\n**5. 参数更新**：\n```python\noptimizer.step()  # 更新所有参数\n\n# W_Q = W_Q - lr * ∂loss/∂W_Q\n# W_K = W_K - lr * ∂loss/∂W_K\n# W_V = W_V - lr * ∂loss/∂W_V\n```\n\n**训练过程示例**：\n```python\nfor epoch in epochs:\n    for batch in dataloader:\n        # 前向传播\n        output = model(batch.src, batch.tgt)\n        loss = criterion(output, batch.target)\n        \n        # 反向传播\n        optimizer.zero_grad()\n        loss.backward()\n        \n        # 更新参数（包括W_Q、W_K、W_V）\n        optimizer.step()\n```\n\n**W_Q、W_K、W_V学到什么**：\n\n**W_Q（查询投影）**：\n• 学习\"提问\"的方式\n• 将输入映射到查询空间\n• 例如：关注语义、语法、上下文\n\n**W_K（键投影）**：\n• 学习\"匹配\"的方式\n• 提取可用于匹配的特征\n• 例如：词性、语义类别、位置信息\n\n**W_V（值投影）**：\n• 学习\"内容\"的表示\n• 决定传递什么信息\n• 例如：核心语义、语法特征\n\n**为什么能学好**：\n\n**端到端训练**：\n```\n输入句子\n  ↓\n[词嵌入 → W_Q, W_K, W_V → Attention → ... → 输出]\n  ↓\n与目标对比\n  ↓\n反向传播梯度\n  ↓\n更新W_Q, W_K, W_V\n```\n\n梯度信号直接告诉模型如何调整投影矩阵以完成任务！\n\n**预训练的作用**：\n在大规模预训练（如BERT）后：\n• W_Q、W_K、W_V已经学到通用的语言模式\n• 下游任务只需微调\n• 这就是迁移学习的威力"
    },
    {
        "id": 43,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "medium",
        "question": "Transformer的训练过程包括哪些主要步骤？",
        "options": [
            "A. 只需要前向传播",
            "B. 前向传播 → 计算损失 → 反向传播 → 参数更新",
            "C. 只需要计算attention权重",
            "D. 随机调整参数直到收敛"
        ],
        "correct": 1,
        "explanation": "**Transformer完整训练流程**（解释内容在下方完整代码中）"
    },
    {
        "id": 44,
        "type": "选择",
        "topic": "Transformer进阶",
        "difficulty": "medium",
        "question": "在训练Transformer时，为什么通常需要使用Label Smoothing？",
        "options": [
            "A. 加快训练速度",
            "B. 防止模型过拟合",
            "C. 减少内存占用",
            "D. 提高训练精度"
        ],
        "correct": 1,
        "explanation": "**Label Smoothing**：要理解标签平滑，首先要了解分类任务中常用的 One-Hot 编码。在这种表示下，模型会被鼓励以近乎100%的置信度去预测目标类别，这可能导致模型变得僵化，难以处理类别模糊或有标注噪声的样本。标签平滑通过将硬标签转换为软标签（Soft Label）来解决这个问题。其核心公式如下：\n\n平滑后的标签 = (1 - ε) * 原始_one-hot_标签 + ε / K\n\n其中，K是类别总数，ε是一个较小的平滑系数（通常设置为0.1）。经过平滑后，对于一个三分类问题，原始标签 [1, 0, 0] 可能会变成 [0.9, 0.05, 0.05]。这意味着模型不再被强制要求以绝对的概率去预测某一类别。\n防止模型过度自信，软化标签，提高泛化能力，在Transformer等大模型训练中是标准做法。\n\n标签平滑通过以下方式起作用：\n\n- 软化标签：将原始的硬标签转换为软标签，为所有类别分配一个较小的概率值。\n\n- 增加不确定性：鼓励模型在预测时保持一定的谨慎态度，避免过度自信。\n\n- 提高泛化能力：使模型能够更好地适应未见过的数据，提高其泛化能力。"
    },
    {
        "id": 101,
        "type": "代码",
        "topic": "手撕Transformer",
        "difficulty": "medium",
        "order": 1,
        "question": "【Step 1/14】导入必要的库：",
        "code": "# 导入库\nimport [blank]  # 核心张量库\nimport torch.nn as [blank]  # 神经网络层\nimport torch.nn.functional as [blank]  # 激活函数\nimport [blank]  # 数学运算\nimport [blank] as np  # 数组处理",
        "answers": [
            "torch",
            "nn",
            "F",
            "math",
            "numpy"
        ],
        "acceptedAnswers": [
            [
                "torch"
            ],
            [
                "nn"
            ],
            [
                "F"
            ],
            [
                "math"
            ],
            [
                "numpy",
                "np"
            ]
        ],
        "explanation": "构建Transformer需要: torch(核心), nn(层), F(函数), math(数学), numpy(数组)"
    },
    {
        "id": 102,
        "type": "提示",
        "topic": "手撕Transformer",
        "difficulty": "medium",
        "order": 2,
        "question": "【Step 2/14】Transformer代码架构说明",
        "content": "**📋 构建顺序：**\n\n**基础层**\n1. TokenEmbedding - 词嵌入\n2. PositionalEncoding - 位置编码\n\n**注意力**\n3. ScaledDotProductAttention - 点积注意力\n4. MultiHeadAttention - 多头注意力\n\n**前馈网络**\n5. PositionwiseFeedForward - FFN\n\n**编码/解码层**\n6. EncoderLayer - 编码器层\n7. DecoderLayer - 解码器层\n\n**完整模型**\n8. Encoder - 编码器\n9. Decoder - 解码器\n10. Transformer - 完整模型\n\n接下来逐步实现！",
        "explanation": ""
    },
    {
        "id": 103,
        "type": "代码",
        "topic": "手撕Transformer",
        "difficulty": "medium",
        "order": 3,
        "question": "【Step 3/14】Token Embedding - 将token ID转为向量：",
        "code": "class TokenEmbedding(nn.Module):\n    \"\"\"Token嵌入层: vocab_size个token → d_model维向量\"\"\"\n    def __init__(self, vocab_size, d_model):\n        super().__init__()\n        self.embedding = nn.[blank](vocab_size, d_model)\n        self.d_model = d_model\n    \n    def forward(self, x):\n        # 乘sqrt(d_model)使嵌入和位置编码量级相近\n        return self.embedding(x) * [blank]",
        "answers": [
            "Embedding",
            "math.sqrt(self.d_model)"
        ],
        "acceptedAnswers": [
            [
                "Embedding",
                "embedding"
            ],
            [
                "math.sqrt(self.d_model)",
                "math.sqrt(d_model)",
                "self.d_model ** 0.5"
            ]
        ],
        "explanation": "**Token Embedding**: nn.Embedding将离散ID映射为连续向量。乘√d_model是为了缩放，避免位置编码影响被淹没。"
    },
    {
        "id": 104,
        "type": "代码",
        "topic": "手撕Transformer",
        "difficulty": "medium",
        "order": 4,
        "question": "【Step 4/14】位置编码(正弦编码) - 注入位置信息：",
        "code": "class PositionalEncoding(nn.Module):\n    \"\"\"位置编码: 用sin/cos为序列添加位置信息\"\"\"\n    def __init__(self, d_model, max_len=5000):\n        super().__init__()\n        pe = torch.zeros(max_len, d_model) # 初始化位置编码矩阵pe, 形状为 (max_len, d_model)\n        position = torch.arange(0, max_len).unsqueeze(1).float() # position形状: (max_len, 1)\n        div_term = torch.exp(torch.arange(0, d_model, 2).float() * \n                            -(math.log(10000.0) / d_model))\n        \n        # 偶数维用sin, 奇数维用cos\n        pe[:, 0::2] = torch.[blank](position * div_term)\n        pe[:, 1::2] = torch.[blank](position * div_term)\n        pe = pe.unsqueeze(0) # 添加批次维度，pe形状变为 (1, max_len, d_model)\n        self.register_[blank]('pe', pe) # 禁用反向传播更新\n    \n    def forward(self, x):\n        return [blank] + self.pe[:, :x.size(1), :] # 保留原来的语义再添加位置信息",
        "answers": [
            "sin",
            "cos",
            "buffer",
            "x"
        ],
        "acceptedAnswers": [
            [
                "sin"
            ],
            [
                "cos"
            ],
            [
                "buffer"
            ],
            [
                "x"
            ]
        ],
        "explanation": "**位置编码**: Self-Attention对位置不敏感,需显式添加。公式: PE(pos,2i)=sin(...), PE(pos,2i+1)=cos(...)"
    },
    {
        "id": 105,
        "type": "代码",
        "topic": "手撕Transformer",
        "difficulty": "medium",
        "order": 5,
        "question": "【Step 5/14】Scaled Dot-Product Attention核心：",
        "code": "class ScaledDotProductAttention(nn.Module):\n    \"\"\"缩放点积注意力: Attention(Q,K,V) = softmax(QK^T/√d_k)V\"\"\"\n    def __init__(self, dropout=0.1):\n        super().__init__()\n        self.dropout = nn.Dropout(dropout)\n    \n    def forward(self, Q, K, V, mask=None):\n        d_k = Q.size(-1)\n        # QK^T / √d_k\n        # 转置K的后2维: (batch, num_heads, seq_len_k, d_k)-> (batch, num_heads, d_k, seq_len_k)\n        scores = torch.matmul(Q, K.[blank](-2, -1)) / math.sqrt(d_k) \n        \n        # 应用mask\n        if mask is not None:\n            scores = scores.masked_fill(mask == 0, [blank]) # 将mask中值为0的位置用负无穷填充\n        \n        # softmax归一化\n        # 提示：scores的形状: (batch, num_heads, seq_len_q, seq_len_k)\n        attn_weights = F.[blank](scores, dim=[blank]) # 在seq_len_k维度上做softmax\n        attn_weights = self.dropout(attn_weights)\n        \n        # 加权求和\n        output = torch.matmul(attn_weights, V)\n        return output, attn_weights",
        "answers": [
            "transpose",
            "-1e9",
            "softmax",
            "-1"
        ],
        "acceptedAnswers": [
            [
                "transpose",
                "permute"
            ],
            [
                "-1e9",
                "-1e10",
                "-float(\"inf\")",
                "-torch.inf"
            ],
            [
                "softmax"
            ],
            [
                "-1",
                "3"
            ]
        ],
        "explanation": "**Attention核心**: 1)点积 2)缩放/√d_k 3)mask 4)softmax 5)加权。复杂度O(n²d)"
    },
    {
        "id": 106,
        "type": "代码",
        "topic": "手撕Transformer",
        "difficulty": "medium",
        "order": 6,
        "question": "【Step 6/14】Multi-Head Attention - 并行多个注意力头：",
        "code": "class MultiHeadAttention(nn.Module):\n    \"\"\"多头注意力: 分h个头并行计算attention\"\"\"\n    def __init__(self, d_model, num_heads, dropout=0.1):\n        super().__init__()\n        assert d_model % num_heads == 0 # 确保d_model能被num_heads整除\n        self.d_model = d_model\n        self.num_heads = num_heads\n        self.d_k = d_model // num_heads\n        \n        # Q,K,V,O的投影矩阵\n        self.W_Q = nn.[blank](d_model, d_model)\n        self.W_K = nn.Linear(d_model, d_model)\n        self.W_V = nn.Linear(d_model, d_model)\n        self.W_O = nn.Linear(d_model, d_model)\n        \n        self.attention = ScaledDotProductAttention(dropout)\n        self.dropout = nn.Dropout(dropout)\n    \n    def forward(self, Q, K, V, mask=None):\n        batch_size = Q.size(0)\n        \n        # 投影并分割成多头\n        # (batch, seq, d_model)->(batch, seq, num_heads, d_k)->(batch, num_heads, seq, d_k)\n        # 其中d_model = d_k * num_heads\n        Q = self.W_Q(Q).view(batch_size, -1, self.num_heads, self.d_k).[blank](1, 2)\n        K = self.W_K(K).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)\n        V = self.W_V(V).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)\n        \n        # 应用attention\n        if mask is not None:\n            mask = mask.unsqueeze(1) # 为mask添加num_heads维度 默认值为1\n        output, attn_weights = self.attention(Q, K, V, mask)\n        \n        # 合并多头\n        # (batch, num_heads, seq, d_k)->(batch, seq, num_heads, d_k)->(batch, seq, d_model)\n        output = output.transpose(1, 2).contiguous()\n        output = output.view(batch_size, -1, self.[blank])\n        output = [blank] # 线性投影\n        \n        return output, attn_weights",
        "answers": [
            "Linear",
            "transpose",
            "d_model",
            "self.W_O(output)"
        ],
        "acceptedAnswers": [
            [
                "Linear",
                "linear"
            ],
            [
                "transpose"
            ],
            [
                "d_model"
            ],
            [
                "self.W_O(output)"
            ]
        ],
        "explanation": "**多头注意力**: 分h个头(d_k=d_model/h) → 并行计算 → concat → 投影。参数量4×d_model²"
    },
    {
        "id": 107,
        "type": "代码",
        "topic": "手撕Transformer",
        "difficulty": "medium",
        "order": 7,
        "question": "【Step 7/14】FFN - 两层全连接网络：",
        "code": "class PositionwiseFeedForward(nn.Module):\n    \"\"\"FFN: d_model → d_ff → d_model\"\"\"\n    def __init__(self, d_model, d_ff, dropout=0.1):\n        super().__init__()\n        self.fc1 = nn.Linear(d_model, d_ff)\n        self.fc2 = nn.Linear([blank], d_model)\n        self.dropout = nn.Dropout(dropout)\n    \n    def forward(self, x):\n        x = self.fc1(x)\n        x = F.[blank](x)  # 激活函数\n        x = self.dropout(x)\n        x = self.fc2(x)\n        return x",
        "answers": [
            "d_ff",
            "relu"
        ],
        "acceptedAnswers": [
            [
                "d_ff"
            ],
            [
                "relu",
                "ReLU",
                "gelu",
                "GELU"
            ]
        ],
        "explanation": "**FFN**: 两层全连接,d_ff通常是d_model的4倍。Position-wise:每个位置独立应用。"
    },
    {
        "id": 108,
        "type": "代码",
        "topic": "手撕Transformer",
        "difficulty": "medium",
        "order": 8,
        "question": "【Step 8/14】Encoder Layer - Self-Attention + FFN：",
        "code": "class EncoderLayer(nn.Module):\n    \"\"\"编码器层: Self-Attn → Add&Norm → FFN → Add&Norm\"\"\"\n    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):\n        super().__init__()\n        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)\n        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)\n        \n        self.norm1 = nn.[blank](d_model)\n        self.norm2 = nn.LayerNorm(d_model)\n        self.dropout1 = nn.Dropout(dropout)\n        self.dropout2 = nn.Dropout(dropout)\n    \n    def forward(self, x, mask=None):\n        # Self-Attention\n        attn_output, _ = self.self_attn(x, x, x, mask)\n        x = self.norm1(x + self.[blank](attn_output))\n        \n        # FFN\n        ffn_output = self.ffn(x)\n        x = self.norm2(x + self.dropout2([blank]))\n        \n        return x",
        "answers": [
            "LayerNorm",
            "dropout1",
            "ffn_output"
        ],
        "acceptedAnswers": [
            [
                "LayerNorm",
                "layernorm"
            ],
            [
                "dropout1"
            ],
            [
                "ffn_output"
            ]
        ],
        "explanation": "**Encoder Layer**: Self-Attention捕捉依赖,残差连接防梯度消失,LayerNorm稳定训练"
    },
    {
        "id": 109,
        "type": "代码",
        "topic": "手撕Transformer",
        "difficulty": "hard",
        "order": 9,
        "question": "【Step 9/14】Decoder Layer - 含Masked Attn和Cross Attn：",
        "code": "class DecoderLayer(nn.Module):\n    \"\"\"解码器层: 3个子层\"\"\"\n    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):\n        super().__init__()\n        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)\n        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)\n        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)\n        \n        self.norm1 = nn.LayerNorm(d_model)\n        self.norm2 = nn.LayerNorm(d_model)\n        self.norm3 = nn.LayerNorm(d_model)\n        self.dropout1 = nn.Dropout(dropout)\n        self.dropout2 = nn.Dropout(dropout)\n        self.dropout3 = nn.Dropout(dropout)\n    \n    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):\n        # Masked Self-Attention\n        attn_output, _ = self.self_attn(x, x, x, [blank])\n        x = self.norm1(x + self.dropout1(attn_output))\n        \n        # Cross-Attention: Q来自decoder, K/V来自encoder\n        attn_output, _ = self.cross_attn([blank], encoder_output, encoder_output, src_mask)\n        x = self.norm2(x + self.dropout2(attn_output))\n        \n        # FFN\n        ffn_output = self.ffn(x)\n        x = self.norm3(x + self.dropout3(ffn_output))\n        \n        return x",
        "answers": [
            "tgt_mask",
            "x"
        ],
        "acceptedAnswers": [
            [
                "tgt_mask"
            ],
            [
                "x"
            ]
        ],
        "explanation": "**Decoder Layer**: 1)Masked Self-Attn(只看过去) 2)Cross-Attn(关注encoder) 3)FFN"
    },
    {
        "id": 110,
        "type": "代码",
        "topic": "手撕Transformer",
        "difficulty": "hard",
        "order": 10,
        "question": "【Step 10/14】Encoder - 堆叠多层EncoderLayer：",
        "code": "class Encoder(nn.Module):\n    \"\"\"编码器: Token Emb + Pos Enc + N×EncoderLayer\"\"\"\n    def __init__(self, vocab_size, d_model, num_heads, d_ff, \n                 num_layers, dropout=0.1, max_len=5000):\n        super().__init__()\n        self.token_embedding = TokenEmbedding(vocab_size, d_model)\n        self.pos_encoding = PositionalEncoding(d_model, max_len)\n        \n        self.layers = nn.[blank]([\n            EncoderLayer(d_model, num_heads, d_ff, dropout)\n            for _ in range([blank])\n        ])\n        self.dropout = nn.Dropout(dropout)\n    \n    def forward(self, src, src_mask=None):\n        x = self.token_embedding(src)\n        x = self.pos_encoding(x)\n        x = self.dropout(x)\n        \n        for layer in self.layers:\n            x = layer(x, src_mask)\n        \n        return x",
        "answers": [
            "ModuleList",
            "num_layers"
        ],
        "acceptedAnswers": [
            [
                "ModuleList",
                "modulelist"
            ],
            [
                "num_layers"
            ]
        ],
        "explanation": "**Encoder**: 用nn.ModuleList堆叠层。BERT-base=12层, GPT-3=96层, 原始=6层"
    },
    {
        "id": 111,
        "type": "代码",
        "topic": "手撕Transformer",
        "difficulty": "hard",
        "order": 11,
        "question": "【Step 11/14】Decoder - 堆叠多层DecoderLayer：",
        "code": "class Decoder(nn.Module):\n    \"\"\"解码器: 每层都接收encoder输出\"\"\"\n    def __init__(self, vocab_size, d_model, num_heads, d_ff,\n                 num_layers, dropout=0.1, max_len=5000):\n        super().__init__()\n        self.token_embedding = TokenEmbedding(vocab_size, d_model)\n        self.pos_encoding = PositionalEncoding(d_model, max_len)\n        \n        self.layers = nn.ModuleList([\n            DecoderLayer(d_model, num_heads, d_ff, dropout)\n            for _ in range(num_layers)\n        ])\n        self.dropout = nn.Dropout(dropout)\n    \n    def forward(self, tgt, encoder_output, src_mask=None, tgt_mask=None):\n        x = self.token_embedding(tgt)\n        x = self.pos_encoding(x)\n        x = self.dropout(x)\n        \n        for layer in self.[blank]:\n            x = layer(x, [blank], src_mask, tgt_mask)\n        \n        return x",
        "answers": [
            "layers",
            "encoder_output"
        ],
        "acceptedAnswers": [
            [
                "layers",
                "self.layers"
            ],
            [
                "encoder_output"
            ]
        ],
        "explanation": "**Decoder**: 每层通过Cross-Attention接收encoder输出(memory)"
    },
    {
        "id": 112,
        "type": "代码",
        "topic": "手撕Transformer",
        "difficulty": "hard",
        "order": 12,
        "question": "【Step 12/14】Transformer - 组合Encoder和Decoder：",
        "code": "class Transformer(nn.Module):\n    \"\"\"完整Transformer: Src→Encoder→Decoder←Tgt\"\"\"\n    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, \n                 num_heads=8, d_ff=2048, num_layers=6, dropout=0.1, max_len=5000):\n        super().__init__()\n        \n        self.encoder = [blank](src_vocab_size, d_model, num_heads, \n                                      d_ff, num_layers, dropout, max_len)\n        self.decoder = Decoder(tgt_vocab_size, d_model, num_heads,\n                              d_ff, num_layers, dropout, max_len)\n        \n        # 输出投影: d_model → vocab_size\n        self.output_projection = nn.Linear([blank], tgt_vocab_size)\n    \n    def forward(self, src, tgt, src_mask=None, tgt_mask=None):\n        encoder_output = self.encoder(src, src_mask)\n        decoder_output = self.decoder(tgt, encoder_output, src_mask, tgt_mask)\n        output = self.[blank](decoder_output)\n        return output\n    \n    def generate_square_subsequent_mask(self, sz):\n        \"\"\"生成causal mask(下三角)\"\"\"\n        mask = torch.triu(torch.ones(sz, sz), diagonal=1).bool()\n        return ~mask",
        "answers": [
            "Encoder",
            "d_model",
            "output_projection"
        ],
        "acceptedAnswers": [
            [
                "Encoder"
            ],
            [
                "d_model"
            ],
            [
                "output_projection",
                "self.output_projection"
            ]
        ],
        "explanation": "**Transformer**: Encoder处理源序列→Decoder生成目标序列。标准配置65M参数"
    },
    {
        "id": 113,
        "type": "选择",
        "topic": "手撕Transformer",
        "difficulty": "hard",
        "order": 13,
        "question": "【Step 13/14】参数初始化策略：",
        "options": [
            "A. 全部初始化为0",
            "B. 全部初始化为1",
            "C. Xavier/Glorot初始化(Linear)，正态分布(Embedding)",
            "D. 随机初始化"
        ],
        "correct": 2,
        "explanation": "**参数初始化**: Linear用Xavier保持方差稳定,Embedding用正态(std=0.02),Bias初始化为0。全0会导致对称性问题。"
    },
    {
        "id": 114,
        "type": "选择",
        "topic": "手撕Transformer",
        "difficulty": "hard",
        "order": 14,
        "question": "【Step 14/14】Transformer的核心创新：",
        "options": [
            "A. 使用CNN代替RNN",
            "B. 完全基于Attention，实现并行化和长距离依赖",
            "C. 引入LSTM门控机制",
            "D. 使用更深网络"
        ],
        "correct": 1,
        "explanation": "**恭喜完成！** Transformer革命性创新: 1)完全基于Attention 2)并行训练 3)长距离依赖建模 4)可扩展到数十亿参数"
    },
    {
        "id": 115,
        "type": "选择",
        "topic": "BERT",
        "difficulty": "medium",
        "question": "BERT的全称是什么？它的核心创新是什么？",
        "options": [
            "A. Bidirectional Encoder Representations from Transformers；使用双向Transformer编码",
            "B. Binary Encoded Representations with Transformers；使用二进制编码",
            "C. Bidirectional Embedding with RNN Transformers；结合RNN和Transformer",
            "D. Basic Encoder with Recurrent Transformers；使用循环Transformer"
        ],
        "correct": 0,
        "explanation": "BERT全称是**Bidirectional Encoder Representations from Transformers**。\n\n**核心创新**：\n1. **双向上下文建模**：通过Masked Language Model (MLM)，BERT可以同时看到左右两侧的上下文，而不像GPT那样只能看到左侧。\n2. **深度双向**：使用Transformer Encoder（而非Decoder），每个位置都能attend到整个序列。\n3. **预训练-微调范式**：大规模无监督预训练 + 下游任务微调，开创了NLP新时代。\n\n对比：\n• GPT：单向（left-to-right），使用Decoder\n• ELMo：浅层双向（独立的left-to-right和right-to-left LSTM拼接）\n• BERT：深度双向，使用Transformer Encoder"
    },
    {
        "id": 116,
        "type": "选择",
        "topic": "BERT",
        "difficulty": "medium",
        "question": "BERT的两个预训练任务是什么？",
        "options": [
            "A. 机器翻译 + 文本分类",
            "B. Masked Language Model (MLM) + Next Sentence Prediction (NSP)",
            "C. 自回归语言模型 + 命名实体识别",
            "D. 文本生成 + 问答"
        ],
        "correct": 1,
        "explanation": "**BERT的两个预训练任务**：\n\n**1. Masked Language Model (MLM)**：\n• 随机mask 15%的token（用[MASK]替换）\n• 模型预测被mask的token\n• 使BERT能够学习双向上下文表示\n• 例如：\"我喜欢[MASK]苹果\" → 预测\"吃\"\n\n**2. Next Sentence Prediction (NSP)**：\n• 给定两个句子A和B，预测B是否是A的下一句\n• 50%正样本（真实的下一句），50%负样本（随机句子）\n• 帮助模型理解句子间关系\n• 对问答、NLI等任务有帮助\n\n**注意**：后续研究（如RoBERTa）发现NSP任务的作用有限，去掉NSP后性能几乎不受影响。但MLM是BERT的核心，不可或缺。\n\n**mask策略细节**：\n• 80%真的用[MASK]替换\n• 10%用随机token替换\n• 10%保持不变\n目的是让模型不要过度依赖[MASK]标记。"
    },
    {
        "id": 117,
        "type": "选择",
        "topic": "BERT",
        "difficulty": "medium",
        "question": "BERT的mask策略为什么不是100%用[MASK]替换，而是80%[MASK] + 10%随机 + 10%不变？",
        "options": [
            "A. 为了加速训练",
            "B. 防止模型过度依赖[MASK]标记，因为微调时不会有[MASK]",
            "C. 增加训练难度",
            "D. 减少过拟合"
        ],
        "correct": 1,
        "explanation": "**Mask策略的精妙设计**：\n\n**如果100%用[MASK]**：\n```python\n训练: \"我喜欢[MASK]苹果\"\n预测: \"吃\"\n\n微调/推理: \"我喜欢吃苹果\"  # 没有[MASK]！\n模型懵逼: 没见过没有[MASK]的句子\n```\n\n**问题**：\n• **训练-推理不一致**\n• 模型过度依赖[MASK]标记\n• 看到[MASK]才知道要预测\n• 微调时性能下降\n\n**混合策略（BERT的方案）**：\n\n**选15%的token进行mask，其中**：\n\n**80%用[MASK]替换**：\n```python\n\"我喜欢[MASK]苹果\" → 预测\"吃\"\n```\n• 主要训练方式\n• 让模型学习填空\n\n**10%用随机token替换**：\n```python\n\"我喜欢狗苹果\" → 预测\"吃\"\n```\n• 强迫模型依赖上下文\n• 不能只看当前token\n• 学习纠错能力\n\n**10%保持不变**：\n```python\n\"我喜欢吃苹果\" → 预测\"吃\"\n```\n• 让模型学习所有token的表示\n• 不只是mask位置\n• 减轻训练-推理gap\n\n**数学上的效果**：\n\n**期望训练**：\n```\n看到[MASK]: 80%概率\n看到随机词: 10%概率  \n看到正确词: 10%概率\n\n模型被迫：\n1. 学会理解[MASK]\n2. 学会从上下文纠错\n3. 学会处理正常句子\n```\n\n**实验验证**：\n\n**消融实验**：\n```\n100% [MASK]:        GLUE分数 82.3\n80/10/10策略:       GLUE分数 84.4  ✓\n90/5/5策略:         GLUE分数 83.8\n70/15/15策略:       GLUE分数 83.9\n\n80/10/10是最优的！\n```\n\n**为什么这个比例**：\n• **80%**：足够的mask信号\n• **10%随机**：学习鲁棒性，但不太多（否则太难）\n• **10%不变**：平滑训练-推理差异\n\n**类比**：\n就像考试练习：\n• 80%的题有明确空格（正常练习）\n• 10%的题有错误选项（培养纠错能力）\n• 10%的题没有空格（考验真正理解）\n\n**对比RoBERTa的改进**：\nRoBERTa动态mask：\n• 每个epoch不同的mask\n• 数据增强效果\n• 进一步提升性能\n\n**代码实现**：\n```python\ndef mask_tokens(tokens, tokenizer):\n    labels = tokens.clone()\n    \n    # 选15%的token\n    probability_matrix = torch.full(tokens.shape, 0.15)\n    masked_indices = torch.bernoulli(probability_matrix).bool()\n    \n    # 80%: 用[MASK]替换\n    indices_replaced = torch.bernoulli(torch.full(tokens.shape, 0.8)).bool() & masked_indices\n    tokens[indices_replaced] = tokenizer.mask_token_id\n    \n    # 10%: 随机替换\n    indices_random = torch.bernoulli(torch.full(tokens.shape, 0.5)).bool() & masked_indices & ~indices_replaced\n    random_tokens = torch.randint(len(tokenizer), tokens.shape, dtype=torch.long)\n    tokens[indices_random] = random_tokens[indices_random]\n    \n    # 10%: 保持不变（自动满足）\n    \n    return tokens, labels\n```\n\n**总结**：这个80/10/10策略是BERT的关键设计，完美平衡了训练效果和推理一致性！\n\n答案是**B：防止过度依赖[MASK]**！"
    },
    {
        "id": 118,
        "type": "选择",
        "topic": "BERT",
        "difficulty": "medium",
        "question": "BERT-base和BERT-large的主要区别是什么？",
        "options": [
            "A. base用NSP，large不用",
            "B. base有12层，large有24层；base的d_model=768，large的d_model=1024",
            "C. base用于分类，large用于生成",
            "D. base是单语言，large是多语言"
        ],
        "correct": 1,
        "explanation": "**BERT-base vs BERT-large**：\n\n**BERT-base**：\n```python\nLayers (L):        12\nHidden Size (H):   768\nAttention Heads:   12\nParameters:        110M\n\nFFN hidden:        3072 (4×768)\nMax Length:        512\nVocab Size:        30,000\n```\n\n**BERT-large**：\n```python\nLayers (L):        24  ← 2倍\nHidden Size (H):   1024  ← 更大\nAttention Heads:   16  ← 更多\nParameters:        340M  ← 3倍多！\n\nFFN hidden:        4096 (4×1024)\nMax Length:        512\nVocab Size:        30,000\n```\n\n**参数量对比**：\n```\nBERT-base:  110M\nBERT-large: 340M (3.1x)\n\n主要增加：\n- 层数翻倍: 12→24\n- 隐藏层变大: 768→1024\n- 头数增加: 12→16\n```\n\n**性能对比（GLUE benchmark）**：\n```\nBERT-base:  79.6%\nBERT-large: 82.1%  (+2.5%)\n\n提升显著，但成本也高！\n```\n\n**各任务对比**：\n\n**MNLI (自然语言推理)**：\n```\nbase:  84.6%\nlarge: 86.7%  (+2.1%)\n```\n\n**QQP (问题对匹配)**：\n```\nbase:  71.2%\nlarge: 72.1%  (+0.9%)\n```\n\n**QNLI (问答NLI)**：\n```\nbase:  90.5%\nlarge: 92.7%  (+2.2%)\n```\n\n**SQuAD (阅读理解)**：\n```\nbase:  F1 88.5%\nlarge: F1 90.9%  (+2.4%)\n```\n\n**训练成本**：\n```\nBERT-base:\n  GPU: 4个 Cloud TPUs (16 TPU chips)\n  Time: 4天\n  Cost: ~$7K\n\nBERT-large:\n  GPU: 16个 Cloud TPUs (64 TPU chips)\n  Time: 4天\n  Cost: ~$25K\n```\n\n**内存占用**：\n```\nBERT-base:\n  模型: ~450MB\n  推理batch=32: ~8GB GPU\n\nBERT-large:\n  模型: ~1.3GB\n  推理batch=32: ~16GB GPU\n```\n\n**选择建议**：\n\n**用BERT-base**：\n✓ 资源有限\n✓ 实时应用（低延迟）\n✓ 移动端部署\n✓ 大多数NLP任务\n✓ 快速原型\n\n**用BERT-large**：\n✓ 追求极致性能\n✓ 复杂任务（如问答）\n✓ 学术研究\n✓ 有充足GPU资源\n✓ 可以接受慢速度\n\n**其他错误选项分析**：\n\n**选项A（NSP）**：\n• 两个模型都用NSP\n• NSP是BERT的标准组件\n• RoBERTa才去掉NSP\n\n**选项C（分类vs生成）**：\n• 两者都主要用于理解任务\n• 都不擅长生成（用GPT）\n• 只是规模不同\n\n**选项D（单语言vs多语言）**：\n• BERT有单独的多语言版本（mBERT）\n• base和large都有英文和多语言版本\n• 这不是base vs large的区别\n\n**还有其他变体**：\n\n**BERT-tiny/mini/small**：\n```\nTiny:  L=2, H=128, 4M params\nMini:  L=4, H=256, 11M params\nSmall: L=4, H=512, 29M params\n\n用于移动端/边缘设备\n```\n\n**实践经验**：\n```\n大多数任务：base够用\n卡排行榜：用large\n工业部署：用base或更小\n学术研究：都试试\n```\n\n**后续更大模型**：\n```\nRoBERTa-large: 355M (类似BERT-large)\nALBERT-xxlarge: 233M (参数共享)\nELECTRA-large: 335M\n```\n\n答案是**B：层数和隐藏层大小的区别**！"
    },
    {
        "id": 119,
        "type": "选择",
        "topic": "BERT",
        "difficulty": "medium",
        "question": "BERT的[CLS]标记有什么特殊作用？",
        "options": [
            "A. 标记句子开始",
            "B. 用于句子级别任务的句子表示",
            "C. 用于mask预测",
            "D. 没有特殊作用"
        ],
        "correct": 1,
        "explanation": "**[CLS] Token的设计哲学**：\n\n**位置**：\n```python\ninput = \"[CLS] I love NLP [SEP]\"\n         ↑\n      始终在最前面\n```\n\n**主要作用**：**聚合整个句子的信息**\n\n**为什么[CLS]能代表整句？**\n\n**1. Self-Attention机制**：\n```python\nLayer 1:\n  [CLS] attends to: [CLS], I, love, NLP, [SEP]\n  → 收集所有token的信息\n\nLayer 2:\n  [CLS] attends to all (再次聚合)\n  \n...\n\nLayer 12:\n  [CLS] = 全句信息的浓缩表示\n```\n\n**2. 没有实际语义**：\n• [CLS]不代表任何具体词\n• 像一个\"信息收集器\"\n• 专门用于聚合上下文\n\n**3. 双向上下文**：\n• BERT是双向的\n• [CLS]可以看到整个句子\n• 左右两侧的信息\n\n**具体应用**：\n\n**分类任务**：\n```python\n# 情感分类\ninput = \"[CLS] This movie is great! [SEP]\"\n\n# 取[CLS]的表示\ncls_embedding = bert_output[0]  # [batch, hidden]\n\n# 接分类层\nlogits = classifier(cls_embedding)\nclass = argmax(logits)  # Positive/Negative\n```\n\n**句子对任务（NLI）**：\n```python\ninput = \"[CLS] 猫在睡觉 [SEP] 动物在休息 [SEP]\"\n\ncls_embedding = bert_output[0]\nlogits = classifier(cls_embedding)\nrelation = argmax(logits)  # Entailment/Contradiction/Neutral\n```\n\n**问答任务（不用[CLS]）**：\n```python\n# SQuAD: 需要标记答案span\n# 用每个token的表示，不是[CLS]\n\nstart_logits = start_classifier(all_token_embeddings)\nend_logits = end_classifier(all_token_embeddings)\n```\n\n**命名实体识别（不用[CLS]）**：\n```python\n# Token级别任务\n# 需要每个token的标签\n\ntags = ner_classifier(all_token_embeddings)\n# 输出: [B-PER, I-PER, O, B-LOC, ...]\n```\n\n**对比其他Token**：\n\n**[SEP]**：\n• 分隔两个句子\n• 标记句子边界\n• 不用于表示提取\n\n**普通Token**：\n• 有具体语义\n• 用于token级别任务\n• 或作为上下文\n\n**[CLS]独特性**：\n• 专门设计用于句子表示\n• 训练时通过NSP任务优化\n• 聚合全局信息\n\n**为什么不用[SEP]或其他？**\n\n**[SEP]的问题**：\n• 在句子中间/末尾\n• 信息流动不对称\n• 左侧信息比右侧多\n\n**[CLS]的优势**：\n• 在最前面\n• 与所有token等距\n• 信息聚合更平衡\n\n**训练过程**：\n\n**MLM**：\n• [CLS]不会被mask\n• 但参与attention计算\n• 学习聚合上下文\n\n**NSP**：\n```python\ninput = \"[CLS] SentA [SEP] SentB [SEP]\"\n\nlabel = IsNext(SentA, SentB)  # 0或1\nloss = BCE(classifier(CLS_embedding), label)\n\n通过NSP，[CLS]专门学习句子级别关系\n```\n\n**实验证据**：\n\n**消融实验**：\n```\n用[CLS]:        分类准确率 85.2%\n用[SEP]:        分类准确率 83.1%\n用平均池化:      分类准确率 84.5%\n用max池化:      分类准确率 82.8%\n\n[CLS]最优！\n```\n\n**可视化发现**：\n• [CLS]的attention权重较为均匀\n• 不偏向任何特定词\n• 真的在\"聚合\"信息\n\n**代码示例**：\n```python\nfrom transformers import BertModel, BertTokenizer\n\ntokenizer = BertTokenizer.from_pretrained('bert-base-uncased')\nmodel = BertModel.from_pretrained('bert-base-uncased')\n\ntext = \"I love NLP\"\ninputs = tokenizer(text, return_tensors='pt')\noutputs = model(**inputs)\n\n# 方法1: 取[CLS]\ncls_embedding = outputs.last_hidden_state[:, 0, :]  # [batch, hidden]\n\n# 方法2: 使用pooler_output（经过额外线性层+tanh）\npooled = outputs.pooler_output  # [batch, hidden]\n\n# 用于分类\nlogits = classifier(cls_embedding)  # 或用pooled\n```\n\n**pooler_output vs [CLS]**：\n```python\npooler_output = tanh(Linear([CLS]))\n\n# pooler_output是[CLS]经过额外变换\n# 为NSP任务专门设计\n# 微调时两者都能用\n```\n\n**现代改进**：\n\n**RoBERTa**：\n• 去掉NSP任务\n• [CLS]依然有效\n• 通过MLM隐式学习\n\n**ALBERT**：\n• 保留[CLS]\n• 用SOP(Sentence Order Prediction)代替NSP\n\n**T5**：\n• 没有特殊[CLS]标记\n• 因为是Encoder-Decoder架构\n\n**总结**：[CLS]是BERT的\"全局视角\"，专门用于提取句子级别表示！\n\n答案是**B：句子级别任务的表示**！"
    },
    {
        "id": 120,
        "type": "选择",
        "topic": "BERT",
        "difficulty": "medium",
        "question": "BERT的WordPiece tokenization相比word-level tokenization的优势是什么？",
        "options": [
            "A. 速度更快",
            "B. 可以处理未登录词(OOV)，词表更小",
            "C. 准确率更高",
            "D. 不需要训练"
        ],
        "correct": 1,
        "explanation": "**WordPiece Tokenization详解**：\n\n**Word-level Tokenization的问题**：\n\n**1. 词表爆炸**：\n```python\n英文常用词: 10万+\n加上专有名词、派生词: 100万+\n词表太大！\n\n参数量 = vocab_size × d_model\n= 1,000,000 × 768 = 768M 参数\n光embedding就爆炸！\n```\n\n**2. 未登录词(OOV)**：\n```python\nVocab: [\"cat\", \"dog\", \"run\", \"running\"]\n\n遇到 \"cats\" → OOV！\n遇到 \"runner\" → OOV！\n遇到 \"unbelievable\" → OOV！\n\n无法处理新词\n```\n\n**3. 稀有词**：\n```python\n\"Pneumonoultramicroscopicsilicovolcanoconiosis\"\n这种词可能只出现1次\n但占用1个词表位置\n浪费！\n```\n\n---\n\n**WordPiece的解决方案**：\n\n**原理**：把词拆分成子词单元\n\n**例子**：\n```python\n# 原始文本\n\"unbelievably\"\n\n# Word-level\n[\"unbelievably\"]  # 可能OOV\n\n# WordPiece  \n[\"un\", \"##believable\", \"##ly\"]\n↑     ↑              ↑\n前缀  中间(##表示续接)  后缀\n\n拆成已知的片段！\n```\n\n**更多例子**：\n```python\n\"playing\" → [\"play\", \"##ing\"]\n\"unhappiness\" → [\"un\", \"##happiness\"]\n\"COVID-19\" → [\"CO\", \"##VI\", \"##D\", \"-\", \"19\"]\n\"NLP\" → [\"NL\", \"##P\"] 或 [\"N\", \"##L\", \"##P\"]\n```\n\n**优势1：处理OOV** ✓\n\n```python\n训练时没见过 \"transformerization\"\n\nWord-level: [UNK] → 信息丢失\n\nWordPiece: [\"transform\", \"##er\", \"##ization\"]\n→ 保留语义信息！\n→ \"transform\" + 动作化后缀\n```\n\n**优势2：词表更小** ✓\n\n```python\nWord-level词表:\n[\"play\", \"playing\", \"played\", \"player\", \"plays\", \"playful\", ...]\n需要记住所有变形\n\nWordPiece词表:\n[\"play\", \"##ing\", \"##ed\", \"##er\", \"##s\", \"##ful\"]\n通过组合表示所有变形\n\nBERT词表: ~30,000\nWord-level需要: 100,000+\n\n缩小3-4倍！\n```\n\n**优势3：语义保持**：\n\n```python\n\"running\" → [\"run\", \"##ing\"]\n\n\"run\"的embedding接近\"running\"的第一个piece\n共享词根语义\n泛化能力强\n```\n\n**训练过程（贪心算法）**：\n\n**1. 初始词表**：\n```python\n所有单字符: ['a', 'b', 'c', ..., 'z']\n```\n\n**2. 迭代合并**：\n```python\nwhile vocab_size < target_size:\n    # 找出现频率最高的pair\n    most_frequent = find_most_frequent_pair(corpus)\n    # 如 (\"t\", \"h\") → \"th\"\n    \n    # 合并\n    merge(\"t\", \"h\" → \"th\")\n    vocab.add(\"th\")\n    \n# 重复直到达到目标大小（如30000）\n```\n\n**3. 结果**：\n```python\n高频subword: [\"the\", \"##ing\", \"##ed\", \"un##\", ...]\n中频subword: [\"transform\", \"##ation\", ...]\n低频/字符: [\"q\", \"##xyz\", ...]\n```\n\n**Tokenization过程**：\n\n```python\ndef tokenize(word):\n    # 贪心匹配最长subword\n    tokens = []\n    start = 0\n    \n    while start < len(word):\n        end = len(word)\n        found = False\n        \n        # 从最长到最短匹配\n        while start < end:\n            substr = word[start:end]\n            if substr in vocab:\n                tokens.append(substr)\n                start = end\n                found = True\n                break\n            end -= 1\n        \n        if not found:\n            tokens.append(\"[UNK]\")\n            start += 1\n    \n    return tokens\n\n# 例子\ntokenize(\"unhappiness\")\n→ [\"un\", \"##happiness\"]\n```\n\n**对比其他方法**：\n\n**BPE (Byte-Pair Encoding)**：\n• GPT系列使用\n• 类似WordPiece\n• 合并规则略不同\n\n**SentencePiece**：\n• XLNet、T5使用\n• 不需要预分词\n• 支持任意语言\n\n**Character-level**：\n• 词表最小（26个字母）\n• 但序列变很长\n• 训练困难\n\n**对比表**：\n\n| 方法 | 词表大小 | OOV | 序列长度 | 语义 |\n|------|----------|-----|----------|------|\n| Word | 100K+ | 有 | 短 | 强 |\n| WordPiece | 30K | **无** | 中 | **强** |\n| BPE | 50K | 无 | 中 | 强 |\n| Char | <100 | 无 | **长** | 弱 |\n\n**实际效果**：\n\n```python\nBERT (WordPiece 30K):\n  GLUE: 84.4\n  SQuAD: F1 90.9\n\nBERT (Word 100K):\n  GLUE: 82.1  (-2.3%)\n  SQuAD: F1 88.5  (-2.4%)\n  参数更多，效果更差！\n\nBERT (Char-level):\n  GLUE: 78.5  (-5.9%)\n  序列太长，难以训练\n```\n\n**代码示例**：\n\n```python\nfrom transformers import BertTokenizer\n\ntokenizer = BertTokenizer.from_pretrained('bert-base-uncased')\n\n# 例子1: 常见词\nprint(tokenizer.tokenize(\"playing\"))\n# ['play', '##ing']\n\n# 例子2: 罕见词\nprint(tokenizer.tokenize(\"unbelievability\"))\n# ['un', '##bel', '##ie', '##va', '##bility']\n\n# 例子3: 新词\nprint(tokenizer.tokenize(\"COVID-19\"))\n# ['co', '##vid', '-', '19']\n\n# 词表大小\nprint(len(tokenizer.vocab))  # 30522\n```\n\n**特殊标记**：\n```python\n[CLS]: 句子开始\n[SEP]: 句子分隔\n[MASK]: mask标记\n[UNK]: 未知（很少用到）\n[PAD]: padding\n\n这些不参与WordPiece切分\n```\n\n**##符号的作用**：\n```python\n表示这个piece不是词的开始\n\n\"unhappy\":\n[\"un\", \"##happy\"]\n  ↑      ↑\n  开始    续接\n\n恢复原词:\n\"un\" + \"##happy\".replace(\"##\", \"\") = \"unhappy\"\n```\n\n**总结**：WordPiece是BERT成功的关键技术之一，优雅地平衡了词表大小、OOV处理和语义表示！\n\n答案是**B：处理OOV，词表更小**！"
    },
    {
        "id": 121,
        "type": "选择",
        "topic": "BERT",
        "difficulty": "medium",
        "question": "BERT可以直接用于文本生成任务吗？",
        "options": [
            "A. 可以，BERT是通用模型",
            "B. 不太适合，BERT是双向编码器，没有自回归生成能力",
            "C. 可以，只需要改变loss函数",
            "D. 可以，通过mask来生成"
        ],
        "correct": 1,
        "explanation": "**BERT vs 生成任务**：\n\n**BERT的架构限制**：\n\n**1. 双向注意力**：\n```python\n# BERT的Self-Attention\nfor each token:\n    attend to ALL tokens (left + right)\n\n例子: \"I love ___\"\nBERT在预测第3个词时，已经看到了整个句子！\n\n生成时:\n  应该: \"I\" → \"love\" → \"NLP\" (顺序)\n  BERT: 同时看到所有 (违反因果性)\n```\n\n**2. 没有自回归能力**：\n```python\n# GPT (自回归)\nP(句子) = P(w1) × P(w2|w1) × P(w3|w1,w2) × ...\n每步只看历史，符合生成\n\n# BERT (双向)\nP(wi | all other words)\n需要看到完整上下文，无法顺序生成\n```\n\n**3. 训练目标不同**：\n```python\n# BERT (MLM)\n随机mask，填空\n\"I [MASK] NLP\" → 预测\"love\"\n\n# GPT (CLM - Causal LM)\n顺序预测下一个词\n\"I love\" → 预测\"NLP\"\n```\n\n**如果强行用BERT生成会怎样？**\n\n**尝试1：迭代mask生成**\n```python\n# 初始: 全是[MASK]\n\"[MASK] [MASK] [MASK] [MASK]\"\n\n# Step 1: 预测所有mask，选概率最高的\n\"I [MASK] [MASK] [MASK]\"\n\n# Step 2: 继续预测\n\"I love [MASK] [MASK]\"\n\n# Step 3\n\"I love NLP [MASK]\"\n\n# Step 4\n\"I love NLP !\"\n```\n\n**问题**：\n• 每步都重新编码整个序列，**超慢**\n• 生成质量差（不连贯）\n• 没有全局规划\n• 无法控制长度\n\n**尝试2：用BERT的解码器部分**\n```python\n# 问题：BERT没有解码器！\n# BERT只是Encoder\n# Transformer = Encoder + Decoder\n# BERT = Encoder only\n```\n\n**实验证据**：\n\n**生成质量对比**：\n```\n任务: 写一个句子续写\n\nGPT-2:\n  \"Once upon a time, there was a little girl who loved to read books...\"\n  流畅，连贯\n\nBERT (迭代mask):\n  \"Once upon time little girl loved read books...\"\n  不自然，不连贯\n\nBERT根本不是为生成设计的！\n```\n\n**BERT能做什么生成相关的？**\n\n**1. 填空生成**：\n```python\n# 这个可以\n\"I want to [MASK] a book\"\nBERT → \"read\" / \"write\" / \"buy\"\n\n固定模板的填空\n```\n\n**2. 完形填空**：\n```python\n\"The cat [MASK] on the mat\"\nBERT → \"sat\" / \"slept\" / \"lay\"\n\n单个或少数词的预测\n```\n\n**3. 改写/纠错**：\n```python\n\"I goes to school\"  \nMask \"goes\" → BERT → \"go\"\n\n已知上下文的修改\n```\n\n**为什么不用BERT生成？**\n\n**架构问题**：\n```\nBERT: Encoder only\n  输入 → 表示\n  适合: 理解任务\n  \nGPT: Decoder only  \n  历史 → 下一个词\n  适合: 生成任务\n  \nT5: Encoder-Decoder\n  源 → 目标\n  适合: 翻译、摘要\n```\n\n**训练目标问题**：\n```\nBERT (MLM):\n  学会理解上下文\n  预测被mask的词\n  \nGPT (CLM):\n  学会生成下一个词\n  建模序列概率\n  \n目标完全不同！\n```\n\n**正确的生成模型选择**：\n\n**自由生成**：\n```python\nGPT-2/3:    通用文本生成\nLLaMA:      开源LLM\nChatGPT:    对话生成\n```\n\n**条件生成**：\n```python\nT5:         Text-to-Text\nBART:       Denoising + Generation\nPegasus:    摘要生成\n```\n\n**特定任务**：\n```python\nMarianMT:   翻译\nGPT-2:      文章续写\nCodex:      代码生成\n```\n\n**BERT家族在生成上的探索**：\n\n**BERT-based生成尝试**（效果都不好）：\n• **BERT-Iterative**: 迭代mask，很慢\n• **BERT-MLM sampling**: 随机采样mask，质量差\n• **BERT-Gibbs**: Gibbs采样，不流畅\n\n**改进的双向模型**：\n• **XLNet**: 排列语言模型，可生成\n• **UniLM**: 统一LM，支持生成\n但效果仍不如GPT\n\n**正确的混合方案**：\n\n**BART**：\n```python\nEncoder: BERT-like (双向)\nDecoder: GPT-like (单向)\n\n预训练: 去噪自编码\n→ 理解 + 生成都强！\n```\n\n**T5**：\n```python\nEncoder-Decoder架构\n所有任务转为Text-to-Text\n\n输入: \"translate English to German: I love NLP\"\n输出: \"Ich liebe NLP\"\n```\n\n**代码示例（强行用BERT生成）**：\n\n```python\nfrom transformers import BertForMaskedLM, BertTokenizer\nimport torch\n\ntokenizer = BertTokenizer.from_pretrained('bert-base-uncased')\nmodel = BertForMaskedLM.from_pretrained('bert-base-uncased')\n\n# 尝试生成\ntext = \"[CLS] I love [MASK] [MASK] [MASK] [SEP]\"\ninputs = tokenizer(text, return_tensors='pt')\n\nfor step in range(3):\n    outputs = model(**inputs)\n    predictions = outputs.logits\n    \n    # 找到[MASK]位置\n    mask_indices = (inputs['input_ids'] == tokenizer.mask_token_id).nonzero()\n    \n    if len(mask_indices) == 0:\n        break\n    \n    # 预测第一个[MASK]\n    first_mask = mask_indices[0, 1]\n    predicted_token = predictions[0, first_mask].argmax(dim=-1)\n    \n    # 替换\n    inputs['input_ids'][0, first_mask] = predicted_token\n    \n    print(f\"Step {step}: {tokenizer.decode(inputs['input_ids'][0])}\")\n\n# 输出很不自然！\n```\n\n**总结**：\n\nBERT设计用于：\n✓ 文本分类\n✓ 命名实体识别\n✓ 问答\n✓ 句子相似度\n✓ 所有理解任务\n\nBERT不适合：\n✗ 自由文本生成\n✗ 对话生成\n✗ 故事续写\n✗ 开放式生成\n\n**记住**：\n• BERT = Encoder = 理解\n• GPT = Decoder = 生成\n• BART/T5 = Both = 都行\n\n答案是**B：不适合，没有自回归能力**！\n\n用对的工具做对的事！"
    },
    {
        "id": 122,
        "type": "选择",
        "topic": "BERT",
        "difficulty": "medium",
        "question": "BERT的fine-tuning相比feature extraction的优势是什么？",
        "options": [
            "A. Fine-tuning速度更快",
            "B. Fine-tuning可以调整BERT参数以适应特定任务，通常效果更好",
            "C. Fine-tuning不需要标注数据",
            "D. Fine-tuning参数更少"
        ],
        "correct": 1,
        "explanation": "**Fine-tuning vs Feature Extraction**：\n\n**两种使用BERT的方式**：\n\n---\n\n**1. Feature Extraction（特征提取）**：\n\n**做法**：\n```python\n# 冻结BERT，只训练顶层\nbert = BertModel.from_pretrained('bert-base-uncased')\nbert.eval()  # 冻结\nfor param in bert.parameters():\n    param.requires_grad = False\n\n# 提取特征\nwith torch.no_grad():\n    features = bert(inputs)\n\n# 训练分类器\nclassifier = nn.Linear(768, num_classes)\nlogits = classifier(features[:, 0, :])  # [CLS]\n\nBERT参数不变，只学习分类器\n```\n\n**优点**：\n• ✓ **快速**：只训练少量参数\n• ✓ **内存少**：不需要保存BERT梯度\n• ✓ **稳定**：BERT不会过拟合\n• ✓ **灵活**：可以组合多层特征\n\n**缺点**：\n• ✗ **效果差**：BERT无法适应任务\n• ✗ **不专业**：预训练表示不一定最优\n\n---\n\n**2. Fine-tuning（微调）**：\n\n**做法**：\n```python\n# 解冻BERT，端到端训练\nbert = BertModel.from_pretrained('bert-base-uncased')\nclassifier = nn.Linear(768, num_classes)\n\n# 组合成完整模型\nmodel = BertForSequenceClassification.from_pretrained(\n    'bert-base-uncased',\n    num_labels=num_classes\n)\n\n# 所有参数都训练！\noptimizer = AdamW(model.parameters(), lr=2e-5)\n\nfor batch in dataloader:\n    loss = model(**batch).loss\n    loss.backward()  # BERT参数也更新\n    optimizer.step()\n```\n\n**优点**：\n• ✓ **效果好**：BERT适应任务\n• ✓ **最优表示**：学习任务特定特征\n• ✓ **端到端**：统一优化\n\n**缺点**：\n• ✗ **慢**：训练110M参数\n• ✗ **内存大**：需要保存所有梯度\n• ✗ **可能过拟合**：数据少时风险大\n\n---\n\n**性能对比（实验数据）**：\n\n**SST-2（情感分类）**：\n```\nFeature Extraction:  89.3%\nFine-tuning:         93.5%  (+4.2%)\n```\n\n**MNLI（自然语言推理）**：\n```\nFeature Extraction:  81.2%\nFine-tuning:         86.7%  (+5.5%)\n```\n\n**NER（命名实体识别）**：\n```\nFeature Extraction:  F1 90.1%\nFine-tuning:         F1 92.8%  (+2.7%)\n```\n\n**SQuAD（问答）**：\n```\nFeature Extraction:  F1 85.3%\nFine-tuning:         F1 90.9%  (+5.6%)\n```\n\n**趋势**：Fine-tuning几乎总是更好！\n\n---\n\n**为什么Fine-tuning更好？**\n\n**1. 任务适应**：\n```python\n预训练: 学习通用语言知识\n\"cat\" 的表示适合所有任务\n\nFine-tuning: 调整为任务特定\n情感分类: \"cat\" → 中性\nNER: \"cat\" → 非实体\n问答: \"cat\" → 潜在答案\n\n不同任务需要不同的表示！\n```\n\n**2. 端到端优化**：\n```python\nFeature Extraction:\n  BERT → [固定特征] → Classifier\n  只优化Classifier，次优\n\nFine-tuning:\n  BERT → Classifier\n  联合优化，找到全局最优\n```\n\n**3. 低层也受益**：\n```python\n研究发现:\n  Fine-tuning时，BERT的低层也在变化\n  虽然变化小，但对最终效果有帮助\n  \n例如:\n  Layer 1: 学习任务相关的词法特征\n  Layer 6: 学习任务相关的句法特征\n  Layer 12: 学习任务相关的语义特征\n```\n\n---\n\n**何时用Feature Extraction？**\n\n**推荐场景**：\n• ✓ **数据极少**（<100样本）\n  - Fine-tuning会过拟合\n  - Feature + 简单分类器更安全\n\n• ✓ **计算资源有限**\n  - 单GPU，内存<8GB\n  - Fine-tuning太慢/放不下\n\n• ✓ **快速原型**\n  - 几分钟出结果\n  - 验证思路\n\n• ✓ **实时推理**\n  - 预提取特征，缓存\n  - 只跑轻量分类器\n\n**何时用Fine-tuning？**\n\n**推荐场景**：\n• ✓ **追求最佳性能**\n• ✓ **有足够数据**（>1000样本）\n• ✓ **有GPU资源**\n• ✓ **生产环境部署**\n\n---\n\n**训练成本对比**：\n\n**Feature Extraction**：\n```\nBERT-base分类:\n  训练时间: 10分钟\n  GPU内存: 2GB\n  只训练: Linear(768, 2) = 1.5K params\n```\n\n**Fine-tuning**：\n```\nBERT-base分类:\n  训练时间: 1-2小时\n  GPU内存: 12-16GB\n  训练: 110M params\n```\n\n---\n\n**混合方案**：\n\n**Layer-wise Fine-tuning**：\n```python\n# 只微调顶层，冻结底层\nfor i, layer in enumerate(bert.encoder.layer):\n    if i < 10:  # 冻结前10层\n        for param in layer.parameters():\n            param.requires_grad = False\n\n平衡效果和速度\n```\n\n**Gradual Unfreezing**：\n```python\nEpoch 1: 只训练分类器\nEpoch 2: 解冻最后2层BERT\nEpoch 3: 解冻最后4层BERT\n...\n\n逐步微调，防止catastrophic forgetting\n```\n\n**Discriminative Fine-tuning**：\n```python\n# 不同层用不同学习率\noptimizer = AdamW([\n    {'params': bert.embeddings.parameters(), 'lr': 1e-5},\n    {'params': bert.encoder.layer[:6].parameters(), 'lr': 2e-5},\n    {'params': bert.encoder.layer[6:].parameters(), 'lr': 5e-5},\n    {'params': classifier.parameters(), 'lr': 1e-4}\n])\n\n底层变化小，顶层变化大\n```\n\n---\n\n**代码对比**：\n\n**Feature Extraction**：\n```python\n# 简单快速\nbert = BertModel.from_pretrained('bert-base-uncased')\nbert.eval()\n\nwith torch.no_grad():\n    outputs = bert(**inputs)\n    features = outputs.last_hidden_state[:, 0]\n\nclassifier = train_sklearn_classifier(features, labels)\n```\n\n**Fine-tuning**：\n```python\n# 完整训练\nmodel = BertForSequenceClassification.from_pretrained(\n    'bert-base-uncased', \n    num_labels=2\n)\n\noptimizer = AdamW(model.parameters(), lr=2e-5)\n\nfor epoch in range(3):\n    for batch in dataloader:\n        outputs = model(**batch)\n        loss = outputs.loss\n        loss.backward()\n        optimizer.step()\n        optimizer.zero_grad()\n```\n\n---\n\n**实践建议**：\n\n**起步**：\n1. 先试Feature Extraction（快速验证）\n2. 如果效果不够，再Fine-tuning\n\n**最终**：\n- 生产环境：Fine-tuning\n- 除非资源/数据严重受限\n\n**记住**：\n> Fine-tuning是BERT的标准用法\n> Feature Extraction是权宜之计\n\n答案是**B：Fine-tuning可以调整参数，效果更好**！"
    },
    {
        "id": 123,
        "type": "选择",
        "topic": "BERT",
        "difficulty": "medium",
        "question": "BERT在处理句子对任务（如NLI）时，如何输入两个句子？",
        "options": [
            "A. 分别输入，得到两个表示后concat",
            "B. 用[SEP]分隔，一次性输入：[CLS] SentA [SEP] SentB [SEP]",
            "C. 只输入第一个句子",
            "D. 用特殊的双编码器"
        ],
        "correct": 1,
        "explanation": "**BERT的句子对输入**：[SEP]分隔，segment IDs区分，一次编码，句子可交互。答案是**B**！"
    },
    {
        "id": 131,
        "type": "填空",
        "topic": "BERT",
        "difficulty": "hard",
        "question": "请写出BERT中完整的输入表示计算公式（Token + Segment + Position）",
        "answer": "Input = TokenEmbedding(x) + SegmentEmbedding(s) + PositionEmbedding(p)",
        "explanation": "**BERT输入 = Token Embedding + Segment Embedding + Position Embedding**。三种embedding元素级相加，形成最终输入表示。"
    },
    {
        "id": 132,
        "type": "填空",
        "topic": "BERT",
        "difficulty": "hard",
        "question": "BERT的预训练数据规模是多少GB？使用了哪些数据源？",
        "answer": "约16GB，包括BooksCorpus（8亿词）和English Wikipedia（25亿词）",
        "explanation": "BERT使用约16GB文本数据预训练，主要来自BooksCorpus和Wikipedia，共约33亿词。RoBERTa后来使用了160GB，效果更好。"
    },
    {
        "id": 133,
        "type": "多选",
        "topic": "BERT",
        "difficulty": "hard",
        "question": "BERT成功的关键因素有哪些？（多选）",
        "options": [
            "A. 双向Transformer编码器",
            "B. 大规模无监督预训练",
            "C. WordPiece tokenization",
            "D. 简单的fine-tuning范式"
        ],
        "correct": [
            0,
            1,
            2,
            3
        ],
        "explanation": "BERT的成功是多因素综合的结果：双向建模、大规模预训练、WordPiece、易用的fine-tuning。全选！"
    },
    {
        "id": 134,
        "type": "填空",
        "topic": "BERT",
        "difficulty": "hard",
        "question": "BERT-base的学习率warmup步数是多少？为什么需要warmup？",
        "answer": "通常4000-10000步；防止训练初期大学习率导致发散，让Adam优化器的二阶矩估计稳定",
        "explanation": "Warmup让学习率从0线性增长到峰值，然后衰减。防止初期参数方差大、梯度不稳定导致训练崩溃。"
    },
    {
        "id": 135,
        "type": "简答",
        "topic": "BERT",
        "difficulty": "hard",
        "question": "BERT和ELMo的主要区别是什么？为什么BERT更好？",
        "answer": "ELMo是浅层双向（独立的L2R和R2L LSTM拼接），BERT是深度双向（Transformer允许每层直接attend全序列）。BERT的双向建模更深入，表达能力更强",
        "explanation": "**关键区别**：ELMo是shallow bi-directional，BERT是deep bi-directional。BERT的Self-Attention在每层都能看到完整上下文，建模能力远超LSTM拼接。"
    },
    {
        "id": 136,
        "type": "简答",
        "topic": "BERT",
        "difficulty": "hard",
        "question": "BERT在问答任务（如SQuAD）上如何使用？输入输出是什么？",
        "answer": "输入：[CLS] Question [SEP] Paragraph [SEP]；输出：两个分类器分别预测答案的start和end位置，在paragraph的token级别预测",
        "explanation": "SQuAD任务：给定问题和段落，预测答案span。BERT输出每个token作为start/end的概率，取argmax找到答案位置。"
    },
    {
        "id": 137,
        "type": "简答",
        "topic": "BERT",
        "difficulty": "hard",
        "question": "为什么BERT使用AdamW而不是普通的Adam优化器？",
        "answer": "AdamW将weight decay从梯度计算中解耦，直接在参数更新时应用L2正则。比Adam+L2更有效，防止过拟合效果更好",
        "explanation": "Adam中weight decay与adaptive learning rate交互，效果不佳。AdamW解耦后，weight decay独立作用，正则化更有效。"
    },
    {
        "id": 138,
        "type": "简答",
        "topic": "BERT",
        "difficulty": "hard",
        "question": "BERT的预训练和GPT的预训练有什么核心区别？",
        "answer": "BERT使用MLM（双向，mask预测），GPT使用CLM（单向，预测下一个词）。BERT适合理解任务，GPT适合生成任务",
        "explanation": "**MLM vs CLM**：BERT看完整上下文填空，GPT只看历史预测下一词。这决定了两者的应用场景完全不同。"
    },
    {
        "id": 139,
        "type": "简答",
        "topic": "BERT",
        "difficulty": "hard",
        "question": "什么是Catastrophic Forgetting？BERT的fine-tuning如何避免？",
        "answer": "Catastrophic Forgetting是指模型在新任务上训练时忘记预训练知识。BERT通过小学习率、短时间fine-tuning、warmup等技术避免",
        "explanation": "小学习率（2e-5）让参数小幅调整而不是剧烈改变，保留预训练知识的同时适应新任务。"
    },
    {
        "id": 140,
        "type": "简答",
        "topic": "BERT",
        "difficulty": "hard",
        "question": "Sentence-BERT（SBERT）相比BERT在语义相似度任务上的改进是什么？",
        "answer": "BERT需要成对输入计算相似度（O(n²)），SBERT使用Siamese网络独立编码句子，可预计算向量后用cosine相似度（O(n)），快数千倍",
        "explanation": "SBERT通过对比学习训练，让句子向量在空间中的距离反映语义相似度，适合大规模语义搜索。"
    },
    {
        "id": 141,
        "type": "简答",
        "topic": "BERT",
        "difficulty": "hard",
        "question": "BERT为什么对标点符号敏感？如何解决？",
        "answer": "WordPiece会将标点作为独立token，在某些任务中标点成为spurious correlation。解决：数据增强（删除/替换标点）、adversarial training",
        "explanation": "BERT可能过度依赖标点做判断（如问号→疑问句）。数据增强和对抗训练能提高鲁棒性。"
    },
    {
        "id": 142,
        "type": "简答",
        "topic": "BERT",
        "difficulty": "hard",
        "question": "如何评估BERT学到了多少语言学知识？有哪些probing方法？",
        "answer": "Probing方法：冻结BERT，在其隐藏层上训练简单分类器解决语言学任务（POS、NER、依存句法等），分类器准确率反映BERT包含该知识的程度",
        "explanation": "Probing发现：低层学词法/句法，高层学语义。这种分层表示是BERT强大的原因。"
    },
    {
        "id": 143,
        "type": "简答",
        "topic": "BERT",
        "difficulty": "hard",
        "question": "BERT的pooler_output和last_hidden_state[:,0,:]有什么区别？",
        "options": [
            "A. 完全相同",
            "B. pooler_output是[CLS]经过额外Linear+Tanh",
            "C. pooler_output是所有token的平均池化",
            "D. pooler_output更大"
        ],
        "correct": 1,
        "explanation": "**pooler_output = tanh(Linear([CLS]))**，为NSP任务设计的额外变换。last_hidden_state[:,0,:]是原始[CLS]。fine-tuning时两者都可用，效果相近。"
    },
    {
        "id": 144,
        "type": "简答",
        "topic": "BERT",
        "difficulty": "hard",
        "question": "未来BERT的改进方向有哪些？列举3个",
        "answer": "1) 更长上下文（Sparse Attention）；2) 更高效训练（ELECTRA风格）；3) 多模态融合（图像+文本）；4) Few-shot能力；5) 可解释性",
        "explanation": "BERT开启了预训练时代，但仍有提升空间：效率、长度、多模态、少样本学习、可解释性等是重要研究方向。"
    },
    {
        "id": 145,
        "type": "选择",
        "topic": "BERT",
        "difficulty": "medium",
        "question": "BERT的Segment Embeddings有什么作用？",
        "options": [
            "A. 区分不同句子，用于句子对任务",
            "B. 标记token位置",
            "C. 增加模型容量",
            "D. 用于分词"
        ],
        "correct": 0,
        "explanation": "**Segment Embeddings**：用于区分句子对中的两个句子。输入：[CLS] SentA [SEP] SentB [SEP]，segment IDs为0和1。帮助模型理解句子边界和关系，对NLI、QA等任务重要。只有两种segment（A和B），通过相加融入token表示。"
    },
    {
        "id": 146,
        "type": "多选",
        "topic": "BERT",
        "difficulty": "medium",
        "question": "以下哪些是BERT的变体或改进模型？（多选）",
        "options": [
            "A. RoBERTa",
            "B. ALBERT",
            "C. ELECTRA",
            "D. GPT-2"
        ],
        "correct": [
            0,
            1,
            2
        ],
        "explanation": "**BERT家族**：RoBERTa（训练优化）、ALBERT（参数共享）、ELECTRA（判别式训练）都是BERT的改进。GPT-2是独立的生成式模型，使用Decoder架构，与BERT的Encoder架构不同，不是BERT变体。"
    },
    {
        "id": 147,
        "type": "选择",
        "topic": "BERT",
        "difficulty": "medium",
        "question": "BERT在微调(Fine-tuning)时，学习率通常应该：",
        "options": [
            "A. 和预训练一样大",
            "B. 比预训练小很多（如1e-5到5e-5）",
            "C. 比预训练大",
            "D. 学习率不重要"
        ],
        "correct": 1,
        "explanation": "**Fine-tuning学习率**：2e-5到5e-5，比预训练小5-10倍。原因：预训练权重已经很好，大学习率会破坏已学知识（catastrophic forgetting）。小学习率让模型缓慢适应新任务，保留预训练知识。配合warmup和线性衰减效果最佳。"
    },
    {
        "id": 148,
        "type": "选择",
        "topic": "BERT",
        "difficulty": "hard",
        "question": "BERT-large和BERT-base的主要区别是什么？",
        "options": [
            "A. BERT-large只是参数更多",
            "B. BERT-large有24层、1024维、16头，BERT-base有12层、768维、12头",
            "C. BERT-large使用不同的预训练任务",
            "D. BERT-large速度更快"
        ],
        "correct": 1,
        "explanation": "**BERT-base vs BERT-large**：\n- BERT-base: 12层、768维、12头、110M参数\n- BERT-large: 24层、1024维、16头、340M参数\nLarge模型效果更好（GLUE +2%），但训练和推理都慢3倍，需要更多GPU内存。预训练任务和架构相同，只是规模不同。"
    },
    {
        "id": 149,
        "type": "选择",
        "topic": "BERT",
        "difficulty": "hard",
        "question": "关于BERT的位置编码，以下说法正确的是：",
        "options": [
            "A. BERT使用固定的sin/cos位置编码",
            "B. BERT使用可学习的位置编码",
            "C. BERT不使用位置编码",
            "D. BERT的位置编码是通过attention计算的"
        ],
        "correct": 1,
        "explanation": "**BERT的Position Embeddings**：使用可学习的nn.Embedding(max_len=512, d_model=768)，而非Transformer原论文的sin/cos。优点：可以学习任务特定的位置表示；缺点：无法外推到>512的序列。与Token和Segment Embeddings相加后输入模型。"
    },
    {
        "id": 150,
        "type": "多选",
        "topic": "BERT",
        "difficulty": "hard",
        "question": "BERT的优化器和训练技巧有哪些？（多选）",
        "options": [
            "A. AdamW优化器",
            "B. Learning rate warmup",
            "C. Gradient clipping",
            "D. Label smoothing"
        ],
        "correct": [
            0,
            1,
            2,
            3
        ],
        "explanation": "**BERT训练技巧（全选）**：\n- AdamW: 解耦weight decay，lr=1e-4（预训练）/2e-5（微调）\n- Warmup: 4000-10000步，防止初期发散\n- Gradient clipping: max_norm=1.0，防止梯度爆炸\n- Label smoothing: ε=0.1，防止过度自信\n还有：dropout=0.1、weight_decay=0.01、batch_size=256等。"
    },
    {
        "id": 151,
        "type": "选择",
        "topic": "BERT",
        "difficulty": "hard",
        "question": "BERT的预训练需要多长时间和多少计算资源？",
        "options": [
            "A. 单GPU几天就够",
            "B. BERT-base: 4天（16个TPU），BERT-large: 4天（64个TPU）",
            "C. 需要几个月",
            "D. 普通电脑就能训练"
        ],
        "correct": 1,
        "explanation": "**BERT预训练成本**：BERT-base在16个Cloud TPU上训练4天，BERT-large在64个TPU上训练4天。计算量巨大（~10^20 FLOPS），普通GPU需要数月。这就是为什么大家都用预训练模型而不是从头训练。RoBERTa用了更多资源（500K steps on 1024 GPUs）效果更好。预训练成本是NLP民主化的障碍。"
    },
    {
        "id": 152,
        "type": "选择",
        "topic": "经典机器学习",
        "difficulty": "easy",
        "question": "线性回归的损失函数是什么？",
        "options": [
            "A. 交叉熵损失",
            "B. 均方误差（MSE）",
            "C. Hinge Loss",
            "D. KL散度"
        ],
        "correct": 1,
        "explanation": "**线性回归使用MSE作为损失函数**：\n\n```\nLoss = (1/n) * Σ(y_i - ŷ_i)²\n```\n\n**为什么用MSE**：\n1. **可导性好**：二次函数求导简单\n2. **凸函数**：有全局最优解\n3. **统计意义**：最大似然估计的结果（假设误差服从高斯分布）\n4. **惩罚大误差**：平方项让大误差被更重视\n\n**求解方法**：\n1. 解析解：正规方程 θ = (X^T X)^(-1) X^T y\n2. 梯度下降：迭代优化\n\n**优缺点**：\n- 优点：简单、可解释、计算快\n- 缺点：对异常值敏感、假设线性关系"
    },
    {
        "id": 153,
        "type": "选择",
        "topic": "经典机器学习",
        "difficulty": "easy",
        "question": "Logistic回归的激活函数是什么？",
        "options": [
            "A. ReLU",
            "B. Sigmoid",
            "C. Tanh",
            "D. Softmax"
        ],
        "correct": 1,
        "explanation": "**Logistic回归使用Sigmoid函数**：\n\n```python\nσ(z) = 1 / (1 + e^(-z))\n```\n\n**为什么用Sigmoid**：\n1. **输出范围(0,1)**：可解释为概率\n2. **单调可导**：便于梯度下降\n3. **非线性**：能处理非线性分类边界\n\n**损失函数**：\n交叉熵损失（Binary Cross-Entropy）\n```\nLoss = -[y*log(σ(z)) + (1-y)*log(1-σ(z))]\n```\n\n**决策规则**：\n- p > 0.5 → 类别1\n- p ≤ 0.5 → 类别0\n\n**多分类扩展**：Softmax回归"
    },
    {
        "id": 154,
        "type": "选择",
        "topic": "经典机器学习",
        "difficulty": "medium",
        "question": "SVM的核心思想是什么？",
        "options": [
            "A. 最小化损失函数",
            "B. 找到间隔最大的分类超平面",
            "C. 最大化似然估计",
            "D. 最小化特征数量"
        ],
        "correct": 1,
        "explanation": "**SVM核心：最大间隔分类器**\n\n**基本思想**：\n找到一个超平面，使得两类样本到该平面的最小距离（间隔）最大化。\n\n**数学表达**：\n```\nmin (1/2)||w||² \ns.t. y_i(w^T x_i + b) ≥ 1\n```\n\n**关键概念**：\n1. **支持向量**：离超平面最近的样本点\n2. **间隔**：支持向量到超平面的距离\n3. **硬间隔vs软间隔**：是否允许误分类\n\n**核技巧**：\n通过核函数将低维非线性问题映射到高维空间变为线性可分\n- 线性核：K(x,y) = x^T y\n- RBF核：K(x,y) = exp(-γ||x-y||²)\n- 多项式核：K(x,y) = (x^T y + c)^d\n\n**优点**：泛化能力强，适合高维小样本"
    },
    {
        "id": 155,
        "type": "选择",
        "topic": "经典机器学习",
        "difficulty": "medium",
        "question": "决策树的信息增益基于什么计算？",
        "options": [
            "A. 方差",
            "B. 熵（Entropy）",
            "C. 均方误差",
            "D. 相关系数"
        ],
        "correct": 1,
        "explanation": "**决策树使用熵计算信息增益**：\n\n**熵的定义**（衡量不确定性）：\n```\nH(D) = -Σ p_k * log₂(p_k)\n```\n\n**信息增益**（Information Gain）：\n```\nGain(D, A) = H(D) - Σ (|D_v|/|D|) * H(D_v)\n```\n表示使用特征A划分后，不确定性减少的程度。\n\n**三种分裂准则**：\n1. **ID3**：信息增益（偏向多值特征）\n2. **C4.5**：信息增益率（改进ID3）\n3. **CART**：基尼系数 Gini = 1 - Σp_k²\n\n**决策树优点**：\n- 可解释性强\n- 处理非线性关系\n- 不需要归一化\n\n**缺点**：\n- 容易过拟合\n- 对噪声敏感\n- 不稳定（小变化导致树结构大变）"
    },
    {
        "id": 156,
        "type": "选择",
        "topic": "经典机器学习",
        "difficulty": "medium",
        "question": "朴素贝叶斯为什么叫\"朴素\"？",
        "options": [
            "A. 算法简单",
            "B. 假设特征之间相互独立",
            "C. 只适用于简单问题",
            "D. 训练速度快"
        ],
        "correct": 1,
        "explanation": "**\"朴素\"指特征条件独立假设**：\n\n**贝叶斯定理**：\n```\nP(Y|X) = P(X|Y) * P(Y) / P(X)\n```\n\n**朴素假设**：\n假设特征x₁, x₂, ..., x_n在给定类别Y下条件独立：\n```\nP(X|Y) = P(x₁|Y) * P(x₂|Y) * ... * P(x_n|Y)\n```\n\n**为什么需要这个假设**：\n- 不独立时需要计算P(x₁,x₂,...,x_n|Y)，维度爆炸\n- 独立假设后可以分别计算每个P(x_i|Y)，大大简化\n\n**三种常见模型**：\n1. **高斯朴素贝叶斯**：特征服从正态分布\n2. **多项式朴素贝叶斯**：离散特征（文本分类）\n3. **伯努利朴素贝叶斯**：二元特征\n\n**实际应用**：\n虽然独立假设很强，但在文本分类、垃圾邮件过滤等任务表现很好！"
    },
    {
        "id": 157,
        "type": "多选",
        "topic": "经典机器学习",
        "difficulty": "medium",
        "question": "以下哪些是集成学习方法？（多选）",
        "options": [
            "A. 随机森林（Random Forest）",
            "B. GBDT（Gradient Boosting Decision Tree）",
            "C. AdaBoost",
            "D. XGBoost"
        ],
        "correct": [
            0,
            1,
            2,
            3
        ],
        "explanation": "**全部都是集成学习方法！**\n\n**集成学习核心思想**：组合多个弱学习器→强学习器\n\n**1. Bagging（并行）**：\n- **随机森林**：\n  - 多棵决策树并行训练\n  - Bootstrap采样 + 随机特征子集\n  - 投票/平均得到最终结果\n  - 降低方差，防止过拟合\n\n**2. Boosting（串行）**：\n- **AdaBoost**：\n  - 每轮调整样本权重\n  - 关注之前分错的样本\n  - 加权投票\n  \n- **GBDT**：\n  - 梯度提升决策树\n  - 每棵树拟合残差（梯度）\n  - 加法模型：F_m = F_{m-1} + α*h_m\n  \n- **XGBoost**：\n  - GBDT的工程优化版本\n  - 二阶泰勒展开\n  - 正则化、并行化、缺失值处理\n  - Kaggle神器！\n\n**选择建议**：\n- 表格数据首选XGBoost/LightGBM\n- 需要可解释性用随机森林"
    },
    {
        "id": 158,
        "type": "选择",
        "topic": "经典机器学习",
        "difficulty": "easy",
        "question": "KNN算法中的K代表什么？",
        "options": [
            "A. 聚类的簇数",
            "B. 最近邻的数量",
            "C. 迭代次数",
            "D. 特征数量"
        ],
        "correct": 1,
        "explanation": "**K代表K个最近邻居**：\n\n**KNN算法流程**：\n1. 计算测试样本与所有训练样本的距离\n2. 选出距离最近的K个样本\n3. **分类**：多数投票决定类别\n4. **回归**：平均值作为预测值\n\n**距离度量**：\n- 欧氏距离：d = √(Σ(x_i - y_i)²)\n- 曼哈顿距离：d = Σ|x_i - y_i|\n- 余弦相似度等\n\n**K的选择**：\n- K太小：容易过拟合，对噪声敏感\n- K太大：容易欠拟合，决策边界过于平滑\n- 一般选奇数（避免平票）\n- 通过交叉验证选择最优K\n\n**优缺点**：\n- ✅ 简单直观、无需训练\n- ❌ 预测慢（需要计算所有距离）\n- ❌ 对特征尺度敏感（需要归一化）\n- ❌ 维度灾难（高维空间距离失效）"
    },
    {
        "id": 159,
        "type": "选择",
        "topic": "经典机器学习",
        "difficulty": "easy",
        "question": "K-Means聚类算法的目标是什么？",
        "options": [
            "A. 最大化类间距离，最小化类内距离",
            "B. 最小化所有点到其所属簇中心的距离平方和",
            "C. 最大化信息增益",
            "D. 最小化分类错误率"
        ],
        "correct": 1,
        "explanation": "**K-Means目标函数**：\n\n```\nmin J = ΣΣ ||x_i - μ_k||²\n```\n最小化样本到其簇中心的距离平方和（Within-Cluster Sum of Squares, WCSS）\n\n**算法流程**：\n1. **初始化**：随机选择K个簇中心\n2. **分配**：每个点分配给最近的簇中心\n3. **更新**：重新计算每个簇的中心（均值）\n4. **迭代**：重复2-3直到收敛\n\n**K的选择方法**：\n- **肘部法则（Elbow Method）**：WCSS随K的变化曲线找拐点\n- **轮廓系数（Silhouette Score）**：衡量聚类质量\n- **Gap Statistic**：比较与随机数据的差异\n\n**优缺点**：\n- ✅ 简单快速、易于实现\n- ❌ 需要预先指定K\n- ❌ 对初始值敏感（K-Means++改进）\n- ❌ 只能发现凸形簇\n- ❌ 对异常值敏感"
    },
    {
        "id": 160,
        "type": "多选",
        "topic": "经典机器学习",
        "difficulty": "medium",
        "question": "以下哪些是过拟合的表现？（多选）",
        "options": [
            "A. 训练误差很小，测试误差很大",
            "B. 模型在训练集上表现完美，泛化能力差",
            "C. 模型过于复杂，学习了噪声",
            "D. 训练误差和测试误差都很大"
        ],
        "correct": [
            0,
            1,
            2
        ],
        "explanation": "**过拟合的典型特征（A、B、C正确）**：\n\n**核心表现**：\n- ✅ 训练误差↓↓，测试误差↑↑（高方差）\n- ✅ 模型记住了训练数据，包括噪声\n- ✅ 泛化能力差\n- ❌ D是欠拟合的表现（高偏差）\n\n**过拟合原因**：\n1. 模型太复杂（参数过多）\n2. 训练数据太少\n3. 训练时间过长\n4. 噪声数据多\n\n**解决方法**：\n1. **增加数据**：数据增强、收集更多样本\n2. **正则化**：L1/L2正则、Dropout\n3. **降低复杂度**：减少特征、剪枝（决策树）\n4. **Early Stopping**：验证集误差上升时停止\n5. **交叉验证**：评估泛化能力\n6. **集成方法**：Bagging（随机森林）降低方差\n\n**偏差-方差权衡**：\n- 欠拟合：高偏差，低方差\n- 过拟合：低偏差，高方差\n- 目标：找到平衡点"
    },
    {
        "id": 161,
        "type": "选择",
        "topic": "经典机器学习",
        "difficulty": "medium",
        "question": "L1正则和L2正则的主要区别是什么？",
        "options": [
            "A. L1用于分类，L2用于回归",
            "B. L1产生稀疏解（特征选择），L2让权重趋近于0但不为0",
            "C. L1计算更快",
            "D. L2效果总是更好"
        ],
        "correct": 1,
        "explanation": "**L1 vs L2正则化**：\n\n**数学形式**：\n- L1（Lasso）: Loss + λ * Σ|w_i|\n- L2（Ridge）: Loss + λ * Σw_i²\n\n**核心区别**：\n\n**1. L1（Lasso）**：\n- ✅ **产生稀疏解**：部分权重变为0\n- ✅ **自动特征选择**：去除不重要特征\n- 几何解释：菱形约束区域，容易在坐标轴上相交\n- 应用：高维特征选择\n\n**2. L2（Ridge）**：\n- ✅ **权重衰减**：所有权重趋近0但不为0\n- ✅ **缓解多重共线性**\n- 几何解释：圆形约束区域\n- 应用：防止权重过大\n\n**对比表格**：\n```\n       | L1 Lasso  | L2 Ridge\n-------|-----------|----------\n稀疏性  | ✅ 稀疏    | ❌ 稠密\n特征选择 | ✅ 可以    | ❌ 不能\n可导性  | 0点不可导  | ✅ 处处可导\n解的唯一性| 可能多解  | ✅ 唯一解\n```\n\n**Elastic Net**：结合L1和L2\n```\nLoss + λ₁*Σ|w| + λ₂*Σw²\n```"
    },
    {
        "id": 162,
        "type": "简答",
        "topic": "深度学习基础",
        "difficulty": "medium",
        "question": "LN（Layer Normalization）和BN（Batch Normalization）的原理和区别是什么？",
        "answer": "BN在batch维度归一化，依赖batch统计量；LN在特征维度归一化，每个样本独立。BN适合CNN（大batch），LN适合RNN/Transformer（小batch、变长序列）",
        "explanation": "**核心区别**：\n\n**Batch Norm**：\n```python\n# 对每个特征，在batch维度计算均值方差\nμ = mean(x, axis=0)  # 跨样本\nσ² = var(x, axis=0)\ny = (x - μ) / √(σ² + ε)\n```\n- 形状：(B, C, H, W) → 在B维度归一化\n- 问题：依赖batch size，推理需要统计量\n\n**Layer Norm**：\n```python\n# 对每个样本，在特征维度计算均值方差\nμ = mean(x, axis=-1)  # 跨特征\nσ² = var(x, axis=-1)\ny = (x - μ) / √(σ² + ε)\n```\n- 形状：(B, L, D) → 在D维度归一化\n- 优点：独立于batch，适合序列\n\n**应用场景**：\n- BN: CNN、大batch训练\n- LN: Transformer、RNN、小batch\n\n**可学习参数**：\n两者都有γ（scale）和β（shift）:\n```\noutput = γ * y + β\n```"
    },
    {
        "id": 163,
        "type": "简答",
        "topic": "深度学习基础",
        "difficulty": "medium",
        "question": "交叉熵损失的数学推导过程是什么？为什么分类任务要用交叉熵而不是MSE？",
        "answer": "交叉熵来自最大似然估计：max P(y|x) = max Πp_i^{y_i} → min -Σy_i*log(p_i)。相比MSE，交叉熵对概率预测梯度更合理，避免sigmoid/softmax饱和时梯度消失",
        "explanation": "**推导过程**：\n\n**1. 从极大似然出发**：\n假设模型输出概率p_i，真实标签y_i（one-hot）\n```\n似然函数：L = Πp_i^{y_i}\n对数似然：log L = Σy_i * log(p_i)\n最大化log L = 最小化 -Σy_i * log(p_i)\n```\n\n**2. 二分类交叉熵**：\n```\nLoss = -[y*log(p) + (1-y)*log(1-p)]\n```\n\n**3. 多分类交叉熵**：\n```\nLoss = -Σy_i * log(p_i)\n```\n其中p_i = softmax(z_i) = e^{z_i} / Σe^{z_j}\n\n**为什么不用MSE？**\n\n对于sigmoid输出σ(z)：\n- **MSE梯度**：∂L/∂z = (σ(z)-y) * σ'(z)\n  - 当z很大/很小时，σ'(z)≈0，梯度消失！\n  \n- **交叉熵梯度**：∂L/∂z = σ(z) - y\n  - 梯度与误差成正比，不受σ'(z)影响\n  - 训练更快更稳定\n\n**直观理解**：\n交叉熵衡量两个概率分布的差异，天然适合概率预测任务。"
    },
    {
        "id": 164,
        "type": "代码默写",
        "topic": "深度学习基础",
        "difficulty": "medium",
        "question": "手写交叉熵损失函数（支持二分类和多分类）",
        "code": "# 二分类交叉熵 (Binary Cross-Entropy)\n# 公式: Loss = -[y*log(p) + (1-y)*log(1-p)]\ndef binary_cross_entropy(y_true, y_pred, epsilon=1e-7):\n    # clip防止log(0)导致NaN\n    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)\n    \n    # 在下方补全BCE损失计算\n    # 提示1: y_true * np.log(y_pred) 计算正例的交叉熵\n    # 提示2: (1 - y_true) * np.log(1 - y_pred) 计算负例的交叉熵\n    # 提示3: 别忘记加负号和np.mean()\n    return [blank]\n\n# 多分类交叉熵 (Categorical Cross-Entropy)\n# 公式: Loss = -Σy_i * log(p_i)\ndef categorical_cross_entropy(y_true, y_pred, epsilon=1e-7):\n    # clip防止log(0)导致NaN\n    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)\n    \n    # 在下方补全CCE损失计算\n    # 提示1: y_true * np.log(y_pred) 计算每个类别的交叉熵\n    # 提示2: np.sum(..., axis=1) 在类别维度求和\n    # 提示3: np.mean() 对所有样本取平均，别忘记加负号\n    return [blank]",
        "answers": [
            "-np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))",
            "-np.mean(np.sum(y_true * np.log(y_pred), axis=1))"
        ],
        "acceptedAnswers": [
            [
                "-np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))",
                "-(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)).mean()",
                "-((y_true * np.log(y_pred)) + ((1 - y_true) * np.log(1 - y_pred))).mean()"
            ],
            [
                "-np.mean(np.sum(y_true * np.log(y_pred), axis=1))",
                "-np.mean((y_true * np.log(y_pred)).sum(axis=1))",
                "-(y_true * np.log(y_pred)).sum(1).mean()",
                "-np.sum(y_true * np.log(y_pred), axis=1).mean()"
            ]
        ],
        "fullCode": "# 完整参考代码\ndef binary_cross_entropy(y_true, y_pred, epsilon=1e-7):\n    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)\n    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))\n\ndef categorical_cross_entropy(y_true, y_pred, epsilon=1e-7):\n    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)\n    return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))",
        "explanation": "**代码要点**：\n\n**1. Clip防止log(0)**：\n```python\ny_pred = np.clip(y_pred, epsilon, 1-epsilon)\n```\n防止数值不稳定\n\n**2. 二分类BCE**：\n```python\n-[y*log(p) + (1-y)*log(1-p)]\n```\n当y=1时只计算log(p)，当y=0时只计算log(1-p)\n\n**3. 多分类CCE**：\n```python\n-Σy_i * log(p_i)\n```\ny_true是one-hot向量，所以只有正确类别的log(p)被保留\n\n**PyTorch实现**：\n```python\nimport torch.nn.functional as F\n\n# 二分类\nloss = F.binary_cross_entropy(pred, target)\n\n# 多分类（自动包含softmax）\nloss = F.cross_entropy(logits, target)\n```\n\n**注意**：\n- PyTorch的cross_entropy接收logits（未softmax）\n- 自动应用log_softmax，数值更稳定\n- 等价于：F.nll_loss(F.log_softmax(logits), target)"
    },
    {
        "id": 165,
        "type": "代码默写",
        "topic": "深度学习基础",
        "difficulty": "easy",
        "question": "手写sigmoid函数及其导数",
        "code": "# Sigmoid激活函数\n# 公式: σ(x) = 1 / (1 + e^(-x))\n# 输出范围: (0, 1)\ndef sigmoid(x):\n    # 在下方补全sigmoid函数实现\n    # 提示: 分子是1，分母是1 + np.exp(-x)\n    return [blank]\n\n# Sigmoid导数\n# 公式: σ'(x) = σ(x) * (1 - σ(x))\ndef sigmoid_derivative(x):\n    # 先计算sigmoid值\n    s = sigmoid(x)\n    \n    # 在下方补全sigmoid导数实现\n    # 提示: 导数公式是 s * (1 - s)，记住这是向量化运算\n    return [blank]",
        "answers": [
            "1 / (1 + np.exp(-x))",
            "s * (1 - s)"
        ],
        "acceptedAnswers": [
            [
                "1 / (1 + np.exp(-x))",
                "1/(1+np.exp(-x))",
                "1.0 / (1.0 + np.exp(-x))",
                "1/(1 + np.exp(-x))"
            ],
            [
                "s * (1 - s)",
                "s*(1-s)",
                "s * (1.0 - s)",
                "s*(1 - s)"
            ]
        ],
        "fullCode": "# 完整参考代码\ndef sigmoid(x):\n    return 1 / (1 + np.exp(-x))\n\ndef sigmoid_derivative(x):\n    s = sigmoid(x)\n    return s * (1 - s)\n\n# 使用示例\nx = np.array([-2, -1, 0, 1, 2])\ny = sigmoid(x)\ndy = sigmoid_derivative(x)\nprint(f\"输入: {x}\")\nprint(f\"Sigmoid输出: {y}\")\nprint(f\"导数: {dy}\")",
        "explanation": "**Sigmoid函数详解**：\n\n**定义**：\n```\nσ(x) = 1 / (1 + e^(-x))\n```\n\n**关键性质**：\n1. **输出范围**：(0, 1)，可解释为概率\n2. **单调递增**：x越大，输出越接近1\n3. **对称性**：σ(0) = 0.5，σ(-x) = 1 - σ(x)\n4. **饱和性**：|x|很大时，梯度接近0\n\n**导数推导**：\n```\nσ'(x) = σ(x) * (1 - σ(x))\n```\n\n完整推导：\n```\nσ(x) = (1 + e^(-x))^(-1)\nσ'(x) = -(1 + e^(-x))^(-2) * (-e^(-x))\n      = e^(-x) / (1 + e^(-x))²\n      = [1/(1+e^(-x))] * [e^(-x)/(1+e^(-x))]\n      = σ(x) * (1 - σ(x))\n```\n\n**为什么现在少用？**\n- ❌ **梯度消失**：|x|很大时，σ'(x)≈0\n- ❌ **输出非零中心**：影响优化效率\n- ❌ **exp计算慢**\n\n**现代替代**：\n- ReLU：f(x) = max(0, x)\n- Leaky ReLU：f(x) = max(0.01x, x)\n- GELU（用于Transformer）"
    },
    {
        "id": 166,
        "type": "简答",
        "topic": "深度学习基础",
        "difficulty": "medium",
        "question": "ReLU为什么能缓解梯度消失？它有什么缺点？",
        "answer": "ReLU在x>0时梯度恒为1，不会像sigmoid/tanh那样梯度趋近0。缺点是\"神经元死亡\"：x<0时梯度为0，一旦权重更新使得神经元输出<0，就永远无法恢复",
        "explanation": "**ReLU优势**：\n\n**1. 缓解梯度消失**：\n```python\nReLU(x) = max(0, x)\nReLU'(x) = 1 if x>0 else 0\n```\n- x>0时梯度为1，不衰减！\n- 相比sigmoid/tanh（梯度<1），能传递更远\n\n**2. 稀疏激活**：\n- 约50%神经元输出0\n- 网络更轻量，泛化更好\n\n**3. 计算简单**：\n- 不需要exp，速度快6倍\n\n**ReLU缺点**：\n\n**1. 神经元死亡（Dying ReLU）**：\n```\n如果 w*x + b < 0:\n    输出=0 → 梯度=0 → 权重不更新 → 永久死亡\n```\n\n**2. 输出非零中心**：\n- 只有正值，影响梯度方向\n\n**改进版本**：\n\n**Leaky ReLU**：\n```python\nLeaky ReLU(x) = max(0.01x, x)\n```\nx<0时保留小梯度\n\n**PReLU**：\n```python\nPReLU(x) = max(αx, x)  # α可学习\n```\n\n**ELU**：\n```python\nELU(x) = x if x>0 else α(e^x - 1)\n```\n负值平滑，均值接近0\n\n**现代选择**：\n- 卷积网络：ReLU或其变体\n- Transformer：GELU（GPT）或Swish"
    },
    {
        "id": 167,
        "type": "简答",
        "topic": "深度学习基础",
        "difficulty": "medium",
        "question": "Adam优化器的原理是什么？为什么它比SGD好？",
        "answer": "Adam = Momentum + RMSprop：维护梯度的一阶矩（动量）和二阶矩（平方），自适应调整每个参数的学习率。比SGD收敛快、对学习率不敏感、适合稀疏梯度",
        "explanation": "**Adam原理**（Adaptive Moment Estimation）：\n\n**核心思想**：\n结合Momentum（一阶矩）和RMSprop（二阶矩）的优点\n\n**算法步骤**：\n```python\n# 超参数\nα = 0.001      # 学习率\nβ₁ = 0.9       # 一阶矩衰减\nβ₂ = 0.999     # 二阶矩衰减\nε = 1e-8       # 数值稳定项\n\n# 初始化\nm = 0  # 一阶矩（梯度均值）\nv = 0  # 二阶矩（梯度平方均值）\nt = 0  # 时间步\n\n# 每次迭代\nt += 1\ng = compute_gradient()\n\n# 更新矩估计\nm = β₁*m + (1-β₁)*g        # 动量\nv = β₂*v + (1-β₂)*g²       # 自适应学习率\n\n# 偏差修正（重要！）\nm_hat = m / (1 - β₁^t)\nv_hat = v / (1 - β₂^t)\n\n# 参数更新\nθ = θ - α * m_hat / (√v_hat + ε)\n```\n\n**为什么比SGD好？**\n\n**1. 自适应学习率**：\n- 不同参数不同学习率\n- 频繁更新的参数→小学习率\n- 稀疏更新的参数→大学习率\n\n**2. 动量加速**：\n- 积累历史梯度方向\n- 减少震荡，加速收敛\n\n**3. 鲁棒性强**：\n- 对学习率选择不敏感\n- 适合非平稳目标\n- 适合稀疏梯度（NLP）\n\n**变体**：\n- **AdamW**: 解耦weight decay\n- **RAdam**: 修正早期偏差\n- **AdaBound**: 学习率有界\n\n**何时用SGD？**\n- 小数据集\n- 需要更好泛化（Adam容易过拟合）\n- CV任务（ResNet论文用SGD+Momentum）"
    },
    {
        "id": 168,
        "type": "简答",
        "topic": "深度学习基础",
        "difficulty": "medium",
        "question": "什么是KL散度（KL Divergence）？它在深度学习中有哪些应用？",
        "answer": "KL散度衡量两个概率分布的差异：KL(P||Q) = Σp(x)*log(p(x)/q(x))，非对称、非负。应用：VAE的损失函数、知识蒸馏、强化学习的策略优化等",
        "explanation": "**KL散度定义**：\n\n```\nKL(P||Q) = Σ p(x) * log(p(x) / q(x))\n         = Σ p(x) * [log p(x) - log q(x)]\n         = H(P, Q) - H(P)\n```\n\n其中：\n- H(P, Q)：交叉熵\n- H(P)：熵\n\n**性质**：\n1. **非对称**：KL(P||Q) ≠ KL(Q||P)\n2. **非负**：KL(P||Q) ≥ 0，当且仅当P=Q时等于0\n3. **不满足三角不等式**：不是真正的\"距离\"\n\n**直观理解**：\n- 用分布Q来近似P时损失的信息量\n- Q偏离P越多，KL散度越大\n\n**深度学习应用**：\n\n**1. VAE损失函数**：\n```python\nLoss = Reconstruction_Loss + β * KL(q(z|x) || p(z))\n```\n让编码器输出接近先验分布N(0,1)\n\n**2. 知识蒸馏**：\n```python\nLoss = CE(y, student) + α * KL(teacher || student)\n```\n学生网络学习教师网络的软标签\n\n**3. 强化学习（PPO）**：\n```python\nKL(π_old || π_new) < δ  # 限制策略更新幅度\n```\n\n**4. 生成模型**：\n- GAN判别器\n- 扩散模型的去噪过程\n\n**PyTorch实现**：\n```python\nimport torch.nn.functional as F\n\nkl_div = F.kl_div(\n    F.log_softmax(q_logits, dim=-1),\n    F.softmax(p_logits, dim=-1),\n    reduction='batchmean'\n)\n```\n\n**注意**：\nPyTorch的kl_div第一个参数需要log概率！"
    },
    {
        "id": 169,
        "type": "选择",
        "topic": "深度学习基础",
        "difficulty": "easy",
        "question": "Softmax函数的作用是什么？",
        "options": [
            "A. 激活函数，引入非线性",
            "B. 将logits转换为概率分布（和为1）",
            "C. 归一化特征",
            "D. 防止过拟合"
        ],
        "correct": 1,
        "explanation": "**Softmax函数**：\n\n**数学定义**：\n```\nSoftmax(z_i) = e^{z_i} / Σ_j e^{z_j}\n```\n\n**作用**：\n将任意实数向量转换为概率分布：\n- 输出范围：[0, 1]\n- 所有输出之和 = 1\n- 可解释为类别概率\n\n**为什么叫Softmax？**\n是\"soft\"版本的argmax：\n- argmax：[2, 1, 3] → [0, 0, 1]\n- softmax：[2, 1, 3] → [0.24, 0.09, 0.67]\n\n**代码实现**：\n```python\ndef softmax(x):\n    # 数值稳定版本\n    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))\n    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)\n```\n\n**为什么要减max？**\n```python\n# 不稳定：e^{1000}会溢出\ne^{1000} / (e^{1000} + e^{999})\n\n# 稳定：\ne^{1000-1000} / (e^{1000-1000} + e^{999-1000})\n= 1 / (1 + e^{-1})\n```\n\n**配合交叉熵**：\n```python\n# PyTorch自动包含softmax\nloss = F.cross_entropy(logits, target)\n# 等价于\nloss = F.nll_loss(F.log_softmax(logits), target)\n```\n\n**温度参数**：\n```python\nSoftmax(z/T)  # T越大→分布越平滑\n```\n用于知识蒸馏"
    },
    {
        "id": 170,
        "type": "多选",
        "topic": "深度学习基础",
        "difficulty": "medium",
        "question": "梯度消失和梯度爆炸的缓解方法有哪些？（多选）",
        "options": [
            "A. 使用ReLU等激活函数",
            "B. 残差连接（ResNet）",
            "C. 梯度裁剪（Gradient Clipping）",
            "D. Batch Normalization"
        ],
        "correct": [
            0,
            1,
            2,
            3
        ],
        "explanation": "**全部正确！这些都是有效方法**\n\n**梯度消失问题**：\n- 深层网络中，梯度反向传播时逐层相乘\n- 若每层梯度<1，多层相乘→梯度≈0\n- 导致浅层网络无法学习\n\n**梯度爆炸问题**：\n- 若每层梯度>1，多层相乘→梯度→∞\n- 权重更新过大，训练不稳定\n\n**解决方案**：\n\n**A. ReLU激活函数** ✅\n```python\n# sigmoid梯度最大0.25\nσ'(x) ≤ 0.25\n\n# ReLU梯度为1\nReLU'(x) = 1 (if x>0)\n```\n不衰减，缓解梯度消失\n\n**B. 残差连接（ResNet）** ✅\n```python\ny = F(x) + x  # 跳跃连接\n```\n- 梯度有直接通路：∂L/∂x包含恒等项\n- 允许训练几百层网络\n\n**C. 梯度裁剪** ✅\n```python\n# 限制梯度范数\nif ||g|| > threshold:\n    g = g * threshold / ||g||\n```\n防止爆炸，常用于RNN\n\n**D. Batch Normalization** ✅\n```python\nx_norm = (x - μ) / σ\n```\n- 控制每层输入分布\n- 梯度更稳定\n- 允许更大学习率\n\n**其他方法**：\n- Layer Normalization（Transformer）\n- 权重初始化（Xavier、He初始化）\n- 学习率预热（Warmup）\n- LSTM/GRU门控机制\n- Gradient Checkpointing（节省内存）"
    },
    {
        "id": 171,
        "type": "简答",
        "topic": "深度学习基础",
        "difficulty": "medium",
        "question": "什么是Dropout？它是如何防止过拟合的？训练和推理时有什么区别？",
        "answer": "Dropout训练时随机丢弃p比例的神经元（输出置0），迫使网络学习鲁棒特征。推理时保留所有神经元，输出乘以(1-p)保持期望一致。本质是模型集成",
        "explanation": "**Dropout原理**：\n\n**训练阶段**：\n```python\ndef dropout_train(x, p=0.5):\n    mask = (np.random.rand(*x.shape) > p) / (1-p)\n    return x * mask\n```\n- 每个神经元以概率p被丢弃\n- 除以(1-p)保持期望不变（inverted dropout）\n\n**推理阶段**：\n```python\ndef dropout_test(x):\n    return x  # 不丢弃，直接使用\n```\n- 使用所有神经元\n- 因为训练时已经缩放，推理时不需要调整\n\n**为什么防止过拟合？**\n\n**1. 模型集成**：\n- 每次训练相当于训练不同子网络\n- n个神经元→2^n个可能的网络\n- 推理时相当于集成这些网络\n\n**2. 减少神经元共适应**：\n- 神经元不能依赖特定其他神经元\n- 必须学习更鲁棒的特征\n\n**3. 稀疏激活**：\n- 类似L1正则化效果\n- 鼓励特征独立性\n\n**PyTorch实现**：\n```python\nimport torch.nn as nn\n\nclass Net(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.dropout = nn.Dropout(p=0.5)\n    \n    def forward(self, x):\n        return self.dropout(x)\n\n# 自动处理train/eval模式\nmodel.train()  # Dropout生效\nmodel.eval()   # Dropout关闭\n```\n\n**使用建议**：\n- 全连接层：p=0.5（常用）\n- 卷积层：p=0.1-0.2（CNN对dropout不敏感）\n- 循环层：Variational Dropout\n- Transformer：通常在attention/FFN后使用\n\n**现代替代**：\n- DropConnect：丢弃权重而非激活\n- DropBlock：丢弃连续区域（CNN）\n- Stochastic Depth：丢弃整层（ResNet）"
    },
    {
        "id": 172,
        "type": "选择",
        "topic": "ViT",
        "difficulty": "easy",
        "question": "ViT最初是为了解决什么问题而提出的？",
        "options": [
            "A. CNN在小数据集上表现不佳",
            "B. 探索Transformer在计算机视觉中的潜力",
            "C. 解决CNN的归纳偏置限制",
            "D. 减少模型参数量"
        ],
        "correct": 1,
        "explanation": "ViT论文《An Image is Worth 16x16 Words》的核心目标是验证Transformer架构在计算机视觉任务中的有效性。作者想要探索：1) 是否可以直接将NLP中成功的Transformer应用到视觉；2) 在大规模数据集上，纯Transformer能否匹敌或超越CNN。结果表明在足够数据的情况下，ViT确实可以超越CNN。"
    },
    {
        "id": 173,
        "type": "选择",
        "topic": "ViT",
        "difficulty": "easy",
        "question": "ViT中的Patch Embedding是如何工作的？",
        "options": [
            "A. 将图像分成重叠的patch，用CNN编码",
            "B. 将图像分成不重叠的patch，线性投影到固定维度",
            "C. 使用池化操作降低图像分辨率",
            "D. 应用卷积核提取局部特征"
        ],
        "correct": 1,
        "explanation": "**ViT的Patch Embedding过程**：\n\n1. **图像切分**：将输入图像（如224×224）分成固定大小的patch（如16×16），得到196个patch\n\n2. **展平**：每个patch从16×16×3展平为768维向量（16×16×3=768）\n\n3. **线性投影**：通过可学习的线性层将768维投影到模型维度（如768维）\n\n```python\n# 等价实现：用卷积做线性投影\nself.patch_embed = nn.Conv2d(3, embed_dim, \n                            kernel_size=patch_size, \n                            stride=patch_size)\n```\n\n这样就将图像变成了类似文本序列的token序列，可以输入Transformer处理。"
    },
    {
        "id": 174,
        "type": "选择",
        "topic": "ViT",
        "difficulty": "easy",
        "question": "ViT中的[CLS] token的作用是什么？",
        "options": [
            "A. 标记序列的开始",
            "B. 分离不同的patch",
            "C. 用于分类任务的全局表示",
            "D. 提供位置信息"
        ],
        "correct": 2,
        "explanation": "**[CLS] token作用**：\n\n**设计思想**：借鉴BERT中的[CLS] token\n- 在patch序列开头添加一个特殊的可学习token\n- 通过自注意力机制聚合全局信息\n\n**具体作用**：\n1. **全局表示**：在多层Transformer后，[CLS] token包含了整个图像的全局特征\n2. **分类头输入**：将[CLS] token的输出向量输入MLP分类头\n3. **避免平均池化**：相比简单平均所有patch特征，[CLS]能学习更好的聚合方式\n\n```python\n# 伪代码\ncls_token = nn.Parameter(torch.randn(1, 1, embed_dim))\nx = torch.cat([cls_token.expand(B, -1, -1), patch_embeddings], dim=1)\n\n# Transformer处理\nx = transformer(x)\n\n# 使用CLS token做分类\nlogits = classifier(x[:, 0])  # 取第一个token\n```"
    },
    {
        "id": 175,
        "type": "选择",
        "topic": "ViT",
        "difficulty": "medium",
        "question": "ViT相比CNN缺少哪种归纳偏置，如何解决？",
        "options": [
            "A. 平移等变性，通过数据增强解决",
            "B. 局部连接和权重共享，通过大规模预训练解决",
            "C. 尺度不变性，通过多尺度训练解决",
            "D. 旋转等变性，通过旋转增强解决"
        ],
        "correct": 1,
        "explanation": "**CNN的归纳偏置**：\n- **局部连接**：每个神经元只关注局部区域\n- **权重共享**：相同的卷积核在不同位置共享参数\n- **平移等变性**：输入平移，输出相应平移\n\n**ViT的不足**：\n- Self-attention是全连接的，没有局部性假设\n- 每个position都有独立参数，没有权重共享\n- 需要学习这些模式，而不是内置\n\n**解决方案**：\n1. **大规模预训练**：在JFT-300M等大数据集上预训练，让模型自动学习这些模式\n2. **位置编码**：通过位置编码间接提供空间结构信息\n3. **数据增强**：大量的平移、旋转、裁剪等增强\n4. **混合架构**：如结合CNN的stem（early convolution）\n\n**关键发现**：有足够数据时，学习到的特征可以超越手工设计的偏置"
    },
    {
        "id": 176,
        "type": "选择",
        "topic": "ViT",
        "difficulty": "medium",
        "question": "为什么ViT需要大规模预训练才能超越CNN？",
        "options": [
            "A. ViT参数量更大，需要更多数据",
            "B. ViT缺乏视觉归纳偏置，需要从数据中学习",
            "C. Transformer本身更难优化",
            "D. 位置编码需要大量数据才能有效"
        ],
        "correct": 1,
        "explanation": "**根本原因**：ViT缺乏CNN内置的视觉归纳偏置\n\n**CNN的先验知识**：\n- 局部性：相邻像素相关性更强\n- 权重共享：相同模式在不同位置重复\n- 层次性：从局部到全局逐步抽象\n\n**ViT的学习需求**：\n- 必须从数据中学习这些视觉模式\n- Self-attention需要学习关注相关区域\n- 没有内置的多尺度处理机制\n\n**实验证据**：\n- 小数据集（ImageNet-1k）：CNN > ViT\n- 中等数据集（ImageNet-21k）：ViT ≈ CNN  \n- 大数据集（JFT-300M）：ViT > CNN\n\n**转折点**：约1400万张图像是关键threshold\n\n**现代改进**：\n- DeiT：知识蒸馏，用CNN教师网络\n- PVT：金字塔结构\n- Swin：滑动窗口，重新引入局部性"
    },
    {
        "id": 177,
        "type": "简答",
        "topic": "ViT",
        "difficulty": "medium",
        "question": "ViT中位置编码为什么重要？都有哪些类型的位置编码？",
        "answer": "位置编码提供空间位置信息，因为self-attention置换不变。包括：绝对位置编码(原始ViT)、相对位置编码(Swin)、可学习位置编码、无位置编码等",
        "explanation": "**位置编码的重要性**：\n\n**核心问题**：Self-attention是置换不变的\n- patch [A,B,C] 和 [C,B,A] 会产生相同结果\n- 但图像的空间位置信息至关重要\n- 左上角和右下角的patch应该有不同表示\n\n**ViT位置编码类型**：\n\n**1. 绝对位置编码（原始ViT）**：\n```python\n# 可学习的位置编码\nself.pos_embed = nn.Parameter(torch.randn(1, num_patches+1, embed_dim))\nx = x + self.pos_embed\n```\n- 每个位置有独立的编码向量\n- 通过训练学习\n\n**2. 相对位置编码（Swin Transformer）**：\n```python\n# 计算相对位置偏置\nrelative_position_bias = self.relative_position_bias_table[\n    self.relative_position_index.view(-1)].view(\n    num_patches, num_patches, -1)\n```\n- 基于patch间相对距离\n- 泛化能力更强\n\n**3. 2D位置编码**：\n```python\n# 行列位置分别编码\nrow_embed = self.row_embed(torch.arange(H))\ncol_embed = self.col_embed(torch.arange(W))\npos_embed = row_embed.unsqueeze(1) + col_embed.unsqueeze(0)\n```\n\n**4. 无位置编码**：\n- 一些工作表明在某些情况下可以去除\n- 依赖数据增强和模型容量\n\n**选择建议**：\n- 标准任务：可学习绝对位置编码\n- 多分辨率：相对位置编码\n- 检测/分割：2D aware编码"
    },
    {
        "id": 178,
        "type": "选择",
        "topic": "CLIP",
        "difficulty": "easy",
        "question": "CLIP的全称是什么？",
        "options": [
            "A. Contrastive Language-Image Pre-training",
            "B. Cross-Lingual Image Processing",
            "C. Computer Language Image Processing",
            "D. Contrastive Learning for Image Prediction"
        ],
        "correct": 0,
        "explanation": "**CLIP全称**：Contrastive Language-Image Pre-training（对比语言-图像预训练）\n\n**名称含义**：\n- **Contrastive**：使用对比学习方法\n- **Language-Image**：同时处理文本和图像\n- **Pre-training**：大规模预训练模型\n\n**核心创新**：通过网络上的图像-文本对进行大规模对比预训练，学习视觉和语言的联合表示空间。"
    },
    {
        "id": 179,
        "type": "选择",
        "topic": "CLIP",
        "difficulty": "easy",
        "question": "CLIP主要解决了什么问题？",
        "options": [
            "A. 图像分类的准确率问题",
            "B. 视觉和语言的跨模态理解",
            "C. 模型训练速度问题",
            "D. 图像生成质量问题"
        ],
        "correct": 1,
        "explanation": "**CLIP解决的核心问题**：视觉和语言的跨模态对齐\n\n**传统问题**：\n- 视觉模型只能处理固定类别\n- 难以理解自然语言描述\n- 零样本分类能力有限\n\n**CLIP的突破**：\n1. **统一表示空间**：将图像和文本映射到同一向量空间\n2. **零样本分类**：可以分类训练时未见过的类别\n3. **自然语言理解**：支持复杂的文本描述和查询\n4. **跨模态检索**：图文互检，文本搜图像\n\n**应用价值**：\n- 替代固定标签的分类器\n- 支持开放式视觉理解\n- 为多模态AI奠定基础"
    },
    {
        "id": 180,
        "type": "选择",
        "topic": "CLIP",
        "difficulty": "medium",
        "question": "CLIP训练使用的对称交叉熵损失公式是什么？",
        "options": [
            "A. L = -log(exp(sim(i,t))/Σexp(sim(i,t_k)))",
            "B. L = L_i2t + L_t2i，其中L_i2t = -log(exp(τ·sim(i,t))/Σexp(τ·sim(i,t_k)))",
            "C. L = MSE(image_features, text_features)",
            "D. L = -sim(i,t) + log(Σexp(sim(i,t_k)))"
        ],
        "correct": 1,
        "explanation": "**CLIP对称交叉熵损失**：\n\n**完整公式**：\n```\nL = (L_i2t + L_t2i) / 2\n```\n\n**图像到文本（i2t）**：\n```\nL_i2t = -log(exp(τ·sim(i,t)) / Σ_k exp(τ·sim(i,t_k)))\n```\n\n**文本到图像（t2i）**：\n```\nL_t2i = -log(exp(τ·sim(t,i)) / Σ_k exp(τ·sim(t_k,i)))\n```\n\n**关键要素**：\n- **τ（tau）**：温度参数，可学习标量（初始为ln(100)≈4.6）\n- **sim(i,t)**：图像和文本特征的余弦相似度\n- **对称性**：图像找文本 + 文本找图像\n\n**直观理解**：\n- 正样本对相似度最大化\n- 负样本对相似度最小化\n- 温度参数控制分布尖锐程度\n\n**实现技巧**：\n```python\n# 计算相似度矩阵\nlogits = image_features @ text_features.T * temperature\n\n# 对称损失\nlabels = torch.arange(len(logits))\nloss_i = F.cross_entropy(logits, labels)\nloss_t = F.cross_entropy(logits.T, labels)\nloss = (loss_i + loss_t) / 2\n```"
    },
    {
        "id": 181,
        "type": "选择",
        "topic": "CLIP",
        "difficulty": "easy",
        "question": "CLIP的零样本分类能力是如何实现的？",
        "options": [
            "A. 通过数据增强技术",
            "B. 使用类别名称作为文本prompt与图像匹配",
            "C. 预训练时包含所有可能类别",
            "D. 使用元学习算法"
        ],
        "correct": 1,
        "explanation": "**CLIP零样本分类原理**：\n\n**核心思想**：将分类问题转换为图像-文本匹配问题\n\n**实现步骤**：\n\n1. **构造文本prompt**：\n```python\nclasses = [\"cat\", \"dog\", \"bird\"]\ntexts = [f\"a photo of a {cls}\" for cls in classes]\n```\n\n2. **编码**：\n```python\nimage_features = clip.encode_image(image)\ntext_features = clip.encode_text(texts)\n```\n\n3. **计算相似度**：\n```python\nsimilarity = image_features @ text_features.T\nprediction = similarity.argmax(dim=-1)\n```\n\n**为什么可行？**\n- CLIP在训练时见过大量图像-文本对\n- 学会了视觉概念和语言描述的对应关系\n- 新类别只要能用语言描述，就能利用这种对应关系\n\n**prompt工程重要性**：\n- \"a photo of a {class}\" 比直接用类名效果好\n- 可以加入更多上下文：\"a photo of a {class}, a type of animal\"\n\n**限制**：\n- 性能依赖于训练数据的覆盖度\n- 需要合适的文本描述\n- 对于非常细粒度的类别可能效果有限"
    },
    {
        "id": 182,
        "type": "简答",
        "topic": "CLIP",
        "difficulty": "medium",
        "question": "CLIP的训练流程是怎样的？数据来源和规模如何？",
        "answer": "从网络收集4亿图像-文本对，双编码器架构，对比学习训练。图像用ViT或ResNet编码，文本用Transformer编码，通过对称交叉熵损失优化跨模态对齐",
        "explanation": "**CLIP训练流程**：\n\n**1. 数据准备**：\n- **规模**：4亿图像-文本对\n- **来源**：网络爬取（alt-text, 标题等）\n- **过滤**：去重、质量筛选、安全过滤\n- **多样性**：涵盖各种领域和语言\n\n**2. 模型架构**：\n```python\nclass CLIP(nn.Module):\n    def __init__(self):\n        self.image_encoder = ViT_or_ResNet()\n        self.text_encoder = Transformer()\n        self.temperature = nn.Parameter(torch.ones([]) * np.log(1/0.07))\n    \n    def forward(self, images, texts):\n        image_features = self.image_encoder(images)\n        text_features = self.text_encoder(texts)\n        \n        # 归一化\n        image_features = F.normalize(image_features)\n        text_features = F.normalize(text_features)\n        \n        return image_features, text_features\n```\n\n**3. 训练过程**：\n- **Batch Size**：32,768（非常大！）\n- **优化器**：AdamW\n- **学习率调度**：余弦退火\n- **数据增强**：只在图像侧（随机裁剪、翻转）\n\n**4. 对比损失**：\n```python\ndef clip_loss(image_features, text_features, temperature):\n    # 计算相似度\n    logits = (image_features @ text_features.T) * temperature.exp()\n    \n    # 标签：对角线为正样本\n    labels = torch.arange(len(logits))\n    \n    # 双向损失\n    loss_i = F.cross_entropy(logits, labels)\n    loss_t = F.cross_entropy(logits.T, labels)\n    \n    return (loss_i + loss_t) / 2\n```\n\n**5. 训练策略**：\n- **预训练阶段**：4亿数据，多轮训练\n- **无微调**：直接零样本评估\n- **分布式训练**：多GPU/TPU并行\n\n**6. 关键设计**：\n- **大batch size**：提供丰富负样本\n- **简单增强**：避免破坏文本对应关系\n- **温度学习**：自适应对比强度\n- **对称优化**：图文双向对齐"
    },
    {
        "id": 183,
        "type": "选择",
        "topic": "BLIP",
        "difficulty": "easy",
        "question": "BLIP的全称是什么？",
        "options": [
            "A. Bootstrapping Language-Image Pre-training",
            "B. Bidirectional Language-Image Processing",
            "C. Basic Language-Image Pretraining",
            "D. Balanced Language-Image Prediction"
        ],
        "correct": 0,
        "explanation": "**BLIP全称**：Bootstrapping Language-Image Pre-training（自举语言-图像预训练）\n\n**名称含义**：\n- **Bootstrapping**：自举学习，通过模型本身改进训练数据\n- **Language-Image**：多模态语言和视觉理解\n- **Pre-training**：大规模预训练策略\n\n**核心创新**：\n通过Caption和Filter两个模块自动改进网络数据质量，解决了现有数据集噪声问题。"
    },
    {
        "id": 184,
        "type": "选择",
        "topic": "BLIP",
        "difficulty": "medium",
        "question": "BLIP的核心贡献是什么？",
        "options": [
            "A. 提出了新的注意力机制",
            "B. 设计了统一的多任务架构和自举数据学习方法",
            "C. 增加了模型参数量",
            "D. 改进了优化算法"
        ],
        "correct": 1,
        "explanation": "**BLIP的两大核心贡献**：\n\n**1. 统一多任务架构（MED: Multimodal mixture of Encoder-Decoder）**：\n\n**架构设计**：\n- **图像编码器**：ViT\n- **文本编码器**：BERT-style双向Transformer  \n- **图像-文本编码器**：Cross-attention fusion\n- **文本解码器**：GPT-style单向Transformer\n\n**支持任务**：\n```python\n# 理解任务（双向）\nimage_text_matching()    # 图文匹配\nimage_text_contrastive() # 对比学习\n\n# 生成任务（单向）\nimage_captioning()       # 图像描述\nvisual_question_answering() # 视觉问答\n```\n\n**2. 自举数据学习（CapFilt）**：\n\n**Captioner**：\n- 为网络图像生成更准确的描述\n- 替换原始噪声标注\n\n**Filter**：\n- 去除低质量图文对\n- 基于图文匹配分数筛选\n\n**自举循环**：\n```\n原始数据 → Captioner生成标注 → Filter过滤 → 清洁数据 → 训练更好模型\n```\n\n**效果**：\n- 在多个视觉语言任务上达到SOTA\n- 证明了数据质量比数量更重要\n- 为后续多模态模型奠定基础"
    },
    {
        "id": 185,
        "type": "选择",
        "topic": "BLIP",
        "difficulty": "medium",
        "question": "BLIP的MED（Multimodal mixture of Encoder-Decoder）混合架构包括哪些组件？",
        "options": [
            "A. 图像编码器 + 文本编码器 + 分类器",
            "B. 单模态编码器 + 图文编码器 + 图文解码器",
            "C. CNN + RNN + Transformer",
            "D. Q-Former + 投影层 + 语言模型"
        ],
        "correct": 1,
        "explanation": "**BLIP的MED架构详解**：\n\n**三大核心组件**：\n\n**1. 单模态编码器（Unimodal Encoder）**：\n```python\nclass UnimodalEncoder:\n    def __init__(self):\n        self.image_encoder = ViT()  # 视觉编码器\n        self.text_encoder = BERTEncoder()  # 文本编码器（双向）\n    \n    def forward(self, image=None, text=None):\n        if image is not None:\n            image_features = self.image_encoder(image)\n        if text is not None:\n            text_features = self.text_encoder(text)\n        return image_features, text_features\n```\n- **作用**：独立提取图像和文本特征\n- **用于**：对比学习（ITC）任务\n\n**2. 图文编码器（Image-Grounded Text Encoder）**：\n```python\nclass ImageGroundedTextEncoder:\n    def __init__(self):\n        self.text_encoder = BERTEncoder()  # 双向\n        self.cross_attention = CrossAttention()  # 关键！\n    \n    def forward(self, image_features, text):\n        text_features = self.text_encoder(text)\n        # 文本特征与图像特征交互\n        fused_features = self.cross_attention(\n            query=text_features,\n            key_value=image_features\n        )\n        return fused_features\n```\n- **作用**：让文本表示能够\"看到\"图像信息\n- **用于**：图文匹配（ITM）任务\n\n**3. 图文解码器（Image-Grounded Text Decoder）**：\n```python\nclass ImageGroundedTextDecoder:\n    def __init__(self):\n        self.text_decoder = GPTDecoder()  # 单向\n        self.cross_attention = CrossAttention()\n    \n    def forward(self, image_features, text_prefix):\n        # 自回归生成，同时关注图像\n        generated_text = self.text_decoder.generate(\n            prefix=text_prefix,\n            image_context=image_features\n        )\n        return generated_text\n```\n- **作用**：基于图像生成文本描述\n- **用于**：语言模型（LM）/图像描述任务\n\n**架构统一性**：\n\n```python\nclass BLIP_MED:\n    def __init__(self):\n        # 共享的图像编码器\n        self.image_encoder = ViT()\n        \n        # 三个文本处理分支\n        self.text_encoder = BERTEncoder()  # 双向，用于ITC和ITM\n        self.text_decoder = GPTDecoder()   # 单向，用于LM\n    \n    def forward(self, image, text, task='itc'):\n        # 图像特征（共享）\n        image_feat = self.image_encoder(image)\n        \n        if task == 'itc':  # 对比学习\n            text_feat = self.text_encoder(text)\n            return image_feat, text_feat\n        \n        elif task == 'itm':  # 图文匹配\n            fused_feat = self.text_encoder(\n                text, \n                image_context=image_feat  # Cross-attention\n            )\n            return fused_feat\n        \n        elif task == 'lm':  # 文本生成\n            generated = self.text_decoder.generate(\n                image_context=image_feat\n            )\n            return generated\n```\n\n**为什么叫\"混合\"（Mixture）？**\n- 混合了**编码器**（双向）和**解码器**（单向）\n- 混合了**单模态**处理和**跨模态**融合\n- 混合了**理解**任务和**生成**任务\n\n**设计优势**：\n1. **参数共享**：图像编码器在所有任务间共享\n2. **任务互补**：理解和生成相互促进\n3. **统一框架**：一个模型支持多种任务\n4. **灵活切换**：推理时可选择不同模式"
    },
    {
        "id": 186,
        "type": "选择",
        "topic": "BLIP",
        "difficulty": "easy",
        "question": "BLIP训练中的ITC（Image-Text Contrastive）任务的主要作用是什么？",
        "options": [
            "A. 生成图像描述文本",
            "B. 学习对齐的图文表示，提取全局语义特征",
            "C. 判断图文是否匹配",
            "D. 去除噪声数据"
        ],
        "correct": 1,
        "explanation": "**ITC任务详解**（Image-Text Contrastive Learning）：\n\n**核心目标**：学习对齐的图像-文本表示空间\n\n**工作原理**：\n```python\ndef itc_loss(image_features, text_features, temperature=0.07):\n    \"\"\"\n    对比学习损失\n    \"\"\"\n    # 归一化特征\n    image_features = F.normalize(image_features, dim=-1)\n    text_features = F.normalize(text_features, dim=-1)\n    \n    # 计算相似度矩阵 [batch_size, batch_size]\n    logits = torch.matmul(image_features, text_features.T) / temperature\n    \n    # 对角线是正样本对\n    labels = torch.arange(len(logits))\n    \n    # 双向对比损失\n    loss_i2t = F.cross_entropy(logits, labels)  # 图像→文本\n    loss_t2i = F.cross_entropy(logits.T, labels)  # 文本→图像\n    \n    return (loss_i2t + loss_t2i) / 2\n```\n\n**主要作用**：\n\n**1. 全局语义对齐**：\n```python\n# ITC学习的是全局级别的对应关系\n图像: [一只猫坐在沙发上]\n文本: \"a cat sitting on a sofa\"\n\n# ITC确保：\n- 这对图文的特征在向量空间中靠近\n- 与其他不匹配的图文特征远离\n```\n\n**2. 特征提取**：\n- 使用**单模态编码器**独立处理\n- 不涉及跨模态交互\n- 输出紧凑的全局表示向量\n\n**3. 为下游任务提供基础**：\n```python\n# ITC学到的特征可用于：\n# - 图像检索：给定文本，找最匹配的图像\n# - 文本检索：给定图像，找最匹配的文本\n# - 零样本分类：类似CLIP的应用方式\n\nimage_feat = image_encoder(image)  # [1, 768]\ntext_feats = text_encoder(candidate_texts)  # [N, 768]\n\n# 计算相似度\nsimilarity = image_feat @ text_feats.T  # [1, N]\nbest_match = similarity.argmax()  # 最匹配的文本\n```\n\n**与CLIP的ITC对比**：\n\n| 方面 | CLIP | BLIP |\n|------|------|------|\n| 训练目标 | 唯一目标 | 三个目标之一 |\n| 数据质量 | 噪声较多 | CapFilt清洗 |\n| batch size | 32,768 | 相对较小 |\n| 应用重点 | 零样本分类 | 多任务基础 |\n\n**ITC的优势**：\n- ✅ **高效**：不需要token级别的交互\n- ✅ **可扩展**：batch越大效果越好\n- ✅ **通用**：适用于多种检索任务\n- ✅ **互补**：与ITM和LM协同提升性能\n\n**训练技巧**：\n```python\n# 动量更新（类似CLIP）\nwith torch.no_grad():\n    # 使用动量编码器获取更稳定的负样本\n    momentum_image_feat = momentum_image_encoder(image)\n    momentum_text_feat = momentum_text_encoder(text)\n\n# 增加负样本多样性\nall_image_feats = concat_all_gather(image_features)\nall_text_feats = concat_all_gather(text_features)\n```\n\n**总结**：ITC是BLIP多任务学习的基础，提供全局语义对齐能力，为后续的精细理解（ITM）和生成（LM）任务奠定基础。"
    },
    {
        "id": 187,
        "type": "选择",
        "topic": "BLIP",
        "difficulty": "easy",
        "question": "BLIP训练中的ITM（Image-Text Matching）任务的主要作用是什么？",
        "options": [
            "A. 学习全局图文对比特征",
            "B. 细粒度判断图文是否匹配，实现深度跨模态融合",
            "C. 生成图像描述",
            "D. 提取独立的图像特征"
        ],
        "correct": 1,
        "explanation": "**ITM任务详解**（Image-Text Matching）：\n\n**核心目标**：细粒度的图文匹配理解，通过深度交互学习精确对应关系\n\n**工作原理**：\n```python\ndef itm_forward(self, image, text):\n    \"\"\"\n    ITM使用图文编码器（带Cross-Attention）\n    \"\"\"\n    # 1. 提取图像特征\n    image_features = self.image_encoder(image)  # [B, 257, 768]\n    \n    # 2. 文本编码 + 跨模态融合\n    text_embeds = self.text_embed(text)  # [B, L, 768]\n    \n    # 3. Cross-Attention：文本关注图像\n    fused_features = self.image_grounded_text_encoder(\n        text_embeds=text_embeds,\n        image_features=image_features  # Key & Value\n    )  # [B, L, 768]\n    \n    # 4. 分类判断匹配/不匹配\n    cls_output = fused_features[:, 0]  # [CLS] token\n    logits = self.itm_head(cls_output)  # [B, 2]\n    \n    return logits  # [match, not_match]\n\ndef itm_loss(logits, labels):\n    # labels: 1表示匹配，0表示不匹配\n    return F.cross_entropy(logits, labels)\n```\n\n**主要作用**：\n\n**1. 细粒度理解**：\n```python\n# ITC：全局级别\n图像全局 ←→ 文本全局\n\n# ITM：细粒度级别  \n图像局部区域 ←→ 文本具体词语\n\n# 示例：\n图像：[一只黑色的猫坐在红色沙发上]\n文本：\"a black cat on a red sofa\"\n\n# ITM能够理解：\n- \"black\" 对应 猫的颜色区域\n- \"cat\" 对应 猫的整体区域\n- \"red\" 对应 沙发的颜色\n- \"sofa\" 对应 沙发区域\n- \"on\" 对应 猫和沙发的空间关系\n```\n\n**2. 深度跨模态交互**：\n```python\n# Cross-Attention机制\nclass CrossAttention(nn.Module):\n    def forward(self, text_features, image_features):\n        # 文本作为Query，图像作为Key/Value\n        attention_scores = text_features @ image_features.T\n        attention_weights = F.softmax(attention_scores, dim=-1)\n        \n        # 每个文本token都能关注所有图像patch\n        attended_features = attention_weights @ image_features\n        return attended_features\n```\n\n**3. 负样本挖掘**：\n```python\ndef create_itm_samples(image, text, hard_negative_mining=True):\n    \"\"\"\n    构造ITM训练样本\n    \"\"\"\n    # 正样本：真实配对\n    positive_samples = [(image, text, label=1)]\n    \n    # 负样本：错误配对\n    if hard_negative_mining:\n        # 困难负样本：相似度高但不匹配\n        # 使用ITC的相似度找到\"看起来像\"的错误配对\n        with torch.no_grad():\n            similarity = compute_itc_similarity(image, all_texts)\n            hard_negatives_idx = similarity.topk(k=5)[1]\n        \n        negative_samples = [\n            (image, all_texts[idx], label=0) \n            for idx in hard_negatives_idx\n        ]\n    else:\n        # 简单负样本：随机配对\n        negative_samples = [(image, random_text, label=0)]\n    \n    return positive_samples + negative_samples\n```\n\n**4. 提升VQA等下游任务**：\n```python\n# ITM预训练的模型可以直接用于VQA\nclass VQAModel(BLIP_ITM):\n    def forward(self, image, question):\n        # 复用ITM的跨模态编码器\n        fused_features = self.image_grounded_text_encoder(\n            text=question,\n            image=image\n        )\n        \n        # 答案分类头\n        answer_logits = self.answer_head(fused_features)\n        return answer_logits\n```\n\n**ITC vs ITM 对比**：\n\n| 方面 | ITC | ITM |\n|------|-----|-----|\n| 交互深度 | 浅层（最后相似度） | 深层（Cross-Attention） |\n| 编码器 | 单模态编码器 | 图文编码器 |\n| 粒度 | 全局级别 | Token级别 |\n| 计算量 | 小 | 大 |\n| 应用 | 检索、零样本 | VQA、细粒度理解 |\n\n**训练示例**：\n```python\n# Batch内样本\nbatch = {\n    'image': [img1, img2, img3, img4],\n    'text': [txt1, txt2, txt3, txt4]\n}\n\n# ITM训练\nfor i in range(batch_size):\n    # 正样本\n    pos_logits = model.itm(batch['image'][i], batch['text'][i])\n    pos_loss = F.cross_entropy(pos_logits, label=1)\n    \n    # 负样本（随机或困难采样）\n    neg_text_idx = sample_negative(i, batch_size)\n    neg_logits = model.itm(batch['image'][i], batch['text'][neg_text_idx])\n    neg_loss = F.cross_entropy(neg_logits, label=0)\n    \n    total_loss += (pos_loss + neg_loss) / 2\n```\n\n**总结**：ITM通过Cross-Attention实现深度跨模态融合，学习细粒度的图文对应关系，是BLIP多任务架构中的关键组件，为需要精确理解的下游任务（如VQA）提供强大支持。"
    },
    {
        "id": 188,
        "type": "选择",
        "topic": "BLIP",
        "difficulty": "easy",
        "question": "BLIP训练中的LM（Language Modeling）任务的主要作用是什么？",
        "options": [
            "A. 判断图文是否匹配",
            "B. 学习全局对比特征",
            "C. 基于图像生成文本描述，赋予模型生成能力",
            "D. 提取图像的视觉特征"
        ],
        "correct": 2,
        "explanation": "**LM任务详解**（Language Modeling / Image Captioning）：\n\n**核心目标**：赋予模型基于图像生成文本的能力\n\n**工作原理**：\n```python\ndef lm_forward(self, image, text_prefix=None):\n    \"\"\"\n    LM使用图文解码器（Causal，单向）\n    \"\"\"\n    # 1. 提取图像特征\n    image_features = self.image_encoder(image)  # [B, 257, 768]\n    \n    # 2. 文本自回归解码\n    if text_prefix is None:\n        text_prefix = [\"[BOS]\"]  # 开始符号\n    \n    # 3. 解码器：单向生成 + Cross-Attention到图像\n    generated_text = self.image_grounded_text_decoder(\n        text_prefix=text_prefix,\n        image_features=image_features,\n        max_length=50\n    )\n    \n    return generated_text\n\ndef lm_loss(logits, target_tokens):\n    \"\"\"\n    自回归语言模型损失\n    \"\"\"\n    # 预测下一个token\n    loss = F.cross_entropy(\n        logits[:, :-1].reshape(-1, vocab_size),  # 预测\n        target_tokens[:, 1:].reshape(-1)  # 目标（右移）\n    )\n    return loss\n```\n\n**主要作用**：\n\n**1. 图像描述生成（Image Captioning）**：\n```python\n# 给定图像，生成自然语言描述\nimage = load_image(\"cat_on_sofa.jpg\")\ncaption = model.generate_caption(image)\n\n# 输出：\"A black cat is sitting on a red sofa.\"\n```\n\n**2. 自回归生成过程**：\n```python\nclass ImageGroundedTextDecoder:\n    def generate(self, image_features, max_length=50):\n        \"\"\"\n        逐个token生成文本\n        \"\"\"\n        generated = [\"[BOS]\"]\n        \n        for step in range(max_length):\n            # 1. 编码已生成的文本\n            text_embeds = self.embed_tokens(generated)\n            \n            # 2. 自注意力（只看之前的token）\n            text_features = self.self_attention(\n                text_embeds, \n                causal_mask=True  # Masked Attention\n            )\n            \n            # 3. Cross-Attention到图像\n            fused_features = self.cross_attention(\n                query=text_features,\n                key_value=image_features\n            )\n            \n            # 4. 预测下一个token\n            logits = self.lm_head(fused_features[-1])  # 最后一个位置\n            next_token = logits.argmax()\n            \n            if next_token == \"[EOS]\":\n                break\n            \n            generated.append(next_token)\n        \n        return generated\n```\n\n**3. 支持CapFilt中的Captioner**：\n```python\n# BLIP的自举数据学习\nclass Captioner:\n    def __init__(self, blip_lm):\n        self.model = blip_lm  # 使用LM任务训练的模型\n    \n    def generate_caption(self, web_image):\n        \"\"\"\n        为网络图像生成高质量描述\n        替换原始的噪声标注\n        \"\"\"\n        # 使用训练好的LM能力\n        clean_caption = self.model.generate_caption(web_image)\n        return clean_caption\n\n# 数据清洗流程\nfor image, noisy_caption in web_data:\n    # 用LM生成新的描述\n    synthetic_caption = captioner.generate_caption(image)\n    \n    # 替换原始噪声标注\n    if filter.is_high_quality(image, synthetic_caption):\n        clean_data.append((image, synthetic_caption))\n```\n\n**4. 多模态理解的基础**：\n```python\n# LM训练迫使模型理解图像内容\n# 例如生成：\"A person is playing tennis\"\n\n# 模型必须识别：\n- 对象：person, tennis racket, ball\n- 动作：playing  \n- 场景：tennis court\n- 关系：person-racket, racket-ball\n\n# 这些理解能力可迁移到其他任务\n```\n\n**LM的特殊设计**：\n\n**单向 vs 双向**：\n```python\n# ITM使用双向编码器（BERT-style）\n[CLS] cat [SEP] sitting [SEP] sofa [SEP]\n  ↕     ↕         ↕          ↕          ↕\n  所有token互相可见（双向注意力）\n\n# LM使用单向解码器（GPT-style）  \n[BOS] → A → black → cat → is → sitting → [EOS]\n        ↓     ↓      ↓    ↓      ↓         ↓\n       只能看到之前的token（Causal Mask）\n```\n\n**与CLIP对比**：\n\n| 能力 | CLIP | BLIP |\n|------|------|------|\n| 理解 | ✅ 强 | ✅ 强 |\n| 生成 | ❌ 无 | ✅ 有（LM） |\n| 应用 | 分类、检索 | 分类、检索、描述、VQA |\n\n**训练示例**：\n```python\n# 训练数据\nsample = {\n    'image': cat_image,\n    'caption': \"A black cat is sitting on a red sofa.\"\n}\n\n# LM训练\nimage_feat = image_encoder(sample['image'])\ntext_tokens = tokenize(sample['caption'])  # [BOS, A, black, cat, ..., sofa, ., EOS]\n\n# 自回归损失\nfor t in range(len(text_tokens) - 1):\n    # 输入：[BOS, A, black, ..., t]\n    # 目标：预测 t+1\n    \n    logits = decoder(\n        text_tokens[:t+1], \n        image_context=image_feat\n    )\n    \n    loss += F.cross_entropy(\n        logits[-1],  # 预测的下一个token\n        text_tokens[t+1]  # 真实的下一个token  \n    )\n```\n\n**应用场景**：\n- 📝 **图像描述**：自动生成caption\n- ❓ **视觉问答**：基于图像回答问题\n- 📖 **图文生成**：创意写作、广告文案\n- 🔍 **图像理解**：辅助视障人士\n- 🤖 **多模态助手**：LLaVA等应用的基础\n\n**总结**：LM任务赋予BLIP生成能力，使其不仅能理解图像，还能用自然语言描述，是实现完整多模态AI系统的关键组件。"
    },
    {
        "id": 189,
        "type": "选择",
        "topic": "BLIP",
        "difficulty": "medium",
        "question": "BLIP中ITC和ITM两个任务的主要区别是什么？",
        "options": [
            "A. ITC用于生成，ITM用于理解",
            "B. ITC是全局对比不涉及交互，ITM是细粒度匹配有深度交互",
            "C. ITC使用解码器，ITM使用编码器",
            "D. ITC用于训练，ITM用于推理"
        ],
        "correct": 1,
        "explanation": "**ITC vs ITM 深度对比**：\n\n**核心区别总结**：\n\n| 维度 | ITC（Image-Text Contrastive） | ITM（Image-Text Matching） |\n|------|------------------------------|---------------------------|\n| **交互深度** | 无交互，独立编码 | 深度交互，Cross-Attention |\n| **使用编码器** | 单模态编码器 | 图文编码器（带CA） |\n| **特征粒度** | 全局级别 | Token级别 |\n| **学习目标** | 整体语义对齐 | 细粒度对应关系 |\n| **计算复杂度** | O(n) | O(n²) |\n| **应用场景** | 检索、零样本分类 | VQA、精确理解 |\n\n---\n\n**1. 架构差异**：\n\n**ITC架构**：\n```python\nclass ITC_Branch:\n    def __init__(self):\n        self.image_encoder = ViT()  # 独立\n        self.text_encoder = BERT()  # 独立\n        # 无交互层！\n    \n    def forward(self, image, text):\n        # 独立编码\n        img_feat = self.image_encoder(image)  # [B, 768]\n        txt_feat = self.text_encoder(text)    # [B, 768]\n        \n        # 最后才计算相似度\n        similarity = img_feat @ txt_feat.T  # [B, B]\n        \n        return similarity\n```\n\n**ITM架构**：\n```python\nclass ITM_Branch:\n    def __init__(self):\n        self.image_encoder = ViT()  # 共享\n        self.image_grounded_text_encoder = BERT_with_CrossAttention()\n        # 有Cross-Attention！\n    \n    def forward(self, image, text):\n        # 图像编码\n        img_feat = self.image_encoder(image)  # [B, 257, 768]\n        \n        # 文本编码 + 跨模态融合\n        fused_feat = self.image_grounded_text_encoder(\n            text=text,\n            image_features=img_feat  # 深度交互\n        )  # [B, L, 768]\n        \n        # 二分类：匹配/不匹配\n        logits = self.itm_head(fused_feat[:, 0])  # [B, 2]\n        \n        return logits\n```\n\n---\n\n**2. 交互方式对比**：\n\n**ITC：No Interaction（双塔架构）**\n```\n图像 → Image Encoder → [全局特征向量]\n                            ↓\n                      余弦相似度\n                            ↑\n文本 → Text Encoder  → [全局特征向量]\n\n特点：\n- 图像和文本分别编码\n- 没有信息交换\n- 最后只通过点积交互\n```\n\n**ITM：Deep Interaction（Cross-Attention）**\n```\n图像 → Image Encoder → [Patch特征] ─┐\n                                    ↓\n                            Cross-Attention\n                                    ↑\n文本 → Text Embeddings ─────────────┘\n        ↓\n   Text Encoder with CA → [融合特征]\n        ↓\n   ITM分类头 → [match/not_match]\n\n特点：\n- 文本token关注图像patch\n- 每层都有信息交换  \n- 深度语义融合\n```\n\n---\n\n**3. Cross-Attention详解**：\n\n```python\n# ITM中的Cross-Attention\nclass CrossAttentionLayer(nn.Module):\n    def forward(self, text_features, image_features):\n        \"\"\"\n        text_features: [B, L_text, D]  # 文本序列\n        image_features: [B, L_img, D]  # 图像patches\n        \"\"\"\n        # Query来自文本\n        Q = self.query_proj(text_features)  # [B, L_text, D]\n        \n        # Key和Value来自图像\n        K = self.key_proj(image_features)    # [B, L_img, D]\n        V = self.value_proj(image_features)  # [B, L_img, D]\n        \n        # Attention: 每个文本token关注所有图像patch\n        attention_scores = Q @ K.T / sqrt(D)  # [B, L_text, L_img]\n        attention_weights = F.softmax(attention_scores, dim=-1)\n        \n        # 加权聚合图像信息\n        attended_features = attention_weights @ V  # [B, L_text, D]\n        \n        # 与原始文本特征融合\n        output = text_features + attended_features\n        \n        return output\n\n# 可视化：哪个文本token关注哪些图像区域\n# 例如：\n# \"cat\" token → 高度关注猫的patch\n# \"red\" token → 高度关注沙发颜色的patch  \n# \"sitting\" token → 关注猫和沙发接触区域的patch\n```\n\n---\n\n**4. 学习目标差异**：\n\n**ITC学习的是**：\n```python\n# 全局语义一致性\n图像整体 ←→ 文本整体\n\n# 训练信号来自：\n正样本对相似度↑\n负样本对相似度↓\n\n# 学到的能力：\n- 图文检索\n- 零样本分类\n- 粗粒度匹配\n```\n\n**ITM学习的是**：\n```python\n# 细粒度对应关系\n图像局部 ←→ 文本片段\n\n# 训练信号来自：\n匹配的图文对 → label=1\n不匹配的图文对 → label=0\n\n# 学到的能力：\n- 精确的图文理解\n- 区域-词语对应\n- 复杂推理能力\n```\n\n---\n\n**5. 实际案例对比**：\n\n**场景**：图像显示\"一只黑猫坐在红色沙发上\"\n\n**ITC的处理**：\n```python\n# Query 1\nimage = [黑猫+红沙发的整体视觉]\ntext1 = \"a black cat on a red sofa\"  ✅ 高相似度\ntext2 = \"a white dog on a blue chair\"  ❌ 低相似度\n\n# Query 2（混淆样本）\ntext3 = \"a black dog on a red sofa\"  ⚠️ 可能有中等相似度\n# ITC可能难以区分，因为只看全局\n```\n\n**ITM的处理**：\n```python\n# 正样本\nimage + \"a black cat on a red sofa\" \n→ ITM输出: [0.95 match, 0.05 not_match] ✅\n\n# 负样本（困难）\nimage + \"a black dog on a red sofa\"\n→ Cross-Attention会发现：\n  - \"black\" ✅ 匹配\n  - \"dog\" ❌ 不匹配（图像中是猫）\n  - \"red\" ✅ 匹配\n  - \"sofa\" ✅ 匹配\n→ ITM输出: [0.15 match, 0.85 not_match] ❌\n\n# ITM能够精确识别细节差异！\n```\n\n---\n\n**6. 计算效率对比**：\n\n**ITC**：\n```python\n# 复杂度：O(B * D)\nimage_feat = image_encoder(image)  # B次前向传播\ntext_feat = text_encoder(text)      # B次前向传播\nsimilarity = image_feat @ text_feat.T  # O(B²) 但很快\n\n总计算量：小\n适合：大规模检索\n```\n\n**ITM**：\n```python\n# 复杂度：O(B * L_text * L_img * D)\nfor each sample:\n    for each text token:\n        for each image patch:\n            compute cross-attention  # 大量计算\n\n总计算量：大（慢100-1000倍）\n适合：精确理解任务\n```\n\n---\n\n**7. 协同作用**：\n\n```python\n# BLIP的多任务训练\ntotal_loss = w1 * L_ITC + w2 * L_ITM + w3 * L_LM\n\n# 三者协同：\nITC：提供基础对齐 → 为ITM和LM打基础\n↓\nITM：学习细粒度理解 → 提升精确度\n↓  \nLM：赋予生成能力 → 完整的多模态系统\n```\n\n**互补优势**：\n- ITC的高效性 + ITM的准确性\n- ITC的全局视野 + ITM的局部细节\n- ITC的检索能力 + ITM的理解深度\n\n---\n\n**8. 应用选择建议**：\n\n**使用ITC的场景**：\n- ✅ 大规模图文检索\n- ✅ 实时推荐系统\n- ✅ 零样本分类\n- ✅ 需要快速推理\n\n**使用ITM的场景**：\n- ✅ 视觉问答（VQA）\n- ✅ 图文匹配判断\n- ✅ 需要精确理解\n- ✅ 细粒度任务\n\n**总结**：ITC和ITM是BLIP多任务架构中的两个核心组件，ITC提供高效的全局对齐，ITM提供精确的细粒度理解，两者相辅相成，共同支撑BLIP在多种视觉-语言任务上的优异表现。"
    },
    {
        "id": 190,
        "type": "简答",
        "topic": "BLIP",
        "difficulty": "medium",
        "question": "BLIP与CLIP相比有什么主要区别？各自适用于什么场景？",
        "answer": "BLIP支持理解+生成，有深度跨模态交互，适合复杂多模态任务。CLIP专注对比学习，适合零样本分类和检索。BLIP更强大但计算开销更大",
        "explanation": "**BLIP vs CLIP详细对比**：\n\n**架构差异**：\n\n**CLIP**：\n```python\n# 双塔独立编码\nimage_features = image_encoder(image)\ntext_features = text_encoder(text)\nsimilarity = cosine_sim(image_features, text_features)\n```\n\n**BLIP**：\n```python\n# 深度交互融合\nimage_features = image_encoder(image)\ntext_features = text_encoder(text)\nfused_features = cross_attention(image_features, text_features)\noutput = task_head(fused_features)\n```\n\n**功能对比**：\n\n| 方面 | CLIP | BLIP |\n|------|------|------|\n| 任务类型 | 理解（分类、检索） | 理解+生成 |\n| 交互方式 | 浅层相似度计算 | 深层跨模态融合 |\n| 零样本能力 | 强 | 中等 |\n| 生成能力 | 无 | 强 |\n| 计算开销 | 低 | 高 |\n| 训练复杂度 | 简单 | 复杂 |\n\n**适用场景**：\n\n**CLIP优势场景**：\n- **零样本分类**：新类别图像分类\n- **图文检索**：大规模搜索引擎\n- **内容理解**：快速图像标注\n- **相似度计算**：推荐系统\n- **实时应用**：计算资源受限\n\n**BLIP优势场景**：\n- **图像描述**：自动生成caption\n- **视觉问答**：复杂推理任务\n- **多轮对话**：视觉聊天机器人\n- **内容创作**：辅助写作、创意生成\n- **教育应用**：图像解释、知识问答"
    },
    {
        "id": 191,
        "type": "选择",
        "topic": "BLIP2",
        "difficulty": "easy",
        "question": "BLIP-2相比BLIP最重要的创新是什么？",
        "options": [
            "A. 更大的模型参数量",
            "B. 引入Q-Former作为模态桥梁",
            "C. 使用更多的训练数据",
            "D. 改进的损失函数"
        ],
        "correct": 1,
        "explanation": "**BLIP-2的核心创新：Q-Former（Querying Transformer）**\n\n**设计动机**：\n- 解决视觉和语言模态的gap\n- 充分利用预训练的大型LLM\n- 避免从头训练大模型的巨大成本\n\n**Q-Former架构**：\n```python\nclass QFormer:\n    def __init__(self):\n        self.query_tokens = nn.Parameter(torch.randn(32, hidden_dim))  # 可学习查询\n        self.transformer = BertModel()  # 基于BERT\n        \n    def forward(self, image_features):\n        # Query tokens与图像特征交互\n        outputs = self.transformer(\n            query_embeds=self.query_tokens,\n            encoder_hidden_states=image_features,\n            use_cross_attention=True\n        )\n        return outputs.last_hidden_state\n```\n\n**关键作用**：\n1. **模态对齐**：将视觉特征转换为文本LLM能理解的表示\n2. **信息压缩**：从大量图像patch中提取关键信息\n3. **接口标准化**：为不同LLM提供统一接口\n4. **效率提升**：只需训练轻量级Q-Former，无需微调大型LLM"
    },
    {
        "id": 192,
        "type": "选择",
        "topic": "BLIP2",
        "difficulty": "medium",
        "question": "BLIP-2的训练采用了什么策略来利用大型语言模型？",
        "options": [
            "A. 完全微调整个模型",
            "B. 冻结预训练模型，只训练Q-Former",
            "C. 只微调语言模型的最后几层",
            "D. 使用知识蒸馏"
        ],
        "correct": 1,
        "explanation": "**BLIP-2的冻结训练策略**：\n\n**核心思想**：保持预训练模型不变，只训练连接桥梁\n\n**具体实现**：\n```python\nclass BLIP2:\n    def __init__(self):\n        # 冻结的组件\n        self.image_encoder = ViT().eval()  # 冻结\n        self.llm = T5ForConditionalGeneration.from_pretrained(\"t5-xl\").eval()  # 冻结\n        \n        # 可训练的组件\n        self.qformer = QFormer()  # 只有这个训练\n        \n        # 冻结参数\n        for param in self.image_encoder.parameters():\n            param.requires_grad = False\n        for param in self.llm.parameters():\n            param.requires_grad = False\n```\n\n**冻结策略优势**：\n\n**1. 计算效率**：\n- 只需计算Q-Former的梯度\n- 大幅减少显存需求\n- 训练速度显著提升\n\n**2. 稳定性**：\n- 避免破坏预训练模型的知识\n- 减少灾难性遗忘风险\n- 训练过程更稳定\n\n**3. 可复用性**：\n- 同一个Q-Former可适配不同LLM\n- 便于模块化设计和升级\n- 降低重复训练成本\n\n**参数对比**：\n- 总参数：~7B（主要是冻结的LLM）\n- 可训练参数：~188M（仅Q-Former）\n- 训练效率提升：>10x"
    },
    {
        "id": 193,
        "type": "简答",
        "topic": "BLIP2",
        "difficulty": "medium",
        "question": "Q-Former的设计原理是什么？它如何解决视觉-语言模态gap问题？",
        "answer": "Q-Former使用可学习的query tokens通过cross-attention从图像中提取信息，充当视觉和语言模态的桥梁。它将高维图像特征压缩为固定数量的语义tokens，便于LLM理解",
        "explanation": "**Q-Former设计原理详解**：\n\n**核心机制**：\n\n**1. 可学习的Query Tokens**：\n```python\n# 32个可学习的查询向量\nself.query_tokens = nn.Parameter(torch.randn(1, 32, 768))\n```\n- 类似\"主动提问\"机制\n- 通过训练学会从图像中提取什么信息\n\n**2. 三种注意力机制**：\n```python\n# Self-attention: Query之间交互\nqueries = self_attention(queries)\n\n# Cross-attention: Query从图像提取信息  \nqueries = cross_attention(\n    query=queries,\n    key_value=image_features\n)\n\n# Feed-forward: 非线性变换\nqueries = feed_forward(queries)\n```\n\n**3. 信息压缩**：\n- 输入：256个图像patch\n- 输出：32个语义token\n- 去除冗余，保留关键信息\n\n**解决模态gap的方式**：\n\n**语义对齐**：\n- Query学习语言概念对应的视觉模式\n- 建立视觉-语言的映射关系\n\n**结构转换**：\n- 空间邻近 → 语义相关\n- 视觉相似 → 概念相似\n- 位置信息 → 语法结构\n\n**动态适应**：\n- 不同query关注不同视觉方面\n- 根据下游任务调整策略"
    },
    {
        "id": 194,
        "type": "选择",
        "topic": "LLaVA",
        "difficulty": "easy",
        "question": "LLaVA的全称是什么？",
        "options": [
            "A. Large Language and Vision Assistant",
            "B. Language Learning Visual Assistant",
            "C. Large Language Vision Architecture",
            "D. Linear Language Visual Attention"
        ],
        "correct": 0,
        "explanation": "**LLaVA全称**：Large Language and Vision Assistant（大型语言和视觉助手）\n\n**名称含义**：\n- **Large Language**：基于大型语言模型\n- **Vision**：具备视觉理解能力\n- **Assistant**：面向助手/对话应用\n\n**核心定位**：\n将视觉理解能力集成到对话式AI助手中，实现多模态交互。"
    },
    {
        "id": 195,
        "type": "选择",
        "topic": "LLaVA",
        "difficulty": "easy",
        "question": "LLaVA的主要架构组成包括哪些？",
        "options": [
            "A. 图像编码器 + 文本编码器 + 分类器",
            "B. 视觉编码器 + 投影层 + 语言模型",
            "C. CNN + RNN + Transformer",
            "D. 编码器 + 解码器 + 注意力机制"
        ],
        "correct": 1,
        "explanation": "**LLaVA架构组成**：\n\n**1. 视觉编码器**：\n```python\nvision_encoder = CLIPVisionModel.from_pretrained(\"openai/clip-vit-large-patch14\")\nimage_features = vision_encoder(images)\n```\n- 提取图像的视觉特征\n- 通常使用CLIP ViT模型\n\n**2. 投影层**：\n```python\n# 简单的线性投影或MLP\nclass VisionProjector(nn.Module):\n    def __init__(self, vision_dim=1024, llm_dim=4096):\n        self.projection = nn.Linear(vision_dim, llm_dim)\n```\n- 将视觉特征映射到LLM空间\n- 可训练的对齐模块\n\n**3. 语言模型**：\n```python\nllm = LlamaForCausalLM.from_pretrained(\"lmsys/vicuna-7b-v1.5\")\n\n# 多模态输入处理\nvision_embeds = self.projector(vision_features)\ntext_embeds = self.llm.get_input_embeddings()(text_tokens)\ninputs_embeds = torch.cat([vision_embeds, text_embeds], dim=1)\n```\n- 处理多模态输入，生成回复\n- 支持指令跟随和对话"
    },
    {
        "id": 196,
        "type": "选择",
        "topic": "LLaVA",
        "difficulty": "medium",
        "question": "LLaVA的训练分为哪两个主要阶段？",
        "options": [
            "A. 预训练和微调",
            "B. 特征对齐预训练和视觉指令微调",
            "C. 视觉训练和语言训练",
            "D. 编码器训练和解码器训练"
        ],
        "correct": 1,
        "explanation": "**LLaVA的两阶段训练**：\n\n**阶段1：特征对齐预训练**\n- **目标**：学习视觉-语言基本对齐\n- **数据**：图像描述对（CC3M等）\n- **策略**：冻结视觉编码器和LLM，只训练投影层\n- **任务**：图像描述生成\n\n**阶段2：视觉指令微调**\n- **目标**：学习遵循多模态指令\n- **数据**：GPT-4生成的指令-回答对\n- **策略**：投影层+LLM可训练\n- **任务**：多样化的视觉指令跟随\n\n**关键特点**：\n- 两阶段渐进式学习\n- 数据质量重于数量\n- 充分利用预训练模型"
    },
    {
        "id": 197,
        "type": "选择",
        "topic": "LLaVA",
        "difficulty": "medium",
        "question": "LLaVA如何处理视觉指令数据的生成？",
        "options": [
            "A. 完全人工标注",
            "B. 使用GPT-4根据图像和现有数据生成多样化指令",
            "C. 从其他多模态模型迁移",
            "D. 使用传统的数据增强技术"
        ],
        "correct": 1,
        "explanation": "**LLaVA视觉指令数据生成**：\n\n**核心方法**：利用GPT-4生成多样化指令\n\n**生成流程**：\n\n1. **基础数据**：图像+描述\n2. **GPT-4生成**：基于描述生成多样化问答\n3. **任务覆盖**：\n   - 对象识别和计数\n   - 空间关系描述\n   - 活动和动作识别\n   - 情感和审美分析\n   - 推理和推断\n\n```python\nprompt = f\"\"\"\n基于图像描述: \"{caption}\"\n\n生成多样化的对话式问答对，包括：\n- 视觉细节和对象\n- 空间关系和布局\n- 活动和动作\n- 情感和审美\n- 推理和推断\n\"\"\"\n\nresponse = gpt4.generate(prompt)\n```\n\n**优势**：\n- 高质量且多样化\n- 成本低于人工标注\n- 可快速扩展到新领域"
    },
    {
        "id": 198,
        "type": "简答",
        "topic": "LLaVA",
        "difficulty": "medium",
        "question": "LLaVA与BLIP-2、GPT-4V等模型相比有什么优缺点？",
        "answer": "优点：完全开源、指令跟随能力强、部署灵活、社区活跃。缺点：相比GPT-4V性能有差距、OCR能力较弱、需要更多计算资源、在某些复杂推理任务上表现不如闭源模型",
        "explanation": "**LLaVA优缺点对比**：\n\n**vs BLIP-2**：\n- **LLaVA优势**：对话能力更强、架构更简洁、完全开源\n- **BLIP-2优势**：理解任务表现更好、数据效率更高\n\n**vs GPT-4V**：\n- **LLaVA优势**：\n  - 完全开源，无使用限制\n  - 本地部署，无API费用\n  - 数据隐私保护\n  - 可深度定制\n\n- **GPT-4V优势**：\n  - 综合性能更强\n  - 复杂推理能力更好\n  - OCR和图表理解更优\n  - 多语言支持更完善\n\n**应用场景选择**：\n\n**选择LLaVA**：\n- 需要定制化的应用\n- 对数据隐私要求高\n- 研究和教学用途\n- 长期大规模使用\n- 开源社区贡献\n\n**选择GPT-4V**：\n- 需要最高准确性\n- 复杂专业推理\n- 快速原型开发\n- 预算充足的商业应用"
    },
    {
        "id": 199,
        "type": "选择",
        "topic": "Bandits",
        "difficulty": "easy",
        "question": "多臂老虎机(Multi-Armed Bandits)问题中，\"探索-利用权衡\"指的是什么？",
        "options": [
            "A. 在收集新信息和使用已知最优选择之间做平衡",
            "B. 在增加模型复杂度和减少过拟合之间做平衡",
            "C. 在加快训练速度和提高准确度之间做平衡",
            "D. 在增加样本数量和减少计算成本之间做平衡"
        ],
        "correct": 0,
        "explanation": "**多臂老虎机(Multi-Armed Bandits, MAB)**是强化学习中最基础的问题，最早可追溯到1933年Thompson Sampling的提出。\n\n**问题描述**：想象赌场中有K个老虎机，每个有不同但未知的奖励概率。你需要决定拉哪个拉杆以最大化总奖励。\n\n**核心挑战 - 探索-利用权衡**：\n- **探索(Exploration)**：尝试不同老虎机以了解奖励分布\n- **利用(Exploitation)**：选择当前已知的最优老虎机\n- **权衡(Tradeoff)**：过度探索浪费机会，过度利用可能错过更好选择\n\n**经典算法**：\n1. **ε-贪婪**：以概率ε探索，1-ε利用\n2. **UCB(2002)**：基于置信上界，自动平衡\n3. **Thompson Sampling(1933)**：贝叶斯方法，实践最优\n\n**应用**：在线广告、推荐系统、临床试验、A/B测试"
    },
    {
        "id": 200,
        "type": "选择",
        "topic": "Bandits",
        "difficulty": "medium",
        "question": "UCB(Upper Confidence Bound)算法的核心公式是什么？",
        "options": [
            "A. Q(a) = 平均奖励",
            "B. UCB(a) = Q̄(a) + c·√(ln(t)/N(a))",
            "C. Q(a) = Q(a) + α(r - Q(a))",
            "D. UCB(a) = Q̄(a) - σ(a)"
        ],
        "correct": 1,
        "explanation": "**UCB(Upper Confidence Bound)**由Auer等人2002年提出，是\"乐观面对不确定性\"的策略。\n\n**核心公式**（选项B）：\n```\nUCB(a) = Q̄(a) + c·√(ln(t)/N(a))\n         ↑        ↑\n      平均奖励  不确定性奖励\n```\n\n**公式解读**：\n- **Q̄(a)**：动作a的平均奖励估计\n- **√(ln(t)/N(a))**：不确定性项\n  - N(a)小（尝试少）→ 上界大 → 鼓励探索\n  - N(a)大（尝试多）→ 上界小 → 倾向利用\n- **c**：探索参数，通常取√2\n\n**优势**：\n- 自适应探索（无需手动设ε）\n- 理论保证：遗憾O(√(KT ln T))\n- 实践效果好\n\nUCB自动在不确定的动作和高回报动作间权衡！"
    },
    {
        "id": 201,
        "type": "选择",
        "topic": "Bandits",
        "difficulty": "hard",
        "question": "Contextual Bandits与传统Bandits的主要区别是什么？",
        "options": [
            "A. 动作空间更大",
            "B. 决策依赖上下文/状态信息",
            "C. 奖励更高",
            "D. 可以处理连续动作"
        ],
        "correct": 1,
        "explanation": "**Contextual Bandits**是介于无状态Bandits和完整MDP之间的框架。\n\n**传统Bandits**：\n```python\naction = policy()  # 无状态\nreward = env.pull(action)\n```\n奖励分布：P(r|a)\n\n**Contextual Bandits**（选项B）：\n```python\ncontext = env.observe()  # 观察上下文\naction = policy(context)  # 基于context\nreward = env.pull(action, context)\n```\n奖励分布：P(r|x,a)\n\n**应用例子**：\n**推荐系统**：\n- Context：用户特征（年龄、历史）\n- Action：推荐哪个商品\n- Reward：点击/购买\n不同用户（context）的最优推荐不同！\n\n**与MDP区别**：\n- Contextual Bandit：context独立采样\n- MDP：状态转移有依赖\n\n适用于个性化推荐、动态定价、医疗决策等场景。"
    },
    {
        "id": 202,
        "type": "选择",
        "topic": "PG",
        "difficulty": "easy",
        "question": "REINFORCE算法是在哪一年提出的，属于什么类型的算法？",
        "options": [
            "A. 1989年，值函数方法",
            "B. 1992年，策略梯度方法",
            "C. 2013年，深度Q学习",
            "D. 2015年，信赖域方法"
        ],
        "correct": 1,
        "explanation": "**REINFORCE**由Ronald Williams在1992年提出，是第一个完整的策略梯度(Policy Gradient)算法。\n\n**核心思想**：直接优化策略函数π(a|s)，通过梯度上升最大化期望回报。\n\n**策略梯度公式**：\n```\n∇J(θ) = E[∇log π(a|s;θ) · G_t]\n```\n\n**时间线**：\n- **1989年**：Q-Learning（Watkins）\n- **1992年**：REINFORCE（Williams）← 开创PG时代\n- **2000年**：Actor-Critic成熟\n- **2015年**：TRPO（信赖域）\n- **2017年**：PPO（主流）\n\n**策略梯度 vs 值函数**：\n- PG：直接优化策略，可处理连续动作\n- 值函数：学习Q/V，策略隐式\n\n**REINFORCE特点**：\n- ✓ 简单易懂\n- ✓ 理论优雅\n- ✗ 高方差（需完整episode）\n- ✗ 样本效率低\n\n后续改进（baseline、Actor-Critic、PPO）都是基于REINFORCE发展而来！"
    },
    {
        "id": 203,
        "type": "选择",
        "topic": "PG",
        "difficulty": "medium",
        "question": "策略梯度方法相比Q-Learning的主要优势是什么？",
        "options": [
            "A. 训练速度更快",
            "B. 可以处理连续动作空间和随机策略",
            "C. 样本效率更高",
            "D. 更容易实现"
        ],
        "correct": 1,
        "explanation": "**策略梯度 vs Q-Learning**的核心区别在于如何表示策略。\n\n**Q-Learning的局限**（选项B为何正确）：\n```python\n# Q-Learning：需要argmax\nQ(s,a) for all actions\naction = argmax_a Q(s,a)  # 离散动作！\n```\n连续动作空间（如机器人关节角度[-π,π]）无法argmax\n\n**策略梯度的优势**：\n```python\n# 直接输出动作分布\nμ, σ = policy_network(state)\naction = Normal(μ, σ).sample()  # 连续！\n```\n\n**完整对比**：\n\n| 维度 | Q-Learning | Policy Gradient |\n|------|-----------|----------------|\n| 动作空间 | 仅离散 | 连续+离散 ✓ |\n| 策略类型 | 确定性 | 随机 ✓ |\n| 样本效率 | 高(off-policy) ✓ | 低(on-policy) |\n| 收敛保证 | 函数逼近不稳 | 有保证 ✓ |\n\n**应用选择**：\n- 离散动作（Atari）→ DQN\n- 连续动作（机器人）→ PPO/SAC\n- 需要随机策略（博弈）→ PG\n\n所以答案是B：PG可以自然处理连续动作空间和随机策略！"
    },
    {
        "id": 204,
        "type": "选择",
        "topic": "PG",
        "difficulty": "hard",
        "question": "REINFORCE中引入baseline的作用是什么？",
        "options": [
            "A. 改变梯度期望",
            "B. 降低梯度方差，但不改变期望",
            "C. 提高样本效率",
            "D. 加速收敛"
        ],
        "correct": 1,
        "explanation": "**Baseline**是策略梯度中降低方差的关键技术。\n\n**原始梯度**：\n```\n∇J = E[∇log π(a|s) · G_t]\nG_t方差很大！→ 训练不稳定\n```\n\n**加入Baseline**（选项B）：\n```\n∇J = E[∇log π(a|s) · (G_t - b(s))]\n```\n\n**数学证明：不改变期望**：\n```\nE[∇log π · b(s)]\n= E[∇π/π · b(s)]\n= b(s) · ∇E[π]\n= b(s) · ∇1  # Σπ=1\n= 0\n```\n所以baseline不改变梯度期望！\n\n**但降低方差**：\n选择b(s)=V(s)（状态价值）：\n```python\n原始：Var(G_t) = 1500  # 很大\n加baseline：Var(G_t - V(s)) = 850  # 降低43%！\n```\n\n**直观理解**：\n无baseline：G_t=80认为好，增加概率\n但如果平均V(s)=90，其实表现差！\n\n有baseline：A=80-90=-10，正确降低概率\n\n**最优baseline**：理论证明V(s)是方差最小的baseline\n\n**Actor-Critic = REINFORCE + V(s) baseline**！\n\n所以答案是B：降低方差但不改变期望。"
    },
    {
        "id": 205,
        "type": "选择",
        "topic": "Q-Learning",
        "difficulty": "easy",
        "question": "Q-Learning算法最初是在哪一年提出的？",
        "options": [
            "A. 1985年",
            "B. 1989年",
            "C. 1992年",
            "D. 2013年"
        ],
        "correct": 1,
        "explanation": "**Q-Learning**由Christopher Watkins在1989年的博士论文中提出，是强化学习历史上的里程碑算法。\n\n**重要时间线**：\n- **1989年**：Q-Learning提出（Watkins）\n- **1992年**：REINFORCE（策略梯度）\n- **2013年**：DQN（DeepMind）\n- **2015年**：DQN Nature论文（Atari超人类）\n\n**Q-Learning核心**：\n学习动作价值函数Q(s,a)，表示在状态s采取动作a的长期回报。\n\n**更新公式**：\n```python\nQ(s,a) ← Q(s,a) + α[r + γ·max Q(s',a') - Q(s,a)]\n              ↑      ↑     ↑\n           当前值  TD目标  学习率\n```\n\n**特点**：\n- Off-policy：可使用旧数据\n- 表格方法：适合小状态空间\n- 收敛保证：在表格情况下收敛到最优\n\n**Q的含义**：Quality（质量），表示动作价值\n\n**DQN革命**（2013-2015）：\n用深度神经网络逼近Q函数，配合经验回放和目标网络，实现Atari游戏超人类表现，开启深度强化学习时代！"
    },
    {
        "id": 206,
        "type": "选择",
        "topic": "Q-Learning",
        "difficulty": "medium",
        "question": "DQN中经验回放(Experience Replay)的主要作用是什么？",
        "options": [
            "A. 增加训练数据量",
            "B. 打破数据相关性，提高样本效率",
            "C. 加快训练速度",
            "D. 减少内存占用"
        ],
        "correct": 1,
        "explanation": "**Experience Replay**是DQN的关键创新之一（2013年DeepMind）。\n\n**在线学习的问题**：\n```python\ns1 → a1 → r1 → s2  # 高度相关！\ns2 → a2 → r2 → s3  # 高度相关！\n立即用这些数据训练 → 不稳定\n```\n\n**Experience Replay解决**（选项B）：\n```python\n# 1. 存储经验\nreplay_buffer.store(s, a, r, s')\n\n# 2. 随机采样训练\nbatch = replay_buffer.sample(32)  # 来自不同episode\nQ.update(batch)  # 打破相关性！\n```\n\n**核心优势**：\n\n**1. 打破数据相关性**：\n```\n无Replay: [s1,s2,s3...] 连续相关\n有Replay: [s47,s2,s189...] 随机不相关\n```\n\n**2. 提高样本效率**：\n每个样本可重复使用10-20次\n```python\nsample = (s,a,r,s')\n# 第1次训练\nQ.update(sample)\n# 第2次训练（后续迭代）\nQ.update(sample)  # 重复利用！\n```\n\n**3. 稳定训练**：\n- 梯度方差减小\n- 避免灾难性遗忘\n- 满足IID假设\n\n**实现**：\n```python\nclass ReplayBuffer:\n    def __init__(self, capacity=100000):\n        self.buffer = deque(maxlen=capacity)\n    \n    def push(self, s, a, r, s'):\n        self.buffer.append((s, a, r, s'))\n    \n    def sample(self, batch_size):\n        return random.sample(self.buffer, batch_size)\n```\n\n所以答案是B：打破数据相关性，大幅提高样本效率！"
    },
    {
        "id": 207,
        "type": "选择",
        "topic": "Q-Learning",
        "difficulty": "hard",
        "question": "Double DQN主要解决了什么问题？",
        "options": [
            "A. 训练速度慢",
            "B. Q值过估计(Overestimation)",
            "C. 样本效率低",
            "D. 内存占用大"
        ],
        "correct": 1,
        "explanation": "**Double DQN**（2015）解决了DQN的Q值过估计问题。\n\n**DQN的过估计**（选项B）：\n```python\n# DQN更新\nQ_target = r + γ·max Q_target(s',a')\n              ↑\n           max操作导致过估计！\n```\n\n**为什么过估计？**\n```\nE[max(X1,X2,X3)] ≥ max(E[X1],E[X2],E[X3])\n     ↑总是偏大         ↑真实值\n```\n\n**例子**：\n```python\n# 真实Q值\nQ_true(s',a1) = 10\nQ_true(s',a2) = 8\n\n# 带噪声估计\nQ_est(s',a1) = 10+2 = 12  # 噪声+2\nQ_est(s',a2) = 8-1 = 7\n\nmax(Q_est) = 12 > max(Q_true) = 10  # 过估计！\n```\n\n**Double DQN解决方案**：\n解耦动作选择和价值评估\n```python\n# DQN（同一网络）\na_max = argmax Q(s',a')  # 选择\nQ_target = r + γ·Q_target(s',a_max)  # 评估\n\n# Double DQN（分离）\na_max = argmax Q_online(s',a')  # 在线网络选择\nQ_target = r + γ·Q_target(s',a_max)  # 目标网络评估\n           ↑不同网络！\n```\n\n**为什么有效？**\n两个网络的\"错误\"不相关，相互抵消：\n- 在线网络高估动作A\n- 目标网络不一定高估同一动作\n- 减小过估计！\n\n**实验结果**：\nAtari游戏平均性能提升20%\n\n所以答案是B：解决Q值过估计问题！"
    },
    {
        "id": 208,
        "type": "选择",
        "topic": "策略优化",
        "difficulty": "easy",
        "question": "PPO(Proximal Policy Optimization)是在哪一年提出的？",
        "options": [
            "A. 2013年",
            "B. 2015年(TRPO)",
            "C. 2017年",
            "D. 2020年"
        ],
        "correct": 2,
        "explanation": "**PPO**（Proximal Policy Optimization）由OpenAI在2017年提出，是当前最主流的策略优化算法。\n\n**重要时间线**：\n- **2015年**：TRPO（Trust Region Policy Optimization）\n  - 理论严格但计算复杂\n- **2017年**：PPO（简化TRPO）\n  - 效果接近但简单得多\n- **2022年**：ChatGPT（使用PPO训练）\n  - RLHF的核心算法\n\n**PPO核心思想**：限制策略更新步长\n\n**PPO-Clip目标**：\n```python\nratio = π_new(a|s) / π_old(a|s)\nclipped = clip(ratio, 1-ε, 1+ε)\nL = min(ratio·A, clipped·A)\n```\n- 防止策略突变\n- ε通常取0.2\n\n**为什么叫Proximal？**\n\"近端\" = 限制新旧策略距离\n```\n策略不能离旧策略太远\n→ 训练稳定\n```\n\n**PPO优势**：\n- ✓ 简单易实现（相比TRPO）\n- ✓ 效果好\n- ✓ 稳定\n- ✓ 超参数鲁棒\n\n**应用**：\n- ChatGPT（RLHF训练）\n- 游戏AI（Dota 2, StarCraft）\n- 机器人控制\n\nPPO是2017年后的主流RL算法！"
    },
    {
        "id": 209,
        "type": "选择",
        "topic": "策略优化",
        "difficulty": "medium",
        "question": "TRPO相比传统策略梯度方法的核心改进是什么？",
        "options": [
            "A. 使用更大的学习率",
            "B. 限制策略更新的KL散度，保证单调改进",
            "C. 增加网络层数",
            "D. 使用经验回放"
        ],
        "correct": 1,
        "explanation": "**TRPO**(Trust Region Policy Optimization, 2015)是策略优化的重要突破。\n\n**传统策略梯度的问题**：\n```python\nθ_new = θ_old + α·∇J(θ)\n# 如果α太大 → 策略突变 → 性能崩溃\n# 如果α太小 → 收敛太慢\n# α很难调！\n```\n\n**TRPO的核心改进**（选项B）：\n用约束优化代替学习率\n```python\nmaximize  E[A(s,a)]  # 目标\nsubject to  KL(π_new, π_old) ≤ δ  # 约束\n            ↑\n        限制策略变化幅度\n```\n\n**KL散度约束**：\n```\nKL(π_new || π_old) = E[log(π_new/π_old)]\n```\n衡量两个分布的\"距离\"\n- KL小 → 策略变化小 → 安全\n- δ通常取0.01\n\n**理论保证**：\nTRPO保证**单调改进**：\n每次更新后性能不会下降！\n```\nJ(π_new) ≥ J(π_old)\n```\n\n**vs 传统PG**：\n```\n传统PG: 依赖学习率，可能性能突降\nTRPO: 理论保证单调改进\n```\n\n**缺点**：\n计算复杂（需要二阶优化）\n→ PPO简化了TRPO\n\n**影响**：\nTRPO→PPO→RLHF（ChatGPT）\n\n所以答案是B：用KL约束保证单调改进！"
    },
    {
        "id": 210,
        "type": "选择",
        "topic": "策略优化",
        "difficulty": "hard",
        "question": "GRPO(Group Relative Policy Optimization)相比PPO的主要简化是什么？",
        "options": [
            "A. 不需要神经网络",
            "B. 不需要Critic网络，使用群组相对奖励",
            "C. 不需要梯度下降",
            "D. 不需要采样"
        ],
        "correct": 1,
        "explanation": "**GRPO**(Group Relative Policy Optimization, 2024)是用于大语言模型训练的新方法，被DeepSeek R1采用。\n\n**PPO架构**：\n```python\nclass PPO:\n    actor = PolicyNetwork()  # 策略\n    critic = ValueNetwork()  # 价值←需要！\n```\n需要两个网络\n\n**GRPO简化**（选项B）：\n```python\nclass GRPO:\n    policy = PolicyNetwork()  # 只需策略！\n    # 没有Critic网络\n```\n\n**关键创新：群组相对优势**\n```python\n# PPO\nadvantages = returns - V(s)  # 需要Critic估计V\n\n# GRPO\n# 同一prompt采样N个回答\nrewards = [r1, r2, ..., rN]\nadvantages = (rewards - mean) / std  # 群组标准化\n```\n\n**为什么有效？**\n\n在LLM场景：\n```python\nprompt = \"解释量子计算\"\n# 采样4个回答\n回答1: reward=0.8\n回答2: reward=0.6\n回答3: reward=0.9  ← 最好\n回答4: reward=0.7\n\nmean = 0.75\nadvantages = [0.5, -1.5, 1.5, -0.5]\n            好   差   最好  略差\n```\n\n**优势**：\n1. ✓ 无需Critic（省一半参数）\n2. ✓ 训练更简单\n3. ✓ 内存占用减半\n4. ✓ 特别适合LLM\n\n**应用**：\nDeepSeek R1用GRPO训练推理能力\n\n所以答案是B：不需要Critic，用群组相对奖励！"
    },
    {
        "id": 211,
        "type": "选择",
        "topic": "人类对齐",
        "difficulty": "easy",
        "question": "RLHF(Reinforcement Learning from Human Feedback)的三个阶段是什么？",
        "options": [
            "A. 预训练-微调-部署",
            "B. 监督微调(SFT)-奖励建模(RM)-强化学习(PPO)",
            "C. 数据收集-模型训练-评估",
            "D. 探索-利用-优化"
        ],
        "correct": 1,
        "explanation": "**RLHF**是让大语言模型符合人类偏好的核心技术，被ChatGPT、Claude等采用。\n\n**三阶段流程**（选项B）：\n\n**阶段1: 监督微调(SFT)**\n```python\nfor (prompt, good_response) in sft_data:\n    loss = cross_entropy(model(prompt), good_response)\n```\n- 在高质量演示数据上训练\n- 建立基本对话能力\n\n**阶段2: 奖励建模(RM)**\n```python\n# 训练奖励模型\nfor (prompt, response_1, response_2, preference):\n    score_1 = reward_model(prompt, response_1)\n    score_2 = reward_model(prompt, response_2)\n    loss = -log(sigmoid(score_1 - score_2))\n```\n- 学习人类偏好\n- 用模型代替人类打分\n\n**阶段3: 强化学习(PPO)**\n```python\nfor prompt in prompts:\n    response = policy.generate(prompt)\n    reward = reward_model(prompt, response)\n    ppo_update(reward)  # 最大化RM分数\n```\n- 优化策略以最大化奖励\n- 保持与原模型接近（KL约束）\n\n**为什么三阶段？**\n1. SFT：建立基础（直接RL太难）\n2. RM：自动评估（人工标注太贵）\n3. RL：超越演示（优化到最优）\n\n**应用**：\nChatGPT、GPT-4、Claude都使用RLHF训练！"
    },
    {
        "id": 212,
        "type": "选择",
        "topic": "人类对齐",
        "difficulty": "medium",
        "question": "DPO(Direct Preference Optimization)相比RLHF的主要简化是什么？",
        "options": [
            "A. 不需要人类标注",
            "B. 跳过奖励模型，直接优化偏好",
            "C. 不需要预训练模型",
            "D. 训练速度更快"
        ],
        "correct": 1,
        "explanation": "**DPO**(Direct Preference Optimization, 2023)简化了RLHF流程。\n\n**RLHF复杂性**：\n```\n3阶段：SFT → 训练RM → PPO\n         ↑复杂   ↑复杂\n```\n\n**DPO简化**（选项B）：\n```\n2阶段：SFT → DPO\n         ↑直接优化偏好！\n```\n跳过了奖励模型和PPO！\n\n**DPO损失函数**：\n```python\n# y_w: 偏好回答, y_l: 非偏好回答\nloss = -log σ(\n    β·log(π(y_w|x)/π_ref(y_w|x))\n  - β·log(π(y_l|x)/π_ref(y_l|x))\n)\n```\n直接在偏好对上优化！\n\n**数学洞察**：\nDPO等价于RLHF的最优解\n但不需要显式奖励模型\n\n**优势**：\n1. ✓ 更简单（省RM和PPO）\n2. ✓ 更稳定（无RM误差传播）\n3. ✓ 更快（减少阶段）\n4. ✓ 效果相当（接近RLHF）\n\n**代码对比**：\n```python\n# RLHF\nreward = reward_model(x, y)  # 需要RM\nppo_update(reward)  # 需要PPO\n\n# DPO\nloss = dpo_loss(x, y_w, y_l)  # 直接优化\ngradient_descent(loss)\n```\n\n**应用**：\nLlama 3、Mistral等使用DPO\n\n所以答案是B：跳过RM，直接优化偏好！"
    },
    {
        "id": 213,
        "type": "选择",
        "topic": "人类对齐",
        "difficulty": "hard",
        "question": "RLVR(Reinforcement Learning from Verifiable Rewards)最适合哪类任务？",
        "options": [
            "A. 开放式创意写作",
            "B. 情感对话",
            "C. 数学推理和代码生成（有明确正确答案）",
            "D. 多轮闲聊"
        ],
        "correct": 2,
        "explanation": "**RLVR**(Reinforcement Learning from Verifiable Rewards, 2025)使用可自动验证的奖励，被DeepSeek R1、Tülu 3采用。\n\n**核心特点**：可验证的奖励\n```python\ndef verifiable_reward(task, response):\n    if can_verify_correctness(task):\n        return 1 if is_correct(response) else 0\n    else:\n        return None  # 不适用RLVR\n```\n\n**适合RLVR**（选项C）：\n\n**1. 数学推理**：\n```python\n问题: \"计算∫x²dx\"\n答案: \"x³/3 + C\"\n# 可以符号验证！ → reward=1或0\n```\n\n**2. 代码生成**：\n```python\n问题: \"写斐波那契函数\"\ndef verify(code, test_cases):\n    for input, expected in test_cases:\n        if execute(code, input) != expected:\n            return 0\n    return 1  # 通过所有测试\n```\n\n**3. 格式遵循**：\n```python\n要求: \"用JSON输出\"\ndef verify(response):\n    try:\n        json.loads(response)\n        return 1\n    except:\n        return 0\n```\n\n**不适合RLVR**：\n\nA. **创意写作** ✗\n```\n\"写首春天的诗\"\n哪个\"更正确\"？主观！需要RLHF\n```\n\nB. **情感对话** ✗\n```\n\"我很难过\" → \"我理解你\"\nvs \"会好起来的\"\n哪个更好？需要人类判断\n```\n\nD. **多轮闲聊** ✗\n没有客观正确标准\n\n**RLVR vs RLHF**：\n\n| 维度 | RLVR | RLHF |\n|------|------|------|\n| 奖励 | 自动验证器 | 人类偏好 |\n| 任务 | 有正确答案 | 开放式 |\n| 成本 | 低 | 高 |\n| 示例 | 数学/代码 | 对话/创作 |\n\n**应用**：\nDeepSeek R1用RLVR训练推理\nGSM8K: 58%→79%\nMATH: 28%→51%\n\n所以答案是C：数学和代码等有明确正确答案的任务！"
    },
    {
        "id": 214,
        "type": "简答",
        "topic": "Transformer进阶",
        "difficulty": "medium",
        "question": "什么是Teacher Forcing？在Transformer训练中如何实现？与推理阶段有什么区别？",
        "answer": "Teacher Forcing是训练时使用真实目标序列而非模型预测作为decoder输入的策略。实现：训练时整个目标序列输入decoder并用causal mask，推理时逐步自回归生成。区别是训练并行化vs推理串行化。",
        "explanation": "**核心思想**：避免训练时错误累积，加速训练过程。\n    \n    **可视化对比**：\n\nTeacher Forcing (训练):\n输入:  <SOS>  我    爱    你\n\n                ↓     ↓     ↓     ↓\n\n            [    并行处理所有位置    ]\n\n                ↓     ↓     ↓     ↓\n\n输出:   我    爱    你   <EOS>\n\n                ✓使用真实token    ✓快速并行\n\nNon-Teacher Forcing (训练):\n\n输入:  <SOS> \n\n                ↓\n\n            预测 → 我（可能预测错）\n\n                            ↓\n\n                            预测 → 爱（基于错误继续）\n\n                                        ↓\n\n                                        预测 → 你\n\n                                                    ↓\n\n                                                    <EOS>\n\n                ✓使用预测token    ✗串行慢    ✗错误累积\n\n推理阶段（必须Non-Teacher Forcing）:\n输入:  <SOS>\n                ↓\n\n           预测 → I → love → you → <EOS>\n\n\n\n```python\n# Teacher Forcing\ntgt_input = target[:-1]  # 真实序列\noutput = model(src, tgt_input)  # 并行一次forward\n\n# Non-Teacher Forcing\ntgt_input = target[0:1]  # 只有<SOS>\nfor t in range(len):\n        output = model(src, tgt_input)\n        next_token = output.argmax()  # 用预测值\n        tgt_input = cat([tgt_input, next_token])\n```\n\n**优缺点对比**：\n- Teacher Forcing: ✓训练快 ✓稳定 ✗exposure bias(训练推理不一致)\n- Non-Teacher Forcing: ✓训练推理一致 ✗训练慢 ✗错误累积\n\n**实际应用**：几乎所有Transformer都用Teacher Forcing训练，通过Scheduled Sampling等技术缓解exposure bias。"
    },
    {
        "id": 301,
        "type": "简答",
        "topic": "Transformer进阶",
        "difficulty": "medium",
        "question": "为何现代大模型从Encoder-Decoder转向Decoder-Only架构？Decoder-Only中的Q、K、V分别来自哪里？",
        "answer": "Decoder-Only更适合生成任务，架构统一简单，扩展性更好。在Self-Attention中，Q、K、V都来自当前层的hidden states，但K和V只能来自位置≤当前位置的tokens（因果掩码）。",
        "explanation": "**架构演进原因**：\n\n1. **统一建模范式**\n        - Encoder-Decoder: 需要区分编码和解码任务\n        - Decoder-Only: 统一为自回归生成，一套架构处理所有任务\n\n2. **生成任务天然优势**\n        - 因果掩码(Causal Mask)天然适合自回归生成\n        - GPT系列证明了Decoder-Only的强大能力\n\n3. **工程优势**\n        - 更简单的架构，减少Cross-Attention复杂性\n        - 训练和推理流程统一\n        - 更好的可扩展性（scaling law更稳定）\n\n**Decoder-Only中的QKV来源对比**：\n\n```\nEncoder-Decoder Cross-Attention:\nQ: 来自Decoder当前层\nK: 来自Encoder最后一层输出\nV: 来自Encoder最后一层输出\n\nDecoder-Only Self-Attention:\n对于位置i的token:\nQ: 来自位置i的hidden state\nK: 来自位置1到i的所有hidden states  \nV: 来自位置1到i的所有hidden states\n```\n\n**可视化Causal Mask**：\n```\n输入序列: [我, 爱, 吃, 苹果]\n\nAttention矩阵（√表示可以attend，×表示被mask）:\n                    我  爱  吃  苹果\n我        √   ×   ×   ×\n爱        √   √   ×   ×\n吃        √   √   √   ×\n苹果      √   √   √   √\n```\n\n**代码实现**：\n```python\n# Decoder-Only Self-Attention\nQ = hidden_states @ W_Q  # [batch, seq_len, d_model]\nK = hidden_states @ W_K\nV = hidden_states @ W_V\n\n# Causal mask: 只看到当前及之前的位置\nmask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)\nmask = mask.masked_fill(mask == 1, float('-inf'))\n\nscores = (Q @ K.T) / sqrt(d_k) + mask\nattention = softmax(scores) @ V\n```\n\n**为什么Decoder-Only能做理解任务**：\n- 虽然有causal mask，但在处理完整输入后，最后位置的token已经\"看到\"了所有之前的信息\n- 可以在最后位置做分类、理解等任务\n- 本质上是用生成式方式统一了理解和生成"
    },
    {
        "id": 302,
        "type": "简答",
        "topic": "Transformer进阶",
        "difficulty": "medium",
        "question": "Transformer中Token Embedding为何要乘以√d_model？不缩放会有什么问题？",
        "answer": "为了尺度匹配和防止位置信息被淹没。Embedding初始化方差约为1但值较小，Position Encoding在[-1,1]范围，不缩放会导致位置信息占主导地位，语义信息被削弱。",
        "explanation": "**问题背景**：\n```python\n# 原始Transformer实现\ntoken_emb = embedding_matrix[token_ids] * sqrt(d_model)\nposition_emb = positional_encoding(positions)\ncombined = token_emb + position_emb\n```\n\n**为什么需要缩放**：\n\n1. **数值尺度问题**\n```python\n# 不缩放的情况\nembedding_matrix = nn.Embedding(vocab_size, d_model)\n# 初始化: N(0, 1)，值大约在[-2, 2]范围，但均值接近0\n\ntoken_emb = embedding_matrix[0]  \n# 例如: [0.1, -0.2, 0.15, ..., -0.08]\n# 范数: ||token_emb|| ≈ sqrt(d_model * 0.01) ≈ 0.1*sqrt(d_model)\n\nposition_emb = [sin(...), cos(...), ...]\n# 值域: [-1, 1]\n# 范数: ||position_emb|| ≈ sqrt(d_model/2) ≈ 0.7*sqrt(d_model)\n```\n\n不缩放时，位置编码范数 >> token编码范数，位置信息占主导！\n\n2. **缩放后的效果**\n```python\ntoken_emb_scaled = token_emb * sqrt(d_model)\n# 范数: ||token_emb_scaled|| ≈ 0.1*d_model\n\n# 现在两者处于同一量级\n||token_emb_scaled|| ≈ ||position_emb|| ≈ sqrt(d_model)\n```\n\n**实验对比**：\n```\nd_model=512时的典型范数：\n\n不缩放:\n- Token Embedding范数: ~2-3\n- Position Encoding范数: ~16\n- 比例: 1:8 ❌ 位置信息主导\n\n缩放后:\n- Token Embedding范数: ~45-68\n- Position Encoding范数: ~16  \n- 比例: 4:1 ✓ 语义信息主导，位置信息辅助\n```\n\n**为什么选择√d_model**：\n- Embedding初始化时每个维度方差为1\n- d_model个独立的维度，向量的期望范数是√d_model\n- 乘以√d_model使其期望范数变为d_model\n- 这样能和后续的layer norm等操作配合良好\n\n**代码验证**：\n```python\nimport torch\nimport torch.nn as nn\n\nd_model = 512\nembedding = nn.Embedding(10000, d_model)\n\n# 不缩放\ntoken_emb = embedding(torch.tensor([100]))\nprint(f\"不缩放范数: {token_emb.norm():.2f}\")  \n# 输出: ~2-3\n\n# 缩放\ntoken_emb_scaled = token_emb * (d_model ** 0.5)\nprint(f\"缩放后范数: {token_emb_scaled.norm():.2f}\")  \n# 输出: ~45-68\n\n# Position encoding范数\npos_emb = get_positional_encoding(100, d_model)\nprint(f\"位置编码范数: {pos_emb.norm():.2f}\")\n# 输出: ~16\n```\n\n**关键要点**：\n- ✓ 保证语义信息不被位置信息淹没\n- ✓ 两种编码在相近尺度上融合\n- ✓ 训练更稳定，收敛更快"
    },
    {
        "id": 303,
        "type": "简答",
        "topic": "Transformer进阶",
        "difficulty": "hard",
        "question": "Position Embedding采用加性融合（相加）而非拼接，模型如何区分内容信息和位置信息？这种看似\"混在一起\"的方式为何有效？",
        "answer": "模型不需要显式分离，而是学习联合表示。高维空间中token和position占据不同子空间，通过W_Q、W_K、W_V等参数矩阵投影可以提取不同信息。正弦编码的周期性在向量空间形成准正交基，信息可恢复。",
        "explanation": "**这是个非常好的问题！** 直觉上加法确实看起来会\"混淆\"信息。\n\n**关键理解：信息不会丢失**\n\n**1. 高维空间的直觉**\n```\n低维例子（2D空间）:\ncontent = [1, 0]    # 内容向量\nposition = [0, 1]   # 位置向量\ncombined = [1, 1]   # 相加\n\n信息丢失了吗？没有！\n通过投影矩阵可以恢复:\nW1 = [[1, 0],      # 提取第一维（内容）\n            [0, 0]]\nW2 = [[0, 0],      # 提取第二维（位置）\n            [0, 1]]\n\nW1 @ combined = [1, 0]  ✓ 恢复内容\nW2 @ combined = [0, 1]  ✓ 恢复位置\n```\n\n**2. 实际情况（512维空间）**\n```python\n# d_model = 512\ntoken_emb = [0.2, 0.8, -0.3, 0.5, ..., 0.1]     # 语义信息\npos_emb   = [0.1, -0.1, 0.9, -0.8, ..., 0.3]   # 位置信息，有周期性规律\ncombined  = [0.3, 0.7, 0.6, -0.3, ..., 0.4]    # 相加\n\n# Attention通过学习到的投影矩阵分解信息\nQ = W_Q @ combined  # 可以学习提取\"带位置的语义\"\nK = W_K @ combined  # 可以学习提取\"相对位置关系\"  \nV = W_V @ combined  # 可以学习提取\"需要传递的信息\"\n```\n\n**3. 正弦位置编码的特殊性质**\n```python\n# 不同维度使用不同频率\nPE(pos, 2i)   = sin(pos / 10000^(2i/d_model))\nPE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))\n\n# 可视化不同频率的模式\n维度0-1:   sin(pos/10000^0),    cos(pos/10000^0)    # 高频，周期短\n维度2-3:   sin(pos/10000^0.04), cos(pos/10000^0.04) # 中频\n维度510-511: sin(pos/10000^1),  cos(pos/10000^1)    # 低频，周期长\n\n# 这些周期函数在向量空间中近似正交\n```\n\n**可视化对比**：\n```\nToken Embedding的\"指纹\"（学习到的语义模式）:\n维度分布: [高值区域随机分布，代表语义特征]\n特点: 无规律性，每个词不同\n\nPosition Embedding的\"指纹\"（固定的周期模式）:\n维度分布: [有规律的正弦/余弦波动]\n特点: 周期性，可预测\n\nCombined后:\n维度分布: [语义基线 + 周期性扰动]\n模型通过训练学习: \n- 忽略周期性 → 提取语义\n- 关注周期性 → 提取位置\n```\n\n**4. 数学原理：线性独立性**\n```python\n# 信息论角度\n如果 combined = token_emb + pos_emb\n已知 pos_emb 的生成规律（正弦函数）\n则 token_emb = combined - pos_emb 理论上可恢复\n\n实际中模型不需要显式恢复，而是学习到：\n\"哪些模式来自内容，哪些来自位置\"\n```\n\n**5. 为什么加法有效的实验证据**\n```python\n# 实验1: 消融实验\n只用Token Embedding（无位置）: 性能大幅下降 ❌\n只用Position Embedding（无内容）: 完全无法工作 ❌\nToken + Position (加法): 完整性能 ✓\n\n# 实验2: 替代方案对比\nConcatenation: [token_emb; pos_emb]  \n- 优点: 信息完全分离\n- 缺点: 维度翻倍，计算量大\n- 性能: 与加法相当\n\nElement-wise Multiplication: token_emb ⊙ pos_emb\n- 缺点: 非线性，信息难恢复\n- 性能: 明显差于加法\n```\n\n**6. Attention机制的作用**\n```python\n# Self-Attention本质上是加权线性组合\noutput[i] = Σ attention_weight[i,j] * V[j]\n\n# V[j]包含了内容+位置信息\n# attention_weight通过Q@K计算，也包含了位置关系\n# 模型学习到：\n#   - 在V中保留什么信息（内容为主）\n#   - 在Q,K中如何使用位置信息（计算相对关系）\n```\n\n**为什么直觉觉得不对**：\n- ✗ 低维空间直觉：3D空间加法确实会丢失方向信息\n- ✓ 高维空间现实：512维空间信息容量巨大，加法不丢失信息\n- ✓ 可学习投影：W_Q, W_K, W_V可以学习\"解耦\"信息\n\n**结论**：加法看似简单粗暴，实则在高维空间和可学习参数的加持下，完全能够保留并有效利用两种信息！"
    },
    {
        "id": 304,
        "type": "简答",
        "topic": "Transformer进阶",
        "difficulty": "hard",
        "question": "RoPE相比原始Transformer的正弦位置编码有何改进？为什么RoPE的相对位置建模更显式？",
        "answer": "RoPE通过旋转矩阵直接作用于Q和K，使位置信息编码在向量的旋转角度中，Q@K的内积天然包含相对位置信息。相比加性正弦编码，RoPE的位置信息不会在深层衰减，且外推性更好。",
        "explanation": "**对比两种方法**：\n\n**正弦位置编码（加性）**：\n```python\n# 原始Transformer\nx = token_emb + pos_emb\nQ = x @ W_Q\nK = x @ W_K\n\n# 位置信息是\"加\"进去的\n# 在深层网络中，加性信息可能衰减\n```\n\n**RoPE（旋转位置编码）**：\n```python\n# LLaMA等模型\nx = token_emb  # 只有内容\nQ = x @ W_Q\nK = x @ W_K\n\n# 对Q和K应用旋转\nQ_rotated = rotate(Q, position_i)\nK_rotated = rotate(K, position_j)\n\n# 关键：Q@K自动包含相对位置(i-j)\n```\n\n**RoPE的核心思想**：\n\n1. **2D旋转的直觉**\n```\n在2D平面上，旋转θ角度：\n[x']   [cos(θ)  -sin(θ)] [x]\n[y'] = [sin(θ)   cos(θ)] [y]\n\n两个向量的内积：\nv1 旋转 θ1, v2 旋转 θ2\nv1' · v2' 包含了 (θ1 - θ2) 的信息！\n```\n\n2. **高维推广**\n```python\n# d=4的例子\ndef rotate_half(x, position):\n        # 每两维一对，分别旋转不同角度\n        d = x.shape[-1]\n        x1, x2 = x[..., :d//2], x[..., d//2:]\n        \n        # 不同维度对使用不同频率\n        freqs = 1.0 / (10000 ** (torch.arange(0, d, 2) / d))\n        angles = position * freqs\n        \n        cos_val = torch.cos(angles)\n        sin_val = torch.sin(angles)\n        \n        # 旋转操作\n        rotated = torch.cat([\n                x1 * cos_val - x2 * sin_val,\n                x1 * sin_val + x2 * cos_val\n        ], dim=-1)\n        return rotated\n\nQ_i = rotate_half(Q, position=i)\nK_j = rotate_half(K, position=j)\n\n# 神奇之处：Q_i @ K_j 自动包含相对位置信息\n```\n\n3. **相对位置是显式的**\n```\n数学推导：\nQ_rotated(i) @ K_rotated(j) \n= R(i) @ Q @ K^T @ R(j)^T\n= Q @ R(i-j) @ K^T\n                ↑\n        只依赖相对位置！\n\n正弦编码：\nQ = (token + pos(i)) @ W_Q\nK = (token + pos(j)) @ W_K\nQ @ K = ... (包含pos(i)和pos(j)的复杂交叉项)\n                需要模型隐式学习提取相对位置\n```\n\n**可视化对比**：\n\n```\n正弦位置编码（加性）:\nToken: ━━━━━━━ (向量)\nPos:   ╋╋╋╋╋╋╋ (向量)\n                ━━━━━━━ (相加后混合在一起)\n                \n问题：深层网络中，位置信息可能被稀释\n\nRoPE（乘性旋转）:\nToken: ━━━━━━━ (向量)\n                ↻ 旋转angle(pos) ↻\n                ━━━━━━━ (旋转后，位置编码在角度中)\n                \n优势：位置信息持久保持在旋转角度中\n```\n\n**RoPE的关键优势**：\n\n1. **外推性 (Extrapolation)**\n```python\n训练序列长度: 2048\n测试序列长度: 4096\n\n正弦编码: \n- 训练时见过pos=0到2047\n- 测试时pos=2048到4095的编码也是确定的\n- 但模型没学过这些位置的组合 → 性能下降❌\n\nRoPE:\n- 训练时学会了\"旋转θ度表示相对距离\"\n- 测试时更长的序列 = 更大的旋转角\n- 相对位置关系保持 → 外推性好✓\n```\n\n2. **长程依赖建模**\n```\n正弦编码: \nLayer 1: 位置信息强度 = 100%\nLayer 12: 位置信息强度 ≈ 70% (加性会衰减)\nLayer 24: 位置信息强度 ≈ 50%\n\nRoPE:\nLayer 1: 旋转角度 = θ\nLayer 12: 旋转角度 = θ (角度不变)  \nLayer 24: 旋转角度 = θ (信息不衰减)\n```\n\n3. **相对位置感知更直接**\n```python\n# RoPE中计算attention\nscores[i,j] = Q_i @ K_j / sqrt(d_k)\n                        = (原始Q @ R(i-j) @ 原始K) / sqrt(d_k)\n                        \n# R(i-j)只依赖相对位置\n# 模型天然学会\"距离越近，注意力越强\"\n\n# 正弦编码需要隐式学习这种关系\n```\n\n**实验对比**：\n```\n任务: 语言建模（PPL越低越好）\n\n方法              训练长度=2K    测试长度=2K    测试长度=4K\n正弦位置编码      15.2           15.3           18.7 ❌\nRoPE             15.1           15.1           15.8 ✓\n\n外推能力提升明显！\n```\n\n**为什么说正弦编码也有相对位置信息**：\n- 理论上，sin(i)/cos(i)和sin(j)/cos(j)的组合确实包含i-j的信息\n- 但这种信息是隐式的，需要模型通过多层网络学习提取\n- RoPE通过旋转直接编码，更显式更稳定\n\n**总结**：\n- ✓ RoPE: 乘性旋转，信息持久，外推性强\n- ✗ 正弦: 加性融合，可能衰减，外推性弱"
    },
    {
        "id": 305,
        "type": "简答",
        "topic": "Transformer进阶",
        "difficulty": "medium",
        "question": "Transformer哪里使用激活函数？ReLU和SwiGLU有何区别？为什么LLaMA选择SwiGLU？",
        "answer": "激活函数主要用在Feed-Forward Network (FFN)中。ReLU是简单的max(0,x)，SwiGLU结合了Swish激活和门控机制。SwiGLU的平滑梯度、动态门控和更强表达能力使其在大规模实验中表现更优。",
        "explanation": "**激活函数的位置**：\n\n```python\n# Transformer Block结构\nclass TransformerBlock(nn.Module):\n        def __init__(self):\n                self.attention = MultiHeadAttention()\n                self.ffn = FeedForward()  # ← 这里使用激活函数\n                self.norm1 = LayerNorm()\n                self.norm2 = LayerNorm()\n        \n        def forward(self, x):\n                # Self-Attention (无激活函数)\n                x = x + self.attention(self.norm1(x))\n                \n                # Feed-Forward (有激活函数)\n                x = x + self.ffn(self.norm2(x))\n                return x\n```\n\n**原始Transformer的FFN (使用ReLU)**：\n\n```python\nclass FeedForward_ReLU(nn.Module):\n        def __init__(self, d_model, d_ff):\n                self.w1 = nn.Linear(d_model, d_ff)      # 扩展\n                self.w2 = nn.Linear(d_ff, d_model)      # 压缩\n                self.relu = nn.ReLU()\n        \n        def forward(self, x):\n                # d_model=512 → d_ff=2048 → d_model=512\n                return self.w2(self.relu(self.w1(x)))\n\n# ReLU: f(x) = max(0, x)\n# 特点：简单、高效、但梯度不平滑\n```\n\n**LLaMA的FFN (使用SwiGLU)**：\n\n```python\nclass FeedForward_SwiGLU(nn.Module):\n        def __init__(self, d_model, d_ff):\n                self.w1 = nn.Linear(d_model, d_ff)      # gate投影\n                self.w2 = nn.Linear(d_model, d_ff)      # 值投影\n                self.w3 = nn.Linear(d_ff, d_model)      # 输出投影\n        \n        def forward(self, x):\n                # SwiGLU = Swish(W1·x) ⊙ (W2·x)\n                gate = F.silu(self.w1(x))  # Swish激活\n                value = self.w2(x)          # 线性投影\n                return self.w3(gate * value)  # 门控 + 输出\n\n# Swish/SiLU: f(x) = x * sigmoid(x)\n# GLU: Gated Linear Unit，门控机制\n```\n\n**详细对比**：\n\n**1. 激活函数形状**\n```\nReLU:\n    ▲\n    │    ╱\n    │   ╱\n    │  ╱\n    │ ╱\n──┼─────▶\n    │\n\nSwish (SiLU):\n    ▲\n    │     ╱\n    │    ╱\n    │   ╱──\n    │  ╱\n──┼─────▶\n    │ (负数区域有小的非零值)\n```\n\n**2. 梯度特性**\n```python\n# ReLU梯度\n∂ReLU/∂x = {1, if x>0\n                        {0, if x≤0\n问题：Dead ReLU - 神经元可能永久\"死亡\"\n\n# Swish梯度  \n∂Swish/∂x = Swish(x) + sigmoid(x) * (1 - Swish(x))\n优势：平滑、非单调、负值也有梯度\n```\n\n**3. 门控机制 (GLU)**\n```python\n# 标准FFN (无门控)\noutput = W2(ReLU(W1(x)))\n# 所有信息等权传递\n\n# SwiGLU (有门控)\ngate = Swish(W1(x))    # 学习\"开关\"\nvalue = W2(x)           # 信息内容\noutput = W3(gate ⊙ value)  # 动态选择传递什么信息\n\n# 门控的优势：模型可以学习\"关闭\"不重要的特征\n```\n\n**可视化对比**：\n\n```\n输入: x = [0.5, -0.2, 0.8, -0.5]\n\nReLU FFN:\nx → W1 → [1.2, -0.3, 2.1, -0.8]\n            → ReLU → [1.2, 0, 2.1, 0]  # 负值全部清零\n            → W2 → output\n\nSwiGLU FFN:\nx → W1 → Swish → [1.1, -0.06, 1.9, -0.15]  # 负值保留小值\n        ↓\n        W2 → value: [0.9, 0.4, 1.5, 0.3]\n        ↓\n        gate ⊙ value → [0.99, -0.024, 2.85, -0.045]\n        ↓\n        W3 → output  # 信息更丰富，门控提供选择性\n```\n\n**为什么SwiGLU更好**：\n\n**实验结果**：\n```\n模型规模: 1B参数，训练300B tokens\n\n激活函数      验证Loss    推理速度\nReLU         2.45        1.00x (基准)\nGELU         2.42        0.98x\nSwiGLU       2.38 ✓      0.95x\n\n虽然SwiGLU稍慢，但性能提升明显\n```\n\n**原因分析**：\n\n1. **更平滑的优化**\n```\nReLU: 梯度突变，优化困难\nSwish: 梯度平滑，优化稳定\n```\n\n2. **更强的表达能力**\n```python\n# 参数量对比（d_model=512, d_ff=2048）\nReLU FFN: \n- W1: 512×2048\n- W2: 2048×512\n- 总计: 2.1M参数\n\nSwiGLU FFN:\n- W1: 512×2048\n- W2: 512×2048  \n- W3: 2048×512\n- 总计: 3.1M参数 (多50%)\n\n# 但实际中会减少d_ff来保持参数量相当\n# d_ff = 2048 * 2/3 ≈ 1365\n# 这样参数量相当，但性能仍更好\n```\n\n3. **门控带来的选择性**\n```\n传统FFN: 所有特征平等处理\nSwiGLU: 动态选择重要特征\n                → 更好的特征交互\n                → 更高的模型容量利用率\n```\n\n**实际应用**：\n```\n模型              激活函数\nGPT-2/3          GELU\nBERT             GELU  \nLLaMA 1/2        SwiGLU ✓\nPaLM             SwiGLU ✓\nMistral          SwiGLU ✓\n\n趋势：新模型普遍采用SwiGLU\n```\n\n**代码实现要点**：\n```python\n# PyTorch中SiLU = Swish\nimport torch.nn.functional as F\n\n# 方法1：使用内置\nF.silu(x)  # 等价于 x * sigmoid(x)\n\n# 方法2：手动实现\ndef swish(x):\n        return x * torch.sigmoid(x)\n\n# SwiGLU完整实现\ndef swiglu_ffn(x, w1, w2, w3):\n        gate = F.silu(F.linear(x, w1))\n        value = F.linear(x, w2)\n        return F.linear(gate * value, w3)\n```\n\n**总结**：\n- ReLU: 简单快速，但梯度hard、表达能力有限\n- SwiGLU: 平滑梯度、门控选择、表达能力强\n- 代价: 参数量增加（但可调整d_ff补偿）\n- 结论: 大模型时代，性能提升>计算代价，SwiGLU成为主流"
    },
    {
        "id": 306,
        "type": "简答",
        "topic": "Transformer进阶",
        "difficulty": "medium",
        "question": "为什么现代LLM使用Pre-LN而不是Post-LN？两者在训练稳定性上有何差异？",
        "answer": "Pre-LN在残差连接之前做归一化，提供更直接的梯度路径，训练更稳定。Post-LN在残差之后归一化，深层网络容易梯度爆炸/消失，需要warmup等技巧。Pre-LN可直接用大学习率训练深层模型。",
        "explanation": "**两种架构对比**：\n\n**Post-LN (原始Transformer)**：\n```python\n        x = self.norm(x + self.attention(x))\n        #                 ↑ 先加残差，后归一化\n```\n\n**Pre-LN (现代LLM)**：\n```python\n        x = x + self.attention(self.norm(x))\n        #   ↑ 残差在外层          ↑ 先归一化，后计算\n                \n```\n\n\n\n**关键差异：梯度流动**\n\n**1. Post-LN的问题**\n```python\n# 梯度回传路径\n∂L/∂x = ∂L/∂output * ∂LN/∂(x + sublayer(x)) * (1 + ∂sublayer/∂x)\n                                                ↑\n                                        梯度需要经过LayerNorm\n\n# LayerNorm的梯度\n∂LN/∂x 依赖于输入的统计量\n当 x + sublayer(x) 的方差很大时，梯度可能很小\n→ 深层网络中梯度消失\n```\n\n**2. Pre-LN的优势**\n```python\n# 梯度回传有两条路径\n∂L/∂x = ∂L/∂output * (1 + ∂sublayer/∂(LN(x)) * ∂LN/∂x)\n                                                ↑\n                                        直接的恒等映射！\n\n# 即使 sublayer 梯度消失，\n# 梯度仍可以通过残差直接回传\n→ 训练稳定\n```\n\n**数学分析**：\n\n**Post-LN梯度范数**：\n```\n假设有L层，每层输出幅度为α\n\nLayer L:   output = LN(x + sublayer)\nLayer L-1: output = LN(x + sublayer)\n...\nLayer 1:   output = LN(x + sublayer)\n\n梯度从第L层传到第1层，需要经过L个LayerNorm\n||∂L/∂x₁|| ≈ ||∂L/∂x_L|| * ∏(∂LN_i)\n                                                        ↑\n                                                L个LN的梯度连乘\n                                                → 可能指数级衰减\n```\n\n**Pre-LN梯度范数**：\n```\nLayer L:   output = x + sublayer(LN(x))\nLayer L-1: output = x + sublayer(LN(x))\n\n梯度传递：\n∂L/∂x₁ = ∂L/∂x_L * [1 + Σ(子层梯度)]\n                                            ↑\n                                    至少为1！\n\n即使所有子层梯度都为0，梯度仍能传递\n→ 类似ResNet的\"高速公路\"\n```\n\n**实验对比**：\n\n**训练曲线稳定性**\n```\nPost-LN (GPT-2, 24层):\n学习率: 需要从小到大warmup\n                0 → 6e-4 (5000 steps)\nEpoch 1: Loss抖动大，可能发散 ❌\nEpoch 10: 逐渐稳定\n\nPre-LN (GPT-3风格):\n学习率: 可以直接用大学习率\n                3e-4 (无需warmup)  ✓\nEpoch 1: 平滑下降\nEpoch 10: 持续稳定\n```\n\n**层数扩展性**\n```\n模型深度    Post-LN成功率    Pre-LN成功率\n12层        95%             100%\n24层        70%             100%\n48层        30% ❌          100% ✓\n96层        5% ❌           95% ✓\n\nPost-LN在深层网络很难训练\n```\n\n**实际案例**：\n\n```python\n# 训练48层Transformer的经验\n\n# Post-LN: 需要大量技巧\nconfig_post = {\n        'warmup_steps': 10000,     # 长时间warmup\n        'init_std': 0.02 / sqrt(48),  # 小初始化\n        'gradient_clip': 1.0,      # 梯度裁剪\n        'lr': 1e-4,                # 小学习率\n}\n# 即使这样，训练仍可能发散\n\n# Pre-LN: 简单配置即可\nconfig_pre = {\n        'warmup_steps': 2000,      # 短warmup\n        'init_std': 0.02,          # 标准初始化\n        'gradient_clip': 1.0,      # 标准裁剪\n        'lr': 3e-4,                # 正常学习率\n}\n# 训练稳定，收敛快\n```\n\n**为什么原始Transformer用Post-LN**：\n\n```\n历史原因：\n- 2017年提出时，模型较浅(6层encoder + 6层decoder)\n- 6层网络用Post-LN问题不大\n- 当时ResNet等用的是Post-Activation，类似思路\n\n现代演进：\n- 模型越来越深(96层+)\n- Post-LN的问题凸显\n- Pre-LN成为标准\n```\n\n\n**现代LLM的选择**：\n\n```\n模型          归一化位置    层数\nBERT          Post-LN      12/24\nGPT-2         Post-LN      12/24/36/48\nGPT-3         Pre-LN       96 ✓\nLLaMA         Pre-LN       32/80 ✓\nPaLM          Pre-LN       118 ✓\nLLaMA-2       Pre-LN       80 ✓\n\n明确趋势：深层模型全部使用Pre-LN\n```\n\n**额外优势**：\n\n1. **不需要最后的LayerNorm**\n```python\n# Post-LN: 需要最后一个LN\noutput = final_layer_norm(transformer_blocks(x))\n\n# Pre-LN: 最后一层已经有LN了\noutput = transformer_blocks(x)  # 更简洁\n```\n\n2. **更好的特征表示**\n```\nPre-LN让每层输入都是归一化的\n→ 每层的优化问题更简单\n→ 特征学习更高效\n```\n\n**总结对比表**：\n\n```\n特性              Post-LN          Pre-LN\n训练稳定性        较差❌          优秀✓\n深层网络支持      困难❌          容易✓\n学习率调优        需要技巧         直接用\nwarmup需求       必需(长)        可选(短)\n梯度流动          依赖LN          直接残差\n现代应用          罕见            主流\n```\n\n**结论**：Pre-LN是深度学习从经验到理论优化的典型案例，通过简单的调整实现了更稳定的训练！"
    },
    {"id": 6001, "type": "选择", "topic": "大模型推理与部署", "difficulty": "hard", "question": "【选择 1】设序列长度为 $n$，模型隐藏维度为 $d$，则标准 Self-Attention 在单层前向传播中，注意力计算部分（即 $QK^\\top$ 与 $\\mathrm{softmax}(QK^\\top)V$）的时间复杂度为", "options": ["A. $O(nd)$", "B. $O(n^2 d)$", "C. $O(nd^2)$", "D. $O(n^2 d^2)$"], "correct": 1, "explanation": "$QK^\\top$ 得到 $n\\times n$ 的注意力矩阵，每个元素是两个 $d$ 维向量的内积、代价 $d$，故 $O(n^2 d)$；再乘 $V$ 同阶。C 是线性投影层 $XW$ 的复杂度；D 把 $n,d$ 都当二次项，是极端高估。"},
    {"id": 6002, "type": "选择", "topic": "大模型推理与部署", "difficulty": "hard", "question": "【选择 2】关于 KV Cache 的作用，下列说法正确的是", "options": ["A. 主要用于降低 Prefill 阶段的计算量", "B. 通过缓存历史 token 的 $Q$ 向量避免重复计算", "C. 是自回归解码时降低每步时间复杂度从 $O(n^2 d)$ 到 $O(nd)$ 的关键", "D. 在 Decode 阶段可以被安全丢弃以节省显存"], "correct": 2, "explanation": "Decode 每步若不缓存 KV，需重算历史所有 token 的 $K,V$，复杂度 $O(n^2d)$；缓存后只需 $q\\cdot K$ 与 $\\mathrm{softmax}\\cdot V$，复杂度 $O(nd)$。缓存的是 $K,V$ 而非 $Q$（B 错）；Decode 恰恰依赖它（D 错）。"},
    {"id": 6003, "type": "选择", "topic": "大模型推理与部署", "difficulty": "hard", "question": "【选择 3】设模型有 $h=32$ 个注意力头，每头维度 $d_h=128$，序列长度 $L=2048$，fp16 存储。MHA、MQA、GQA（分组数 $G=8$）在单条请求 Decode 每步所需读取的 KV Cache 数据量大小关系正确的是", "options": ["A. MHA = GQA = MQA", "B. MHA > GQA > MQA 且 GQA 介于二者之间", "C. MQA > GQA > MHA", "D. MHA > MQA > GQA"], "correct": 1, "explanation": "单步需读全部 KV：$\\text{MHA}=2Lh\\,d_h\\cdot2$、$\\text{GQA}=2Lh_{\\text{KV}}d_h\\cdot2$、$\\text{MQA}=2L\\cdot1\\cdot d_h\\cdot2$ 字节。因 $h>h_{\\text{KV}}=G>1$，故 MHA > GQA > MQA。"},
    {"id": 6004, "type": "选择", "topic": "大模型推理与部署", "difficulty": "hard", "question": "【选择 4】关于 RoPE（旋转位置编码）相对于绝对正弦位置编码的优势，下列说法**错误**的是", "options": ["A. RoPE 仅作用于 $Q$、$K$ 而不作用于 $V$，相对位置信息通过旋转矩阵内积自然得到", "B. RoPE 具有远程衰减性质，有助于关注局部依赖", "C. RoPE 可通过调整旋转基 $\\theta$ 的缩放因子（如 NTK-aware scaling）实现长度外推", "D. RoPE 的引入使注意力计算复杂度从 $O(n^2d)$ 上升至 $O(n^3)$"], "correct": 3, "explanation": "RoPE 只是在 $Q$、$K$ 上做旋转矩阵乘法，复杂度仍为 $O(nd)$，**不改变**注意力 $O(n^2d)$ 的结构。A、B、C 均正确。"},
    {"id": 6005, "type": "选择", "topic": "大模型推理与部署", "difficulty": "hard", "question": "【选择 5】关于 Prefill 与 Decode 阶段的计算特性，下列判断正确的是", "options": ["A. Prefill 通常 Memory-bound，Decode 通常 Compute-bound", "B. Prefill 通常 Compute-bound，Decode 通常 Memory-bound", "C. 两阶段都是 Compute-bound", "D. 两阶段都是 Memory-bound"], "correct": 1, "explanation": "Prefill 一次处理长 prompt，算术强度高 → Compute-bound；Decode 每步只算 1 个 token 却要读全部 KV Cache，算术强度低 → Memory-bound。"},
    {"id": 6006, "type": "选择", "topic": "大模型推理与部署", "difficulty": "hard", "question": "【选择 6】PagedAttention 主要解决的显存问题**不包括**", "options": ["A. KV Cache 的内部碎片（Internal Fragmentation）", "B. KV Cache 的外部碎片（External Fragmentation）", "C. 请求序列长度差异导致的预分配浪费", "D. Decode 阶段每步矩阵乘法的算子融合效率"], "correct": 3, "explanation": "PagedAttention 以固定大小 Block（如 16 token）组织 KV Cache，消除内/外碎片与预分配浪费，但并不直接优化算子融合效率。"},
    {"id": 6007, "type": "选择", "topic": "大模型推理与部署", "difficulty": "hard", "question": "【选择 7】关于 Static Batching、Continuous Batching 与 In-flight Batching，**正确**的是", "options": ["A. Static Batching 在请求长度差异时 GPU 利用率最高", "B. Continuous Batching 允许在任意 token 边界插入新请求、踢出已完成请求", "C. In-flight Batching 等价于 Continuous Batching，只是 NVIDIA 的命名", "D. Continuous Batching 要求所有请求 Prefill 必须同时完成才能进入 Decode"], "correct": 1, "explanation": "Continuous Batching（迭代级调度）以 token 为单位调度，请求完成即让位。In-flight Batching 是 TensorRT-LLM 的实现名，含 Continuous Batching + 多请求 in-flight 优化，并非完全等价（C 错）。"},
    {"id": 6008, "type": "选择", "topic": "大模型推理与部署", "difficulty": "hard", "question": "【选择 8】下列关于 GPTQ、AWQ、SmoothQuant 三种量化算法核心思想的匹配，**正确**的是", "options": ["A. GPTQ 基于激活平滑迁移；AWQ 基于 Hessian；SmoothQuant 基于显著通道缩放", "B. GPTQ 基于 Hessian；AWQ 基于显著通道缩放；SmoothQuant 基于激活平滑迁移", "C. 三者都属于 QAT 量化感知训练方法", "D. 三者都只量化权重而不量化激活值"], "correct": 1, "explanation": "GPTQ 用 Hessian 二阶信息逐列量化权重；AWQ 识别显著权重通道并按缩放因子转移难度；SmoothQuant 用对角矩阵把激活离群点平滑到权重。三者都是 PTQ（C 错），SmoothQuant 正是为量化激活（D 错）。"},
    {"id": 6009, "type": "选择", "topic": "大模型推理与部署", "difficulty": "hard", "question": "【选择 9】大模型中 Activation 比 Weight 更难量化的根本原因，**最准确**的描述是", "options": ["A. 激活值数值范围比权重大，但分布更均匀", "B. 激活值在少数通道存在显著离群点（Outlier），导致整体量化误差被少数通道主导", "C. 激活值数量比权重多，量化开销大", "D. 激活值只在推理时出现，权重在训练时出现"], "correct": 1, "explanation": "激活值在少数通道（约 0.1%~1%）出现远大于其它通道的离群点（如 30×）；per-tensor 量化时整体 scale 被离群点拉大，正常通道精度损失严重。"},
    {"id": 6010, "type": "选择", "topic": "大模型推理与部署", "difficulty": "hard", "question": "【选择 10】关于 Speculative Decoding 的“草稿模型—验证模型”机制，下列数学结论**正确**的是", "options": ["A. 接受率越高，最终生成分布越偏离目标大模型", "B. $q$ 与 $p$ 不一致时，被接受的 token 服从 $p$，被拒绝时无修正机制", "C. $q$ 与 $p$ 不一致时，通过拒绝采样与重新归一化，最终输出严格服从 $p$", "D. 只能加速 Greedy Search，不能加速 Top-p 采样"], "correct": 2, "explanation": "以 $\\min(1,p/q)$ 接受草稿 token；拒绝则按 $(p-q)^+$ 归一化后重采样。可严格证明输出分布等于 $p$，对 Greedy 与 Top-p 均有效。"},
    {"id": 6011, "type": "选择", "topic": "大模型推理与部署", "difficulty": "hard", "question": "【选择 11】FlashAttention V1/V2 通过 Tiling 与 Recomputation 降低 HBM 读写量。设序列长度 $N$、头维度 $d$、SRAM 大小 $M$，其 IO 复杂度**正确**的是", "options": ["A. $O(N^2)$，与标准注意力相同", "B. $O(N^2 d^2/M)$，相比标准的 $O(N^2+Nd)$ 在长序列时显著降低", "C. $O(Nd)$，远低于标准注意力", "D. $O(N^2 d/M)$，与序列长度线性相关"], "correct": 1, "explanation": "FlashAttention IO 复杂度 $O(N^2d^2/M)$，$M$ 为 SRAM 大小；$M$ 较大时显著低于标准注意力的 $O(N^2+Nd)$ HBM 访问量。"},
    {"id": 6012, "type": "选择", "topic": "大模型推理与部署", "difficulty": "hard", "question": "【选择 12】下列关于 TP、PP、SP 在**推理场景**下应用的说法，**错误**的是", "options": ["A. TP 主要通过切分 Attention 与 MLP 的权重矩阵降低单卡显存与计算压力", "B. PP 推理时主要瓶颈是 Bubble 空闲与跨 stage 通信延迟，低并发下效率较低", "C. SP 主要用于切分 LayerNorm/Dropout 等层的激活，降低长序列下激活显存", "D. TP 通常在所有层（含 LayerNorm、Embedding、LM Head）都做切分，不存在复制层"], "correct": 3, "explanation": "TP **不切分** LayerNorm、RMSNorm（这些层被复制到每个 rank）；Embedding/LM Head 可按词表维度切分。“所有层都切分”错误。"},
    {"id": 6013, "type": "填空", "topic": "大模型推理与部署", "difficulty": "hard", "question": "【填空 1】设 Self-Attention 序列长度为 $n$、隐藏维度为 $d$，则前向计算 $QK^\\top$ 的时间复杂度为____，空间复杂度（注意力分数矩阵所需显存）为____。", "answer": "时间 $O(n^2 d)$；空间 $O(n^2)$", "explanation": "$QK^\\top$ 产生 $n\\times n$ 分数矩阵，每元素是 $d$ 维内积 → 时间 $O(n^2d)$；矩阵需驻留显存 → 空间 $O(n^2)$。这是长序列爆显存的根源，也是 FlashAttention 要消掉的中间矩阵。"},
    {"id": 6014, "type": "填空", "topic": "大模型推理与部署", "difficulty": "hard", "question": "【填空 2】设模型层数 $L=32$、注意力头数 $h=32$、每头维度 $d_h=128$，MHA + fp16 存储。一条长度 $n=4096$ 的请求，其完整 KV Cache 占用显存为____字节（用 $2^k$ 形式表示）。", "answer": "$2^{36}$ 字节 = 64 GB", "explanation": "$M_{\\text{KV}}=2\\cdot L\\cdot n\\cdot h\\cdot d_h\\cdot 2\\text{B}=2\\times32\\times4096\\times32\\times128\\times2=2^{36}$ 字节 $=64$ GB。单条 4k 请求单层 32 头就 64GB —— 这正是 GQA/MQA、PagedAttention、KV Offloading 的存在理由。"},
    {"id": 6015, "type": "填空", "topic": "大模型推理与部署", "difficulty": "hard", "question": "【填空 3】在 GQA 中，若 $h=40$ 个 Query 头、KV 头数 $h_{\\text{KV}}=8$，则每个 KV 头被____个 Query 头共享；当 $h_{\\text{KV}}=$____时 GQA 退化为 MQA。", "answer": "共享 $40/8=5$ 个；$h_{\\text{KV}}=1$ 时退化为 MQA", "explanation": "$h_{\\text{KV}}=h$ 是 MHA，$h_{\\text{KV}}=1$ 是 MQA，中间即 GQA。"},
    {"id": 6016, "type": "填空", "topic": "大模型推理与部署", "difficulty": "hard", "question": "【填空 4】Top-p（Nucleus）采样中，设当前步 softmax 后概率 $\\{(w_i,p_i)\\}_{i=1}^V$ 且 $p_i$ 已降序。核集 $V_p$ 定义为____；之后在该集合内按归一化概率____采样。", "answer": "$V_p=\\min\\{k\\mid\\sum_{i=1}^k p_i\\ge p\\}$；按 $p_i/\\sum_{w_j\\in V_p}p_j$ 采样", "explanation": "按概率降序累加，取累积概率首次 $\\ge p$ 的最小前缀作为候选集，再在集合内重新归一化采样。候选集大小随分布动态变化。"},
    {"id": 6017, "type": "填空", "topic": "大模型推理与部署", "difficulty": "hard", "question": "【填空 5】RoPE 对位置 $m$ 的 query/key 向量的旋转作用可写成块对角矩阵 $R_m=$____，使得 $\\langle R_m\\mathbf{q},R_n\\mathbf{k}\\rangle$ 仅依赖于相对位置____。", "answer": "$R_m=\\mathrm{diag}\\big(\\begin{psmallmatrix}\\cos m\\theta_0&-\\sin m\\theta_0\\\\\\sin m\\theta_0&\\cos m\\theta_0\\end{psmallmatrix},\\dots\\big)$；依赖 $m-n$", "explanation": "把向量两两配对，每对用 $2\\times2$ 旋转子块、旋转角 $m\\theta_i$。两旋转矩阵内积时旋转角相减，结果只依赖 $m-n$。"},
    {"id": 6018, "type": "填空", "topic": "大模型推理与部署", "difficulty": "hard", "question": "【填空 6】Speculative Decoding 中草稿模型一次提议 $k$ 个 token，每个接受概率独立为 $\\alpha$，则期望接受 token 数为____；若要每轮稳定得到 2 个有效 token，需 $\\alpha\\ge$____（取 $k=4$，保留两位小数）。", "answer": "$\\sum_{i=1}^k\\alpha^i=\\dfrac{\\alpha(1-\\alpha^k)}{1-\\alpha}$；$\\alpha\\ge 0.54$", "explanation": "第 $i$ 个被接受要求前 $i$ 个都接受，概率 $\\alpha^i$，几何级数求和得 $\\frac{\\alpha(1-\\alpha^k)}{1-\\alpha}$。解 $\\frac{\\alpha(1-\\alpha^4)}{1-\\alpha}\\ge2$ 得 $\\alpha\\gtrsim0.54$。"},
    {"id": 6019, "type": "简答", "topic": "大模型推理与部署", "difficulty": "hard", "question": "【解答 19｜KV Cache 必要性推导】$L$ 层 Transformer 自回归生成，序列长 $n$、隐藏维 $d$、头数 $h$、$d_h=d/h$、fp16。(1) 不用 KV Cache 时生成第 $n+1$ 个 token 的注意力与 KV 构造 FLOPs；(2) 用 KV Cache 时的注意力 FLOPs，并说明从 $O(n^2d)$ 降到 $O(nd)$ 的原因；(3) 写出单条请求 KV Cache 显存公式并解释 Decode 为何显存带宽受限。", "answer": "(1) 不用缓存：需重算 $K=X_{1:n+1}W_K,V=X_{1:n+1}W_V$，两矩阵乘各 $2(n+1)d^2$，合计 $4(n+1)d^2$；注意力 $S=QK^\\top,O=\\mathrm{softmax}(S)V$ 为 $4(n+1)^2d$。单步总 $\\approx O(n^2d+nd^2)$，长序列主导 $O(n^2d)$。\n(2) 用缓存：只算 $q_{n+1}=x_{n+1}W_Q$（$2d^2$），$K,V$ 已缓存只需读取；注意力 $s=q_{n+1}K^\\top,o=\\mathrm{softmax}(s)V$ 为 $4nd=O(nd)$，比 (1) 降 $n$ 倍。核心是把“对全部历史 token 重算 $K,V$”换成“只算当前 $q$”，二次项降为一次项。\n(3) $M_{\\text{KV}}=2(K{+}V)\\cdot L\\cdot n\\cdot h\\cdot d_h\\cdot \\text{bytes}$。Decode 每步 FLOPs 仅 $O(nd)$ 却要读 $O(L\\cdot n\\cdot h\\cdot d_h)$ 字节，算术强度约 $1/d_h\\sim1/128$，远低于 A100 Roofline 转折点（约 100 FLOPs/Byte），故 Decode 是 Memory-bound，显存带宽成瓶颈。", "explanation": "本题串起 KV Cache 的全部 why：复杂度从二次降一次、显存公式、以及为什么 Decode 卡在显存带宽。记住结论：**Decode 是 Memory-bound**。"},
    {"id": 6020, "type": "简答", "topic": "大模型推理与部署", "difficulty": "hard", "question": "【解答 20｜RoPE 数学推导】对每对 $(x_{2i},x_{2i+1})$ 用旋转角 $m\\theta_i$（$\\theta_i=10000^{-2i/d}$）旋转。(1) 写出 $\\langle R_m\\mathbf{q},R_n\\mathbf{k}\\rangle$ 展开并证明仅依赖 $m-n$；(2) 解释长度外推优势与 NTK-aware scaling 修改 $\\theta_i$ 的方式及直觉。", "answer": "(1) 记 $q_i=(q_{2i},q_{2i+1})^\\top$，则 $\\langle R_mq,R_nk\\rangle=\\sum_i q_i^\\top R_{m,i}^\\top R_{n,i}k_i$。由旋转矩阵群性质 $R_{m,i}^\\top R_{n,i}=R_{n-m,i}$（旋转角相减），故 $=\\sum_i q_i^\\top R_{n-m,i}k_i$，只依赖 $m-n$（$\\cos$ 偶、$\\sin$ 奇）。即把绝对位置转化为相对位置，无需显式位置偏置。\n(2) 绝对位置编码超出训练长度 $L_{\\text{train}}$ 即外推崩溃；RoPE 相对性使分布在训练范围内即可处理，但 $m\\theta_i$ 在 $m>L_{\\text{train}}$ 仍超出训练周期。NTK-aware：$\\theta_i'=\\text{base}^{-2i/d}\\cdot s^{-2i/d}$，$s=L_{\\text{new}}/L_{\\text{train}}$。直觉：高频（小 $i$）几乎不缩放保留精细位置感知，低频（大 $i$）按 $s$ 缩放把周期拉长到新长度，相当于在频率空间做插值，比线性插值 PI 保留更多高频信息。", "explanation": "考点：旋转矩阵相乘 = 角度相减（相对位置的来源）；NTK-aware 是“频域插值”，高频不动、低频拉长。"},
    {"id": 6021, "type": "简答", "topic": "大模型推理与部署", "difficulty": "hard", "question": "【解答 21｜FlashAttention 原理】(1) 写出标准注意力 $S=QK^\\top,P=\\mathrm{softmax}(S),O=PV$ 的 HBM 读写量；(2) 描述 Tiling 策略与 running statistic $(m,\\ell)$ 增量 softmax 更新公式；(3) 解释 Recomputation 为何“以算代存”、反向 IO 仍为 $O(N^2d^2/M)$。", "answer": "(1) 读 $Q,K$ 共 $2nd$，写 $S$ $n^2$，读 $S$ 算 softmax $n^2$，写 $P$ $n^2$，读 $P,V$ $n^2+nd$，写 $O$ $nd$。总 $\\approx O(n^2+nd)$，长序列由 $n^2$ 主导。\n(2) 取 $B_r=B_c=\\Theta(M/d)$，$Q$ 按行分块、$K,V$ 按列分块。对每个 $Q_i$ 依次载入 $K_j,V_j$ 到 SRAM 算局部 $S_{ij}$，用 running statistic 增量更新：$m^{\\text{new}}=\\max(m^{\\text{old}},\\mathrm{rowmax}(S_{ij}))$，$\\ell^{\\text{new}}=e^{m^{\\text{old}}-m^{\\text{new}}}\\ell^{\\text{old}}+\\mathrm{rowsum}(e^{S_{ij}-m^{\\text{new}}})$，$\\tilde O^{\\text{new}}=e^{m^{\\text{old}}-m^{\\text{new}}}\\tilde O^{\\text{old}}+e^{S_{ij}-m^{\\text{new}}}V_j$，最终 $O_i=\\tilde O_i/\\ell_i$。$S,P$ 不写回 HBM，总访问 $\\approx O(N^2d^2/M)$。\n(3) 反向不存 $S,P$，而是重新分块计算 $S_{ij}=Q_iK_j^\\top$，额外 $O(N^2d)$ FLOPs，但 HBM 访问仍 $O(N^2d^2/M)$，避免存储 $N^2$ 大矩阵——HBM 受限的 GPU 上“以算代存”划算。", "explanation": "核心：不物化 $n\\times n$ 中间矩阵，靠 online softmax 增量更新。反向用重算换显存，IO 复杂度不变。"},
    {"id": 6022, "type": "简答", "topic": "大模型推理与部署", "difficulty": "hard", "question": "【解答 22｜SmoothQuant 等价变换】线性层 $Y=XW$，$X\\in\\mathbb{R}^{n\\times d_{in}}$。(1) 写出对角缩放 $S=\\mathrm{diag}(s_1,\\dots)$ 并证明 $Y=(XS)(S^{-1}W)$ 等价；(2) 给出 $s_j$ 公式（激活通道最大绝对值 $c_j$、权重列最大绝对值 $w_j$、强度 $\\alpha$）并解释 $\\alpha=0,1$ 含义；(3) 论述为何把难量化激活变易量化、权重侧仍保精度。", "answer": "(1) $XW=X\\,SS^{-1}\\,W=(XS)(S^{-1}W)$，令 $\\hat X=XS,\\hat W=S^{-1}W$，则 $Y=\\hat X\\hat W$ 在浮点误差内严格相等。\n(2) $s_j=c_j^{\\alpha}/w_j^{1-\\alpha},\\ \\alpha\\in[0,1]$。$\\alpha=0$：$s_j=1/w_j$，只缩放权重、激活不变；$\\alpha=1$：$s_j=c_j$，把激活离群点完全迁到权重、激活变平坦。实践 $\\alpha\\approx0.5$（OPT-175B）平衡两侧。\n(3) 变换后 $\\hat X_{:,j}=s_jX_{:,j}$，方差 $s_j^2\\mathrm{Var}$。离群通道（$c_j$ 大）被 $s_j$ 缩小压低幅度；权重侧 $\\hat W_{j,:}=W_{j,:}/s_j$ 放大，但权重本就平坦无离群点，放大后仍在量化范围内。把难度从激活迁到权重，两侧都能 INT8，支持 W8A8 全量化推理。", "explanation": "一句话：用对角矩阵把激活的离群尖峰“摊”给权重，让两边都好量化。$\\alpha$ 控制迁移强度。"},
    {"id": 6023, "type": "简答", "topic": "大模型推理与部署", "difficulty": "hard", "question": "【解答 23｜Speculative Decoding 数学保证】草稿 $q_\\theta$ 一次出 $k$ 个候选，目标 $p_\\phi$ 并行验证。(1) 写出第 $i$ 个候选接受概率 $r_i$ 与拒绝后的修正采样分布；(2) 证明最终输出严格服从 $p_\\phi$；(3) 设草稿/目标每步延迟 $t_d,t_v$、接受率 $\\alpha$，推导加速比 $S(k)$ 并讨论 $k$ 的选择。", "answer": "(1) $r_i=\\min(1,p(\\tilde x_i)/q(\\tilde x_i))$；拒绝则按 $p_{\\text{resample}}(x)=\\frac{\\max(0,p(x)-q(x))}{\\sum_{x'}\\max(0,p(x')-q(x'))}$ 重采样并停止本轮。\n(2) $P(\\text{out}=x)=q(x)\\min(1,p/q)+\\sum_{x'}q(x')(1-\\min(1,p(x')/q(x')))p_{\\text{resample}}(x)=\\min(q,p)+[\\sum_{x'}(q-p)^+]p_{\\text{resample}}(x)$。因 $\\sum(q-p)^+=\\sum(p-q)^+=:Z$ 且 $p_{\\text{resample}}=(p-q)^+/Z$，代入得 $\\min(q,p)+(p-q)^+=p(x)$。对任意 $p$（含 Top-p 截断）成立。\n(3) 单轮延迟 $\\approx t_d+t_v$，期望产出 $\\frac{\\alpha(1-\\alpha^k)}{1-\\alpha}$，故 $S(k)=\\frac{\\alpha(1-\\alpha^k)}{1-\\alpha}\\cdot\\frac{t_v}{t_d+t_v}$。$k$ 增大产出增多但草稿延迟线性增加，最优 $k^*$ 满足边际产出=边际成本；工程按在线 Acceptance Rate 动态调 $k\\in\\{2,3,4,8\\}$。", "explanation": "记忆点：拒绝采样的 $(p-q)^+$ 归一化恰好补齐分布缺口，使输出无偏等于 $p$。这是投机解码“免费加速、不掉精度”的理论基石。"},
    {"id": 6024, "type": "简答", "topic": "大模型推理与部署", "difficulty": "hard", "question": "【解答 24｜压轴·系统级综合优化】单卡 A100-80GB 跑 70B(fp16)，在线对话（均 2k、峰 32k）+ 离线 128k 摘要。现象：(a) 长 Prefill 致在线 Decode P99 毛刺；(b) 并发提升后 SM 仅 45%；(c) 128k 频繁 OOM。请逐条分析根因并给方案，(c) 设计 PagedAttention+KV Offloading+Prefix Caching 混合方案并量化收益。", "answer": "(a) 根因：32k 长 Prefill 单次大 batch 占用 GPU 数十毫秒，Decode 被阻塞 → P99 毛刺（长 Compute-bound 阻塞 Memory-bound）。Chunked Prefill：把长 Prefill 切成 512–2048 token 的 chunk，每步只处理一个并与 Decode 同 batch；chunk 大小取单 chunk 计算时间 ≤ Decode 步间隔（10–20ms）；与 Continuous Batching 协同，调度器每 iter 先保 Decode 命中、剩余预算给 Prefill chunk，短请求可插队；chunk 间共享 KV 累加到 block table。毛刺从 30ms+ 降到恒定 5–10ms。\n(b) 根因：Decode 每条只算 1 token，GEMM 退化 GEMV，密度低 + padding 浪费。优化（≥3）：①提高并发(Max-Num-Seqs↑) 让 GEMV→GEMM；②GQA/MQA 减少 KV 读取使其向 Compute-bound 靠拢；③Chunked Prefill 与 Decode 混 batch 平衡算术强度；④CUDA Graph/算子融合减少 launch 空隙；⑤Prefix Caching 复用 System Prompt KV 提高有效 batch。\n(c) 三级存储“显存—内存—SSD”按热度流动：PagedAttention(GPU) 只留近窗口+高频 KV 按 16-token block 分页；KV Offloading(CPU) 久未访问 block 经 PCIe 异步 prefetch/evict；NVMe 兜底超长远端 block；Prefix Caching 复用共享前缀。量化（$L{=}80,h{=}64,d_h{=}128$）：单 token KV $=2\\cdot80\\cdot64\\cdot128\\cdot2\\text{B}\\approx2.6$MB，128k 总 $\\approx332$GB 远超 80GB。方案后 GPU 留近 4k≈10GB、CPU(256GB) 放中段 100k≈260GB、剩 24k 落 NVMe≈60GB；10 并发共享 4k System Prompt 经 Prefix Caching 省 $9\\times10=90$GB；单卡 128k 并发从 0 提到约 5–10，吞吐 5×+。瓶颈是 PCIe(≈64GB/s)，需预取+异步流掩盖传输，使 Decode 计算与 KV 拷贝重叠。", "explanation": "压轴题把全卷串起来：(a) Chunked Prefill 治毛刺、(b) 提并发/GQA/融合治 SM 利用率、(c) 三级 KV + Prefix Caching 治 OOM。务必会算 “单 token KV 显存” 与总量。"},
    {"id":"mlt-easy-01","type":"选择","difficulty":"easy","question":"【基础卷 01】下列哪个任务属于无监督学习？","options":["A. 根据历史成交价预测房价","B. 用已标注的邮件识别垃圾邮件","C. 按购买行为给无标签的顾客分组","D. 通过奖惩训练机器人走路"],"correct":2,"explanation":"顾客没有预设类别，模型自己找出相似的群体，这叫聚类。A 和 B 有标签，D 有奖励信号。","topic":"机器学习训练与泛化"},
    {"id":"mlt-easy-02","type":"选择","difficulty":"easy","question":"【基础卷 02】以下哪个预测目标属于回归任务？","options":["A. 明天的最高气温","B. 明天是否下雨","C. 明天的天气类别","D. 明天的风向类别"],"correct":0,"explanation":"气温是连续数值，其余目标都是类别。","topic":"机器学习训练与泛化"},
    {"id":"mlt-easy-03","type":"选择","difficulty":"easy","question":"【基础卷 03】用梯度下降训练线性模型时，哪一项通常是超参数？","options":["A. 偏置","B. 第一个特征的权重","C. 第二个特征的权重","D. 学习率"],"correct":3,"explanation":"学习率控制更新步长。权重和偏置由训练过程学习。","topic":"机器学习训练与泛化"},
    {"id":"mlt-easy-04","type":"选择","difficulty":"easy","question":"【基础卷 04】在梯度非零处，普通梯度下降沿哪个方向更新？","options":["A. 正梯度方向","B. 负梯度方向","C. 与梯度垂直的方向","D. 参数向量的方向"],"correct":1,"explanation":"沿负梯度方向走足够小的一步，可以使目标函数下降。","topic":"机器学习训练与泛化"},
    {"id":"mlt-easy-05","type":"选择","difficulty":"easy","question":"【基础卷 05】真实标签为 0，模型预测为 1 的概率是 0.2。交叉熵损失是多少？","options":["A. −ln 0.2","B. 0.2","C. −ln 0.8","D. 0.8"],"correct":2,"explanation":"真实类别是 0，模型给它的概率为 1 − 0.2 = 0.8。取负对数就得到损失。","topic":"机器学习训练与泛化"},
    {"id":"mlt-easy-06","type":"选择","difficulty":"easy","question":"【基础卷 06】反向传播的主要作用是什么？","options":["A. 计算损失对各参数的梯度","B. 划分训练集","C. 选择学习率","D. 决定网络层数"],"correct":0,"explanation":"反向传播利用链式法则求梯度，优化器再利用梯度更新参数。","topic":"机器学习训练与泛化"},
    {"id":"mlt-easy-07","type":"选择","difficulty":"easy","question":"【基础卷 07】训练误差很低，同分布的验证误差却很高，最可能是什么情况？","options":["A. 欠拟合","B. 泛化良好","C. 学习率一定太小","D. 过拟合"],"correct":3,"explanation":"模型在已见样本上表现好，却没能把规律推广到新样本。","topic":"机器学习训练与泛化"},
    {"id":"mlt-easy-08","type":"选择","difficulty":"easy","question":"【基础卷 08】标准化所需的均值和标准差应从哪里估计？","options":["A. 测试集","B. 训练集","C. 验证集","D. 全部数据"],"correct":1,"explanation":"在训练集上估计统计量，再用同一组统计量变换验证集和测试集，避免数据泄漏。","topic":"机器学习训练与泛化"},
    {"id":"mlt-easy-09","type":"选择","difficulty":"easy","question":"【基础卷 09】想让部分特征的权重恰好为零，通常优先考虑哪种方法？","options":["A. 增大批量","B. 动量法","C. L1 正则化","D. 提高学习率"],"correct":2,"explanation":"L1 惩罚更容易产生稀疏解，让部分权重变为零。","topic":"机器学习训练与泛化"},
    {"id":"mlt-easy-10","type":"选择","difficulty":"easy","question":"【基础卷 10】采用早停时，通常依据哪组数据的表现选择最佳轮次？","options":["A. 验证集","B. 训练集","C. 测试集","D. 全部数据"],"correct":0,"explanation":"选择轮次属于模型选择。测试集留到方案确定后做独立评价。","topic":"机器学习训练与泛化"},
    {"id":"mlt-easy-11","type":"填空","difficulty":"easy","question":"【基础卷 11】数据矩阵 X 的每行是一个样本，每列是一个特征。120 个样本各有 5 个特征，则 X 的形状为 ________（行数 × 列数）。","answer":"120 × 5","explanation":"样本数在前，特征数在后。","topic":"机器学习训练与泛化"},
    {"id":"mlt-easy-12","type":"填空","difficulty":"easy","question":"【基础卷 12】线性模型的预测值为 wx + b。若 w = 2，x = 3，b = −1，则预测值为 ________。","answer":"5","explanation":"代入得 2 × 3 − 1 = 5。","topic":"机器学习训练与泛化"},
    {"id":"mlt-easy-13","type":"填空","difficulty":"easy","question":"【基础卷 13】半平方损失 ℓ = (预测值 − 真实值)² / 2。预测值为 5，真实值为 3，损失为 ________。","answer":"2","explanation":"半平方损失为 (5 − 3)² / 2 = 2。","topic":"机器学习训练与泛化"},
    {"id":"mlt-easy-14","type":"填空","difficulty":"easy","question":"【基础卷 14】三个样本的损失依次为 1、2、6。按样本平均计算，经验风险为 ________。","answer":"3","explanation":"经验风险为 (1 + 2 + 6) / 3 = 3。","topic":"机器学习训练与泛化"},
    {"id":"mlt-easy-15","type":"填空","difficulty":"easy","question":"【基础卷 15】训练集有 100 个样本，每批 20 个，每批更新一次。完整遍历一轮共更新 ________ 次。","answer":"5","explanation":"每轮有 100 / 20 = 5 个批次。","topic":"机器学习训练与泛化"},
    {"id":"mlt-easy-16","type":"填空","difficulty":"easy","question":"【基础卷 16】激活函数 ReLU(z) = max(0, z)。当 z = −3 时，其输出为 ________。","answer":"0","explanation":"输入为负时，ReLU 输出 0。","topic":"机器学习训练与泛化"},
    {"id":"mlt-easy-17","type":"填空","difficulty":"easy","question":"【基础卷 17】若 u = 2x，v = 3u，则根据链式法则，dv/dx = ________。","answer":"6","explanation":"dv/dx = (dv/du)(du/dx) = 3 × 2 = 6。","topic":"机器学习训练与泛化"},
    {"id":"mlt-easy-18","type":"填空","difficulty":"easy","question":"【基础卷 18】全连接层有 3 个输入、2 个输出，每个输出有一个偏置，共有 ________ 个可训练参数。","answer":"8","explanation":"共有 3 × 2 = 6 个权重和 2 个偏置。","topic":"机器学习训练与泛化"},
    {"id":"mlt-easy-19","type":"填空","difficulty":"easy","question":"【基础卷 19】模型在未见过的同分布样本上也能保持良好表现，这种能力称为 ________ 能力。","answer":"泛化","explanation":"关注模型在未见样本上的表现。","topic":"机器学习训练与泛化"},
    {"id":"mlt-easy-20","type":"填空","difficulty":"easy","question":"【基础卷 20】L2 正则项为 λ(w₁² + w₂²)。若 λ = 0.1，w₁ = 3，w₂ = 4，则正则项的值为 ________。","answer":"2.5","explanation":"按题设计算 0.1 × (9 + 16) = 2.5。 本题给的是 λ 乘平方和。若题目改用 λ/2 乘平方和，结果会减半。","topic":"机器学习训练与泛化"},
    {"id":"mlt-easy-21","type":"简答","difficulty":"easy","question":"【基础卷 21】设 p 是一封邮件为垃圾邮件的预测概率，垃圾邮件标签为 1。分别写出真实标签为 1、0 时的二分类交叉熵。对一封正常邮件，甲、乙模型给出 p = 0.1、0.4。按 0.5 分类，两个模型各预测哪类？谁的损失更小？","answer":"标签为 1 时取 −ln p，标签为 0 时取 −ln(1 − p)。甲、乙都预测为正常邮件，甲的损失更小。","explanation":"两个预测概率都低于 0.5。真实类别是正常邮件，甲给它的概率是 0.9，乙给它的概率是 0.6。负对数随概率增大而减小，所以甲的损失更小。","topic":"机器学习训练与泛化"},
    {"id":"mlt-easy-22","type":"简答","difficulty":"easy","question":"【基础卷 22】模型预测值为 wx，损失 J(w) = (wx − y)² / 2。令 x = 2，y = 4，初始 w = 1。求初始预测值、初始损失和梯度。以学习率 0.1 更新一次 w，损失下降了吗？","answer":"初始预测值为 2，损失为 2，梯度为 −4。更新后 w = 1.4，损失降至 0.72。","explanation":"J′(w) = (wx − y)x，代入得 (2 − 4) × 2 = −4。新权重为 1 − 0.1 × (−4) = 1.4。重新计算预测值 2.8，损失为 (2.8 − 4)² / 2 = 0.72。","topic":"机器学习训练与泛化"},
    {"id":"mlt-easy-23","type":"简答","difficulty":"easy","question":"【基础卷 23】第 5、10、15 轮的训练 MSE 依次为 0.40、0.20、0.10，验证 MSE 依次为 0.45、0.30、0.38。只能保存一轮的模型时，应该选哪轮？解释后两次记录反映的现象，以及为什么不用测试集选择轮次。","answer":"选第 10 轮，验证 MSE 最低。此后有过拟合迹象。用测试集挑轮次会损害最终评价的独立性。","explanation":"第 10 到 15 轮，训练误差从 0.20 降到 0.10，验证误差却从 0.30 升到 0.38。训练轮数属于模型选择的一部分，应根据验证表现确定，保留独立测试集评价最终方案。","topic":"机器学习训练与泛化"},
    {"id":"mlt-medium-01","type":"选择","difficulty":"medium","question":"【中等卷 01】房价模型把面积单位从平方米换成百平方米，同一套房的输入从 120 变成 1.2。原面积权重为 2，截距不变，也不做标准化。若所有房子的预测保持不变，新的权重和对应的 L2 惩罚各如何变化？ 只惩罚面积权重，正则化系数 λ 保持为同一个正数。","options":["A. 权重为 0.02，惩罚变成原来的万分之一","B. 权重为 200，惩罚变成原来的 100 倍","C. 权重为 200，惩罚变成原来的 1 万倍","D. 权重仍为 2，惩罚不变"],"correct":2,"explanation":"面积数值除以 100，权重就要乘 100，才能让 2 × 120 = 200 × 1.2。L2 惩罚看权重的平方，所以放大 100² 倍。预测完全没变，不能仅凭权重变大就断定过拟合。","topic":"机器学习训练与泛化"},
    {"id":"mlt-medium-02","type":"选择","difficulty":"medium","question":"【中等卷 02】有 80 台机器，每台都记录了 50 段振动信号。模型将用于从未见过的新机器。哪种做法最能检验这种泛化能力？","options":["A. 按机器分组划分，只用训练组估计均值和标准差","B. 打乱所有片段再划分，只用训练集做标准化拟合","C. 按机器分组划分，用全部机器估计均值和标准差","D. 每台机器前 40 段训练，后 10 段测试"],"correct":0,"explanation":"要模拟新机器，同一台机器的片段就不能跨集合。预处理参数也只能从训练组估计。按时间切分同一台机器，考查的是已知机器未来的表现。","topic":"机器学习训练与泛化"},
    {"id":"mlt-medium-03","type":"选择","difficulty":"medium","question":"【中等卷 03】两条样本的真实标签依次为 1、0。甲模型预测为 1 的概率依次为 0.80、0.20，乙模型依次为 0.99、0.40。分类阈值为 0.5，哪项比较正确？","options":["A. 甲的准确率更高","B. 乙的平均交叉熵更低，准确率相同","C. 两者的准确率和平均交叉熵都相同","D. 甲的平均交叉熵更低，准确率相同"],"correct":3,"explanation":"两个模型都答对了两题。真实类别的概率乘积，甲为 0.80 × 0.80 = 0.64，乙为 0.99 × 0.60 = 0.594。平均交叉熵是对乘积取负对数后除以 2，乘积越大，损失越小。","topic":"机器学习训练与泛化"},
    {"id":"mlt-medium-04","type":"选择","difficulty":"medium","question":"【中等卷 04】用梯度下降最小化 J(w) = 2w²，初值 w₀ = 5，学习率固定为 0.4。连续更新时会出现什么现象？","options":["A. 权重一直为正，逐步趋近 0","B. 权重正负交替，损失逐步趋近 0","C. 权重正负交替，损失保持不变","D. 权重正负交替，损失越来越大"],"correct":1,"explanation":"导数是 4w，每步新权重为 w − 0.4 × 4w = −0.6w。前几步是 5、−3、1.8。虽然每一步都越过最低点，损失却变为上一步的 0.36 倍。","topic":"机器学习训练与泛化"},
    {"id":"mlt-medium-05","type":"选择","difficulty":"medium","question":"【中等卷 05】两个特征在所有训练样本上的取值完全相同。甲的权重是 (4, 0)，乙是 (2, 2)，截距相同。比较这两组权重，哪项正确？ 两组的训练损失相同。每种惩罚内都使用相同的正系数。","options":["A. L1 更偏好甲，L2 更偏好乙","B. L1 和 L2 都无法区分甲、乙","C. L1 对两者惩罚相同，L2 更偏好乙","D. L1 更偏好乙，L2 更偏好甲"],"correct":2,"explanation":"两组的绝对值之和都是 4。平方和分别是 16 和 8，L2 对乙的惩罚更小。L1 倾向于稀疏，但在这两个候选解之间恰好打平。","topic":"机器学习训练与泛化"},
    {"id":"mlt-medium-06","type":"选择","difficulty":"medium","question":"【中等卷 06】单个样本经过 h = ReLU(z)，再得到预测值 v·h + b。已知 z = −2，预测值为 3，标签为 1。只计算半平方损失，哪些量的损失梯度非零？","options":["A. 只有输出偏置 b","B. 只有输出权重 v","C. 输出权重 v 和偏置 b","D. z、v 和 b 都有非零梯度"],"correct":0,"explanation":"h = 0，输出误差为 3 − 1 = 2。因此对 b 的梯度为 2，对 v 的梯度为 2 × 0 = 0。z 在 ReLU 的负半轴，传回 z 的梯度也为 0。","topic":"机器学习训练与泛化"},
    {"id":"mlt-medium-07","type":"选择","difficulty":"medium","question":"【中等卷 07】分类器的权重已冻结。研究者在测试集上试了 20 个分类阈值，只报告其中最高的准确率。这个结果该怎样理解？","options":["A. 权重没变，仍是独立测试结果","B. 只要阈值不参与反向传播，结果就可靠","C. 在同一测试集上再测一次就能消除偏差","D. 测试集参与了阈值选择，结果可能偏乐观"],"correct":3,"explanation":"阈值会改变最终分类结果。用测试分数挑阈值，就用测试集做了选择。应在验证集上选好阈值，最后用未参与选择的数据评估。","topic":"机器学习训练与泛化"},
    {"id":"mlt-medium-08","type":"选择","difficulty":"medium","question":"【中等卷 08】固定同一个输入，反复抽取训练集并训练模型。加入正则化后，预测的平均值离真实回归函数更远，但各次预测更集中。能推出什么？","options":["A. 偏差平方减小，方差增大","B. 偏差平方增大，方差减小","C. 偏差平方和方差都减小","D. 期望测试均方误差一定下降"],"correct":1,"explanation":"平均预测偏离真值更多，偏差平方就更大。不同训练集产生的预测更集中，方差就更小。还要比较两者变化的幅度，才能判断总误差是否下降。","topic":"机器学习训练与泛化"},
    {"id":"mlt-medium-09","type":"选择","difficulty":"medium","question":"【中等卷 09】原目标是 100 个样本的平均损失加 λ 倍的正则项。现在把平均损失改为损失之和。怎样调整 λ，才能使新目标恰好等于原目标的 100 倍？","options":["A. 改为 100λ","B. 改为 λ / 100","C. 改为 10λ","D. 保持 λ 不变"],"correct":0,"explanation":"求和使数据项放大 100 倍。正则项也必须一起放大 100 倍，才能保持两者的相对权重。最优解不变，但若沿用原学习率，更新步长可能会变。","topic":"机器学习训练与泛化"},
    {"id":"mlt-medium-10","type":"选择","difficulty":"medium","question":"【中等卷 10】前 5 轮的验证 MSE 依次是 0.60、0.42、0.38、0.40、0.39。每轮结束时检查一次，连续 2 轮没有严格刷新历史最低值就停止，并恢复最佳权重。应何时停止、恢复哪一轮？","options":["A. 第 4 轮停，恢复第 3 轮","B. 第 5 轮停，恢复第 5 轮","C. 第 5 轮停，恢复第 3 轮","D. 第 5 轮比第 4 轮好，继续训练"],"correct":2,"explanation":"第 3 轮的 0.38 是历史最低值。第 4、5 轮均未刷新纪录。第 5 轮虽比第 4 轮好，仍未超过历史最佳，故用完两轮耐心值。","topic":"机器学习训练与泛化"},
    {"id":"mlt-medium-11","type":"填空","difficulty":"medium","question":"【中等卷 11】将 250 个样本等分后做 5 折交叉验证。每折对 2 个候选配置各训练 3 轮，批大小为 32，保留最后不足一批的样本。整个过程共更新参数多少次？ 每批更新一次，不计选定配置后的重新训练。","answer":"210 次","explanation":"每折用 250 × 4/5 = 200 个训练样本。每轮 6 个完整批次加 1 个小批次，共 7 次更新。总计 7 × 3 × 2 × 5 = 210 次。","topic":"机器学习训练与泛化"},
    {"id":"mlt-medium-12","type":"填空","difficulty":"medium","question":"【中等卷 12】线性模型预测值为 wx + b。两个样本 (x, y) 分别为 (1, 2) 和 (3, 5)。初始 w = 1、b = 0，以 0.2 为学习率做一次全批量梯度下降。更新后的 w 是多少？ 目标为两个样本的半平方损失的平均值，w 和 b 同步更新。","answer":"1.7","explanation":"两个预测误差是 −1 和 −2。w 的梯度为 [(−1) × 1 + (−2) × 3] / 2 = −3.5。新 w = 1 − 0.2 × (−3.5) = 1.7。","topic":"机器学习训练与泛化"},
    {"id":"mlt-medium-13","type":"填空","difficulty":"medium","question":"【中等卷 13】两个样本的标签依次为 0 和 1，预测为 1 的概率依次为 0.2 和 0.45。若平均二分类交叉熵写成 −ln q，q 等于多少？","answer":"0.6","explanation":"真实类别的概率依次是 0.8 和 0.45。两个负对数取平均，等价于对几何平均数取负对数。q = √(0.8 × 0.45) = 0.6。","topic":"机器学习训练与泛化"},
    {"id":"mlt-medium-14","type":"填空","difficulty":"medium","question":"【中等卷 14】在固定输入处，真实回归函数值为 5，重复训练得到的预测均值为 4，预测方差为 0.6，独立零均值噪声的方差为 0.2。期望测试均方误差是多少？","answer":"1.8","explanation":"偏差是 4 − 5 = −1，要先平方。期望均方误差 = (−1)² + 0.6 + 0.2 = 1.8。","topic":"机器学习训练与泛化"},
    {"id":"mlt-medium-15","type":"填空","difficulty":"medium","question":"【中等卷 15】当前权重 w = 4，数据损失对它的梯度为 −3。加入惩罚 (λ/2)w²，取 λ = 0.5。用学习率 0.1 做一次普通梯度下降，新权重是多少？","answer":"4.1","explanation":"正则项的梯度为 λw = 0.5 × 4 = 2，总梯度为 −3 + 2 = −1。更新后 w = 4 − 0.1 × (−1) = 4.1。若不加惩罚，权重会增至 4.3。L2 抑制了这一步的增长，却没有让权重小于原值。","topic":"机器学习训练与泛化"},
    {"id":"mlt-medium-16","type":"填空","difficulty":"medium","question":"【中等卷 16】甲、乙的平均训练损失分别为 0.2、0.5，权重的绝对值之和分别为 5、2。采用 L1 正则化时，λ 取多少能使两个总目标值相等？","answer":"0.1","explanation":"令 0.2 + 5λ = 0.5 + 2λ，解得 λ = 0.1。此时两个目标值均为 0.7。","topic":"机器学习训练与泛化"},
    {"id":"mlt-medium-17","type":"填空","difficulty":"medium","question":"【中等卷 17】共享变量 u 通过两条路径影响损失。设 a = u²，b = 3u，L = (a − b)² / 2。当 u = 2 时，dL/du 等于多少？","answer":"-2","explanation":"a − b = −2。路径 a 的贡献为 (−2) × 4 = −8，路径 b 的贡献为 2 × 3 = 6。相加得到 −2。","topic":"机器学习训练与泛化"},
    {"id":"mlt-medium-18","type":"填空","difficulty":"medium","question":"【中等卷 18】全连接网络原结构为 4 → 3 → 2。现在把隐藏层从 3 个单元加宽到 5 个，每个隐藏和输出单元均有偏置。可训练参数增加了多少个？","answer":"14 个","explanation":"每多一个隐藏单元就多 4 个输入权重、1 个偏置和 2 个通向输出层的权重。增加 2 × (4 + 1 + 2) = 14 个。输出层偏置数不变。","topic":"机器学习训练与泛化"},
    {"id":"mlt-medium-19","type":"填空","difficulty":"medium","question":"【中等卷 19】单个样本 x = 2，标签 y = 1。隐藏层 h = ReLU(wx − 1)，输出为 3h。若 w = 1，损失为预测误差平方的一半，损失对 w 的导数是多少？","answer":"12","explanation":"隐藏层输入为 1，ReLU 导数为 1，预测为 3。沿路径反传得到 (3 − 1) × 3 × 1 × 2 = 12。\n\n**代入法复核**　在 w = 1 附近，2w − 1 为正，损失可写成 (6w − 4)² / 2。求导得到 6(6w − 4)，代入 w = 1 得 12。只算出 2 时，检查是否遗漏了内层导数 6。","topic":"机器学习训练与泛化"},
    {"id":"mlt-medium-20","type":"填空","difficulty":"medium","question":"【中等卷 20】用中心差分检查反向传播。已知步长 ε = 0.01，J(w + ε) = 1.9601，J(w − ε) = 2.0401。数值梯度约为多少？","answer":"-4","explanation":"两次取值的位置相距 2ε。数值梯度为 (1.9601 − 2.0401) / 0.02 = −4。正方向的损失更小，所以导数为负。","topic":"机器学习训练与泛化"},
    {"id":"mlt-medium-21","type":"简答","difficulty":"medium","question":"【中等卷 21】λ 依次为 0、0.1、10 时，训练 MSE 为 0.03、0.11、0.41，验证 MSE 为 0.38、0.18、0.42。同学说“差距越小越好，所以选最大的 λ”。你同意吗？请选择一个 λ，解释从中等惩罚到强惩罚的变化，并说明如何做最终评价。","answer":"选 λ = 0.1，它的验证 MSE 为 0.18，三者最低。小差距也可能来自两边都差。λ = 10 时两侧误差都升高，提示约束过强、可能欠拟合。适度约束可减少拟合噪声带来的波动，过强约束则可能让模型连真实规律也学不好。固定方案后，在未参与选择的独立测试集上报告 MSE。","explanation":"验证误差应比较绝对水平。λ = 10 时，差距仅为 0.01，但验证误差比 λ = 0.1 时高出 0.24。","topic":"机器学习训练与泛化"},
    {"id":"mlt-medium-22","type":"简答","difficulty":"medium","question":"【中等卷 22】模型要预测新小区的房价。研究者用所有房屋计算标准化参数，再按房屋随机划分数据，最后根据测试分数从 8 种模型里挑出最好的一种。找出三处问题，分别给出改法。为什么按小区划分后，分数可能变差却更可信？","answer":"先划分数据，只用训练集估计标准化参数，再应用到其他集合。同一小区的房屋可能相似，应按小区分组，避免同一小区跨集合。用验证集选模型。原测试集已参与选择，需要另留未使用过的小区做独立测试。分组后无法借用熟悉小区的信息，评估更贴近预测新小区的实际任务。","explanation":"即使 8 个模型都已冻结，只要最终部署哪一个取决于测试成绩，这批数据就承担了验证的职责。挑出的最低误差可能含有偶然的好运。","topic":"机器学习训练与泛化"},
    {"id":"mlt-medium-23","type":"简答","difficulty":"medium","question":"【中等卷 23】一个两层网络完成反向传播后，权重没有变化。有人建议先更新输出层权重，再用新权重和旧前向结果计算隐藏层梯度。权重没有变化正常吗？这个建议有什么问题？写出一次正确的训练顺序。 假设目标是用普通梯度下降做一次同步更新。","answer":"反向传播负责计算梯度，尚未执行优化器更新时权重不变是正常的。隐藏层误差信号依赖输出层权重，提前改动会改变传回的梯度。混用新旧状态，通常得不到原参数点的完整梯度。清除旧梯度，用同一组参数前向计算损失、反传求全部梯度，再统一更新；下一步重新前向。","explanation":"例如 h = ReLU(wx − 1)，预测为 vh。取 x = 2、y = 1、w = 1、v = 3，使用半平方损失。对 w 的正确梯度为 2 × 3 × 1 × 2 = 12。若先把 v 更新为 2.95，仍沿用旧的输出误差 2，就会算成 11.8。","topic":"机器学习训练与泛化"}
];
