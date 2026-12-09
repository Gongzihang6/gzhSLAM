# Batch Norm和Layer Norm

今天我们来了解一下BatchNorm和LayerNorm在前向传播和反向传播过程中分别是怎么计算的，多卡多机训练时又是怎么计算的，两个的作用分别是什么，为什么卷积神经网络中更常用BatchNorm，而序列模型Transformer中更常用LayerNorm？

理解这两个归一化层，可以抓住一条主线：**哪些元素共享均值和方差，决定了前向如何归一化、反向如何相互影响，以及分布式训练需要同步哪些信息。** BN 通常按通道组织统计，Transformer 中的 LN 通常按单个 token 的特征向量组织统计。([docs.pytorch.org](https://docs.pytorch.org/docs/2.10/generated/torch.nn.BatchNorm2d.html))

## 1. 先看清楚：沿哪些维度计算？

设 CNN 特征形状为 \([B,C,H,W]\)，Transformer 特征形状为 \([B,T,D]\)：\(B\) 是 batch size，\(C\) 是通道数，\(H,W\) 是空间尺寸，\(T\) 是序列长度，\(D\) 是隐藏维度。

| 对比项                 | CNN 中的 BatchNorm                | Transformer 中的 LayerNorm            |
| ---------------------- | --------------------------------- | ------------------------------------- |
| 固定哪些索引           | 固定通道 \(c\)                    | 固定样本和位置 \((b,t)\)              |
| 对哪些维度求均值、方差 | \((B,H,W)\)                       | \(D\)                                 |
| 一组统计覆盖多少元素   | \(BHW\)                           | \(D\)                                 |
| 一次前向产生多少组统计 | \(C\) 组                          | \(BT\) 组                             |
| 可学习参数             | 每个通道一对 \(\gamma_c,\beta_c\) | 每个特征维度一对 \(\gamma_d,\beta_d\) |
| 统计量的共享范围       | 同通道的多个样本、多个空间位置    | 当前 token 内的所有特征               |
| 默认推理方式           | 使用训练期间积累的统计量          | 使用当前 token 的统计量               |

这里 LN 对应常用的 `LayerNorm(D)`；一般的 LN 可以通过 `normalized_shape` 指定多个归一化维度。([docs.pytorch.org](https://docs.pytorch.org/docs/2.10/generated/torch.nn.BatchNorm2d.html))

**把二维输入 \([B,D]\) 想成“每行一个样本，每列一个特征”：BN 按列统计，LN 按行统计。** CNN 的 BN 则进一步把空间位置并入每个通道的统计集合。([arxiv.org](https://arxiv.org/html/1502.03167v3))

## 2. 前向传播分别怎么计算？

### 2.1 BatchNorm：同一通道共享统计量

对输入 \(x_{b,c,h,w}\)，令 \(M=BHW\)。训练时，每个通道分别计算：
$$
 \mu_c=\frac{1}{M}\sum_{b,h,w}x_{b,c,h,w}, \qquad v_c=\frac{1}{M}\sum_{b,h,w}(x_{b,c,h,w}-\mu_c)^2 
$$
然后标准化，再进行可学习的缩放和平移：
$$
 \hat{x}_{b,c,h,w} = \frac{x_{b,c,h,w}-\mu_c}{\sqrt{v_c+\epsilon}}, \qquad y_{b,c,h,w} = \gamma_c\hat{x}_{b,c,h,w}+\beta_c 
$$
其中 \(\epsilon>0\) 用于数值稳定，\(\gamma,\beta\) 让网络学习适合任务的输出尺度与偏移。**一个样本的输出会受到同批次其他样本的影响，因为它们共同决定 \(\mu_c,v_c\)。**([arxiv.org](https://arxiv.org/html/1502.03167v3))

**推理时的计算。** 默认设置下，BN 在训练期间维护运行均值与运行方差。以 PyTorch 的更新约定为例：
$$
\mu_{\mathrm{run}} \leftarrow (1-\alpha)\mu_{\mathrm{run}}+\alpha\mu_{\mathrm{batch}}	\\
v_{\mathrm{run}} \leftarrow (1-\alpha)v_{\mathrm{run}}+\alpha v_{\mathrm{batch,unbiased}}
$$
训练前向使用分母为 \(M\) 的方差，更新运行方差时使用无偏估计，即 \(M>1\) 时的 \(\frac{M}{M-1}v_{\mathrm{batch}}\)。默认推理公式为：

\[ y_{b,c,h,w} = \gamma_c \frac{x_{b,c,h,w}-\mu_{\mathrm{run},c}} {\sqrt{v_{\mathrm{run},c}+\epsilon}} +\beta_c \]

这些运行统计量通过上述规则更新；\(\gamma,\beta\) 通过反向传播与优化器更新。([docs.pytorch.org](https://docs.pytorch.org/docs/2.10/generated/torch.nn.BatchNorm2d.html))

### 2.2 LayerNorm：每个 token 独立计算统计量

对 Transformer 输入 \(x_{b,t,d}\)，固定 \((b,t)\)，沿隐藏维度计算：

\[ \mu_{b,t}=\frac{1}{D}\sum_d x_{b,t,d}, \qquad v_{b,t}=\frac{1}{D}\sum_d(x_{b,t,d}-\mu_{b,t})^2 \]\[ \hat{x}_{b,t,d} = \frac{x_{b,t,d}-\mu_{b,t}}{\sqrt{v_{b,t}+\epsilon}}, \qquad y_{b,t,d} = \gamma_d\hat{x}_{b,t,d}+\beta_d \]

每个 token 有自己的均值和方差，而 \(\gamma_d,\beta_d\) 在所有样本、所有位置之间共享。**LN 在训练和推理时都使用当前 token 的统计量。**([docs.pytorch.org](https://docs.pytorch.org/docs/2.10/generated/torch.nn.LayerNorm.html))

## 3. 反向传播：共享统计量带来梯度耦合

下面从前向公式直接推导。先统一考虑一个含 \(M\) 个元素的归一化组：

\[ \mu=\frac1M\sum_i x_i,\quad v=\frac1M\sum_i(x_i-\mu)^2,\quad r=\sqrt{v+\epsilon},\quad \hat{x}_i=\frac{x_i-\mu}{r} \]

设损失为 \(\mathcal L\)，上游梯度为：

\[ g_i=\frac{\partial\mathcal L}{\partial y_i}, \qquad u_i=\frac{\partial\mathcal L}{\partial\hat{x}_i} =\gamma_i g_i \]

BN 中，同一组内的 \(\gamma_i\) 都是同一个通道参数；LN 中，同一组内各特征维度对应自己的 \(\gamma_i\)。这一参数布局来自两者的定义。([docs.pytorch.org](https://docs.pytorch.org/docs/2.10/generated/torch.nn.BatchNorm2d.html))

### 3.1 均值、方差也参与链式求导

一个输入 \(x_i\) 通过三条路径影响输出：直接进入标准化公式、影响组均值、影响组方差。由链式法则得到：

\[ \frac{\partial\mathcal L}{\partial v} = -\frac{1}{2r^3}\sum_j u_j(x_j-\mu), \qquad \frac{\partial\mathcal L}{\partial\mu} = -\frac1r\sum_j u_j \]\[ \frac{\partial\mathcal L}{\partial x_i} = \frac{u_i}{r} + \frac{2(x_i-\mu)}{M}\frac{\partial\mathcal L}{\partial v} + \frac1M\frac{\partial\mathcal L}{\partial\mu} \]

整理后得到两者共用的核心公式：

\[ \boxed{ \frac{\partial\mathcal L}{\partial x_i} = \frac1r \left[ u_i -\frac1M\sum_j u_j -\hat{x}_i\frac1M\sum_j u_j\hat{x}_j \right] } \]

这个公式直接揭示了：**一个元素的输入梯度会用到整个归一化组的上游梯度。** 第二项来自均值的依赖，第三项来自方差的依赖。

### 3.2 代入 BatchNorm

固定通道 \(c\)，用 \(i\) 枚举该通道全部 \((b,h,w)\) 位置。因为组内共享 \(\gamma_c\)，可以提出：

\[ \boxed{ \frac{\partial\mathcal L}{\partial x_i} = \frac{\gamma_c}{r_c} \left[ g_i-\frac1M\sum_jg_j -\hat{x}_i\frac1M\sum_jg_j\hat{x}_j \right] } \]

参数梯度为：

\[ \frac{\partial\mathcal L}{\partial\gamma_c} = \sum_{b,h,w}g_{b,c,h,w}\hat{x}_{b,c,h,w}, \qquad \frac{\partial\mathcal L}{\partial\beta_c} = \sum_{b,h,w}g_{b,c,h,w} \]

因此，**BN 的归一化运算使同通道、不同样本与空间位置的输入梯度相互耦合。**

### 3.3 代入 LayerNorm

固定一个 token \((b,t)\)，简写其上游梯度为 \(g_d\)，并定义 \(u_d=\gamma_dg_d\)：

\[ \boxed{ \frac{\partial\mathcal L}{\partial x_{b,t,d}} = \frac1{r_{b,t}} \left[ \gamma_dg_d -\frac1D\sum_k\gamma_kg_k -\hat{x}_{b,t,d}\frac1D\sum_k\gamma_kg_k\hat{x}_{b,t,k} \right] } \]

这里各维度的 \(\gamma_k\) 保留在求和内部。由于参数在样本和位置之间共享，其梯度需要沿 \((B,T)\) 累加：

\[ \frac{\partial\mathcal L}{\partial\gamma_d} = \sum_{b,t}g_{b,t,d}\hat{x}_{b,t,d}, \qquad \frac{\partial\mathcal L}{\partial\beta_d} = \sum_{b,t}g_{b,t,d} \]

因此，**LN 归一化运算引入的输入梯度耦合发生在同一个 token 的特征维度之间；参数梯度则汇总所有 token 的贡献。**

## 4. 多卡、多机训练时怎么计算？

先讨论最常见的数据并行：每张卡保存完整模型，处理不同样本。需要区分两类通信：**归一化统计相关的通信，以及模型参数梯度的通信。** DDP 负责参数梯度同步；SyncBN 额外处理跨卡归一化。([docs.pytorch.org](https://docs.pytorch.org/docs/2.10/generated/torch.nn.parallel.DistributedDataParallel.html))

### 4.1 普通 BN + DDP：使用每张卡自己的 batch

假设有 \(K\) 张卡，每卡处理 \(B_{\mathrm{local}}\) 张图片：

-   **前向：**每张卡按自己的 \(B_{\mathrm{local}}HW\) 个元素计算每个通道的均值、方差。
-   **反向：**BN 的输入梯度公式在本卡归一化组内计算。
-   **参数同步：**包括 \(\gamma,\beta\) 在内的参数梯度，通过 DDP 聚合；常规等大小 local batch、各卡 loss 取均值时，DDP 对梯度取跨卡平均。
-   **运行统计：**PyTorch DDP 默认还会广播 rank 0 的 buffers；当前前向所用的 batch 均值、方差仍由各卡输入分别计算。([docs.pytorch.org](https://docs.pytorch.org/docs/2.10/generated/torch.nn.parallel.DistributedDataParallel.html))

由此可知：例如 8 卡、每卡 2 张图片，普通 BN 每个通道的统计范围是本卡的 \(2HW\) 个元素；优化器更新则结合全部 16 张图片的梯度贡献。

### 4.2 SyncBatchNorm：跨卡共享归一化统计

**前向。** 以一个通道为例，第 \(k\) 张卡有 \(m_k\) 个元素，本地均值为 \(\mu_k\)，本地方差为 \(v_k\)。合并后的统计量可以直接推导为：

\[ M=\sum_km_k,\qquad \mu=\frac1M\sum_km_k\mu_k \]\[ \boxed{ v=\frac1M\sum_km_k\left[v_k+(\mu_k-\mu)^2\right] } \]

这个式子同时包含**卡内方差与卡间均值差异**。例如两张卡的元素分别全部为 0、全部为 10，且数量相同：两张卡的局部方差都是 0，而合并后均值为 5、方差为 25。

获得全局统计后，每张卡用同一组 \(\mu,v\) 归一化自己的输入。数学上也可以归约元素数量、元素和、平方和；工程实现会考虑数值稳定性。PyTorch 2.10 的实现收集各卡均值、逆标准差和计数，再合并统计量。([raw.githubusercontent.com](https://raw.githubusercontent.com/pytorch/pytorch/v2.10.0/torch/nn/modules/_functions.py))

**反向。** 从前面的 BN 梯度公式可知，每张卡还需要全局的两个求和量：

\[ S_1=\sum_{\text{全部卡、全部位置}}g_i, \qquad S_2=\sum_{\text{全部卡、全部位置}}g_i\hat{x}_i \]

因此，先计算本地贡献，再跨卡归约，最后计算本卡输入梯度：

\[ \boxed{ \frac{\partial\mathcal L}{\partial x_i} = \frac{\gamma}{\sqrt{v+\epsilon}} \left[g_i-\frac{S_1}{M}-\hat{x}_i\frac{S_2}{M}\right] } \]

**SyncBN 的前向和反向都涉及统计相关通信。** PyTorch 在反向中通过 AllReduce 同步计算输入梯度所需的归约量；\(\gamma,\beta\) 的参数梯度仍由 DDP 等并行机制同步。([raw.githubusercontent.com](https://raw.githubusercontent.com/pytorch/pytorch/v2.10.0/torch/nn/modules/_functions.py))

同步范围由 process group 决定，可以覆盖一台机器、多台机器，或指定的卡组。同机多卡与多机多卡使用相同的数学公式，通信开销取决于互联条件与同步组规模。([docs.pytorch.org](https://docs.pytorch.org/docs/2.10/generated/torch.nn.SyncBatchNorm.html))

### 4.3 LN + 数据并行：每个 token 在本卡完成归一化

在每个 token 的完整隐藏向量都位于本卡的情况下：

-   **前向：**本卡沿 \(D\) 计算该 token 的均值、方差。
-   **反向：**本卡沿 \(D\) 计算上述两个梯度求和项。
-   **参数同步：**共享参数 \(\gamma,\beta\) 的梯度，与其他模型参数一起进行数据并行同步。

这些行为直接来自 LN 的统计轴和 DDP 的参数梯度同步规则。([docs.pytorch.org](https://docs.pytorch.org/docs/2.10/generated/torch.nn.LayerNorm.html))

进一步考虑模型并行时，判断方法仍然是**“一个归一化组是否被切分到多张卡”**：

| LN 输入如何切分                                  | 均值、方差及输入梯度的组内归约 |
| ------------------------------------------------ | ------------------------------ |
| 按样本切分，每个 token 保留完整 \(D\)            | 本地完成                       |
| 按 token/序列位置切分，每个 token 保留完整 \(D\) | 本地完成                       |
| 同一个 token 的 \(D\) 维被切分到多卡             | 需要跨卡归约，或先恢复完整向量 |

最后一行可直接由 LN 公式推出；序列并行利用的正是第二行的性质。共享 LN 参数的梯度仍需根据参数复制方式进行聚合。([arxiv.org](https://arxiv.org/html/2205.05198v1))

另外，由前向公式也能看出：**梯度累积扩大的是一次优化器更新所汇总的数据量，普通 BN 每次前向仍使用当前 micro-batch 的统计量；SyncBN 使用当前这次前向的同步组统计量。**

## 5. 两者分别起什么作用？

### 5.1 共同作用：控制表示尺度，改善优化过程

两者都通过中心化和尺度调整，降低网络对激活整体偏移、尺度变化的敏感性，并通过可学习的 \(\gamma,\beta\) 调整输出表达。BN 的后续研究还从优化角度分析了它对损失曲面平滑性、梯度可预测性的改善；LN 的原论文则强调了对隐藏状态动态的稳定作用。([arxiv.org](https://arxiv.org/abs/1805.11604?utm_source=openai))

从公式可以看到，对于归一化组整体发生的变换：

\[ x'_i=ax_i+b,\qquad a>0 \]

当方差相对 \(\epsilon\) 足够大时：

\[ \hat{x}'_i\approx\hat{x}_i \]

也就是说，归一化后的表示对这类整体平移与缩放具有近似不变性，而各元素的相对差异仍然保留。

### 5.2 BN 的特点：按通道校准，带有 batch 统计噪声

BN 使各通道在进入后续运算前获得更稳定的尺度；同时，同一个样本与不同样本组成 batch 时，会得到略有变化的标准化结果。这种随机性可以带来正则化效果，其强度也受到 batch 构成和大小影响。BN 原论文报告了更高学习率、更快训练及正则化方面的收益。([arxiv.org](https://arxiv.org/abs/1502.03167))

### 5.3 LN 的特点：按 token 调整尺度，行为独立于 batch 构成

LN 为每个 token 单独调整隐藏向量的整体尺度，适合在序列长度、batch size 和推理批处理方式变化时保持一致的归一化规则。它与残差结构结合时，放置位置也会影响梯度传播；例如 Pre-LN 使用：

\[ h_{\ell+1} = h_\ell+F_\ell\!\left(\operatorname{LN}(h_\ell)\right) \]

相关研究表明，Pre-LN 在初始化时具有更良好的梯度行为。([arxiv.org](https://arxiv.org/abs/1607.06450))

## 6. 为什么 CNN 更常用 BN，Transformer 更常用 LN？

### 6.1 CNN 与 BN 的适配点

**第一，按通道共享统计量与卷积的参数共享方式相匹配。** 同一个卷积核在不同空间位置提取同类特征，因此对同一通道的不同位置采用统一的统计量和仿射参数很自然；这也是 BN 原论文设计卷积版归一化时的直接动机。([arxiv.org](https://arxiv.org/html/1502.03167v3))

**第二，空间位置提供了额外的统计元素。** 每个通道的统计集合大小为 \(BHW\)。例如输入为 \([32,64,56,56]\)，每个通道的统计量由 \(100352\) 个激活值计算得到，统计信息来自 batch 和空间两个方向。这个数量可直接从 BN 的归一化轴计算。

**第三，BN 在传统 CNN 训练中提供了有效的优化与正则化收益。** 在推理阶段，使用固定统计量的 BN 是逐通道仿射变换，紧接卷积时还可以把它合并进卷积权重与偏置，从而减少额外推理操作。([arxiv.org](https://arxiv.org/html/1502.03167v3))

### 6.2 Transformer 与 LN 的适配点

**第一，Transformer 的基本表示单元是 token 隐藏向量。** 每个 token 的 \(D\) 维特征共同构成其表示，LN 可以直接控制该向量进入注意力与前馈子层时的尺度，并与残差结构配合。([microsoft.com](https://www.microsoft.com/en-us/research/wp-content/uploads/2020/07/2002.04745.pdf?utm_source=openai))

**第二，归一化统计与序列长度、padding 数量及 batch 构成解耦。** 对有效 token 而言，LN 的统计量只取自自身的隐藏向量。这使长短序列混合训练、不同推理 batch size 都能沿用同一套计算规则；这是前向公式的直接结果。([docs.pytorch.org](https://docs.pytorch.org/docs/2.10/generated/torch.nn.LayerNorm.html))

**第三，自回归模型可以维持逐位置的因果计算。** 根据公式推导：若把 \([B,T,D]\) 的特征沿 \((B,T)\) 做 BN，位置 \(t\) 使用的统计量将包含后续位置的激活，训练时便会引入未来位置依赖；逐 token LN 的统计范围则限定在当前位置的隐藏向量内。这一点尤其适合因果语言模型。

**第四，小 micro-batch 和分布式训练更方便。** LN 每组统计覆盖 \(D\) 个特征，即使每卡只处理一条序列，也可以按相同方式工作；数据并行及保留完整隐藏维度的序列并行下，归一化统计和输入梯度的组内归约都可本地完成。([arxiv.org](https://arxiv.org/abs/1607.06450))

**归纳起来：BN 围绕“同一通道在多个样本、多个位置上的表现”进行归一化，契合卷积的通道与空间共享结构；LN 围绕“单个 token 内部的特征表示”进行归一化，契合序列处理、因果生成和小批量分布式训练。前向的统计范围，也正是反向梯度耦合与跨卡通信范围的来源。**