# 一、完整训练流水线

```
约170亿张Instagram公开网络图片
        ↓
DINOv2提取图像嵌入
        ↓
层次化k-means＋平衡采样
        ↓
检索式数据整理＋公开视觉数据集
        ↓
LVD-1689M核心训练数据配方
        ↓
ViT-7B低分辨率自监督预训练，1M步
DINO＋iBOT＋Distributed KoLeo
        ↓
Gram Anchoring局部特征修复
早期200k教师，高分辨率Gram特征
        ↓
混合分辨率适配，额外10k步
        ↓
得到DINOv3 ViT-7B基础模型
        ↓
可选：蒸馏到ViT-S/B/L/H+和ConvNeXt
        ↓
可选：文本对齐
```

# 二、训练数据从哪里来？

## 2.1 原始数据池：约170亿张网络图片

原始数据来自Instagram公开帖子，规模约：$N_{\mathrm{raw}}\approx17\text{B}$

即约170亿张图片。论文说明这些图片已经经过平台级内容审核，用于减少有害内容，但没有披露进一步的：

- 图像最小分辨率；
- 长宽比过滤范围；
- 重复图片检测方法；
- OCR、NSFW、截图或水印过滤阈值；
- 人脸与隐私过滤细节。

因此，能确定的是平台级审核和后续视觉特征整理，不能从论文中还原完整底层清洗规则。

## 2.2 第一部分：层次化聚类和平衡采样

首先使用DINOv2为170亿张图片提取视觉嵌入：

$$
e_i=f_{\mathrm{DINOv2}}(x_i)
$$
然后在嵌入空间中构建五层层次化`k-means`，聚类数量从细到粗为：

$$
200\text{M} \rightarrow8\text{M} \rightarrow800\text{k} \rightarrow100\text{k} \rightarrow25\text{k}
$$
可以理解为：

```
2亿个细粒度视觉模式
       ↓
800万个细粒度概念
       ↓
80万个中粒度概念
       ↓
10万个较粗概念
       ↓
2.5万个大类视觉概念
```

最细层平均约有：

$$
\frac{17\text{B}}{200\text{M}}\approx85
$$
张图片一个簇。层次结构既能区分非常细的外观模式，也能在粗粒度概念上进行平衡。

完成聚类后，使用Vo et al.提出的平衡采样算法，降低超大簇和网络高频内容的权重，提高小簇、罕见视觉概念和长尾内容的采样概率。最终得到约：

$1.689\text{B}=16.89\text{亿张图片}$

论文将其称为LVD-1689M。

## 2.3 第二部分：基于种子数据的检索整理

论文还使用类似DINOv2的检索式整理方法：

1. 选择高质量种子数据集；
2. 在视觉嵌入空间中表示种子图片；
3. 从170亿原始图片中检索相似图片；
4. 构建更贴近常见下游视觉任务的数据部分。

概念上相当于：

$\mathcal D_{\mathrm{retrieval}} = \left\{ x: \max_{s\in\mathcal D_{\mathrm{seed}}} \operatorname{sim}(f(x),f(s)) \text{较高} \right\}$

聚类整理主要追求开放世界覆盖，检索整理主要追求下游有用性。论文没有列出全部种子数据集名称、每个种子检索多少图片以及相似度阈值。

## 2.4 第三部分：公开视觉数据集

训练数据还包括：

- ImageNet-1k；
- ImageNet-22k；
- Mapillary Street-level Sequences。

它们分别提供较干净的物体中心图片、细粒度语义概念和街景空间结构。DINOv3仍然进行自监督训练，因此主要使用这些数据集中的图片，并不依靠其类别标签计算预训练损失。

## 2.5 三部分如何混合？

每次训练迭代随机选择两种batch之一：

- 10%迭代：整个batch只来自ImageNet-1k；
- 90%迭代：batch混合除ImageNet-1k以外的其他数据部分。

即：

$P(\text{ImageNet-1k同质batch})=0.1 $$$$ P(\text{其他数据异质batch})=0.9$

使用ImageNet同质batch，可以防止小规模高质量数据在巨型网络数据池中被完全稀释。

论文没有公开90%异质batch内部各数据源的精确比例，也没有明确列出检索部分和公开数据部分分别包含多少张去重图片。因此，“1.689B”可以确定是核心整理集规模，但无法根据论文把三个部分简单相加得到更精确的总图像数。

# 三、主模型ViT-7B结构

DINOv3主模型被称为ViT-7B，实际参数量约为：

$6.716\text{B}$

核心结构如下：

| 参数                  | DINOv3 ViT-7B  |
| --------------------- | -------------- |
| Transformer Block数量 | 40             |
| Patch大小             | \(16\times16\) |
| 嵌入维度              | 4096           |
| Attention Heads       | 32             |
| 每个Head维度          | 128            |
| FFN类型               | SwiGLU         |
| FFN隐藏维度           | 8192           |
| Register Tokens       | 4              |
| 位置编码              | RoPE           |
| 参数量                | 6.7B           |
| 256分辨率计算量       | 3550 GFLOPs    |
| 512分辨率计算量       | 14515 GFLOPs   |

因为：

$32\times128=4096$

所以32个注意力头拼接后正好恢复4096维主干表示。

## 3.1 输入token组成

对于一张 \(256\times256\) 全局裁剪，patch大小为16：

$\frac{256}{16}\times\frac{256}{16} =16\times16 =256\text{个patch token}$

再加上：

- 1个CLS token；
- 4个register token。

实际序列约为261个token。

对于一张 \(112\times112\) 局部裁剪：

$\frac{112}{16}\times\frac{112}{16} =7\times7 =49\text{个patch token}$

再加1个CLS和4个register，实际约54个token。

## 3.2 RoPE与RoPE-box jittering

DINOv3不再使用普通可学习绝对位置编码，而使用RoPE。每个patch坐标首先映射到：

$[-1,1]\times[-1,1]$

训练时随机选择：

$s\in[0.5,2]$

再把坐标范围改成：

$[-s,s]\times[-s,s]$

这种RoPE-box jittering相当于随机改变模型对空间尺度的解释，增强对不同分辨率、图像尺度和长宽比的适应能力。

## 3.3 DINO与iBOT预测头

DINOv3为两个任务使用独立预测头。

| 预测头    | MLP配置       | 原型数量 |
| --------- | ------------- | -------- |
| DINO Head | 8192-8192-512 | 256k     |
| iBOT Head | 8192-8192-384 | 96k      |

DINO Head作用于CLS token，负责图像级语义；iBOT Head作用于patch token，负责遮挡区域的潜在特征预测。

相比DINOv2共享部分预测头的思路，独立头允许全局任务和局部任务分别形成适合自己的特征投影。

# 四、全局裁剪和局部裁剪怎么构造？

每张原始图片生成：

- 2个全局裁剪，输出尺寸 \(256\times256\)；
- 8个局部裁剪，输出尺寸 \(112\times112\)。

概念上是：

```
一张原始图片
├─ Global crop 1：256×256
├─ Global crop 2：256×256
├─ Local crop 1：112×112
├─ Local crop 2：112×112
├─ ...
└─ Local crop 8：112×112
```

多裁剪通常是从原图独立随机选择不同区域，再resize到目标尺寸；不同裁剪允许重叠。全局裁剪覆盖较大原图区域，局部裁剪覆盖更小区域。

需要强调：论文正文和附录只明确公开了裁剪数量与输出尺寸，没有列出以下训练增强的精确值：

- Global crop占原图面积范围；
- Local crop占原图面积范围；
- RandomResizedCrop长宽比范围；
- 水平翻转概率；
- ColorJitter强度和概率；
- Gaussian Blur概率；
- Solarization概率。

这些“剩余超参数”被论文指向官方代码配置，但没有完整写入技术报告。因此不能仅根据PDF严谨给出类似“global scale=[0.32,1.0]”这样的数值。

## 4.1 教师和学生分别看什么？

| 模型             | 输入                       |
| ---------------- | -------------------------- |
| EMA Teacher      | 只看2个全局裁剪            |
| Student          | 看2个全局裁剪＋8个局部裁剪 |
| iBOT Student分支 | 部分全局裁剪的patch被遮挡  |
| iBOT Teacher分支 | 对应的完整、未遮挡全局裁剪 |

教师只处理全局裁剪，可以提供相对完整的图像语义；学生必须从局部区域或受损图片中预测教师输出。

## 4.2 每张图片产生多少patch token？

学生每张原始图片处理：

$2\times256+8\times49 =904$

个patch token。batch size为4096，因此：

$904\times4096 =3,702,784$

即论文所说的约：

$3.7\text{M patch tokens/batch}$

这里不计CLS和register等特殊token。

教师每张图片处理两个全局裁剪，即：

$2\times256=512$

个patch token，一个batch约处理：

$512\times4096 =2,097,152$

个教师patch token。

# 五、教师和学生如何初始化与更新？

训练开始时，学生使用标准随机初始化，教师通常初始化为学生的参数副本：

$\theta_t^{(0)}\leftarrow\theta_s^{(0)}$

学生使用AdamW和反向传播更新：

$\theta_s \leftarrow \theta_s-\eta\nabla_{\theta_s}L$

教师不参与反向传播，通过指数移动平均更新：

$\theta_t \leftarrow m\theta_t+(1-m)\theta_s$

DINOv3中：

$m=0.999$

因此每一步教师保留99.9%的旧参数，只吸收0.1%的当前学生参数。教师是学生历史状态的平滑集成，而不是独立梯度训练的第二个模型。

# 六、第一阶段：低分辨率自监督预训练

主训练阶段持续：$1,000,000\text{ iterations}$。总batch size为4096张原始图片，因此主阶段总共采样：$10^6\times4096 =4.096\times10^9$

即约40.96亿次原始图片样本呈现。由于存在重复采样和数据混合，这不能简单解释成精确的2.4个epoch。

学生处理10个裁剪，因此主阶段理论上约有：$4.096\text{B}\times10 =40.96\text{B}$次学生视图前向；教师处理两个全局裁剪，约有81.92亿次教师视图前向。

## 6.1 任务一：图像级DINO跨视图预测

教师看到两个全局视图：$g_1,g_2$

学生看到：$g_1,g_2,l_1,\ldots,l_8$

教师通过Sinkhorn-Knopp产生均衡的原型目标分布 \(q_t\)，学生通过Softmax产生预测 \(p_s\)。

学生局部视图分别预测两个教师全局视图：

$L_{\mathrm{local-global}} = \sum_{j=1}^{8} \left[ H(q_t(g_1),p_s(l_j)) + H(q_t(g_2),p_s(l_j)) \right]$

两个不同全局视图之间也互相预测：

$L_{\mathrm{global-global}} = H(q_t(g_1),p_s(g_2)) + H(q_t(g_2),p_s(g_1))$

因此每张图片大致包含：

$8\times2+2=18$

个跨视图DINO匹配项。不会比较同一个教师全局裁剪与学生对应的完全相同裁剪，以避免任务过于简单。

总体DINO损失：

$L_{\mathrm{DINO}} = \sum_{\substack{g\in V_t\\v\in V_s,v\neq g}} H(q_t(g),p_s(v))$

它负责学习：

- 图像级语义；
- 裁剪和尺度不变性；
- 局部部件与整体之间的关联；
- 适合分类和检索的CLS表示。

DINOv3在DINO目标中使用Sinkhorn-Knopp，而不是DINO早期版本的简单centering，使教师在一个batch中更均衡地使用视觉原型。

## 6.2 任务二：patch级iBOT遮挡预测

对于学生看到的全局裁剪，以50%的概率执行patch遮挡。如果执行遮挡，遮挡比例从：

$r\sim U(0.1,0.5)$

采样，即随机遮挡10%～50%的patch。

教师看到未遮挡全局裁剪，学生看到遮挡版本。设遮挡位置集合为 \(M\)：

$L_{\mathrm{iBOT}} = \frac1{|M|} \sum_{i\in M} H\left( q_t^i(x), p_s^i(\tilde x) \right)$

其中：

- \(q_t^i(x)\)：教师对完整图片第 \(i\) 个patch的96k原型分布；
- \(p_s^i(\tilde x)\)：学生对遮挡图片该位置的预测。

iBOT预测的是教师潜在特征分布，而不是RGB像素。它负责学习：

- 局部物体结构；
- patch上下文；
- 前景与背景关系；
- 遮挡情况下的语义推断；
- 适合分割、深度和对应关系的局部表示。

## 6.3 任务三：Distributed KoLeo

KoLeo应用于学生第一个全局裁剪的CLS token。论文使用小批量16个CLS特征计算，样本可以来自不同GPU。

设归一化特征为 \(\bar h_i\)，最近邻距离为：

$\rho_i= \min_{j\neq i} \|\bar h_i-\bar h_j\|_2$

KoLeo损失近似为：

$L_{\mathrm{DKoLeo}} = -\frac1B\sum_i\log\rho_i$

它让batch中不同图片的特征分散开，避免所有图像集中在相似方向。

## 6.4 第一阶段总损失

$\boxed{ L_{\mathrm{Pre}} = L_{\mathrm{DINO}} + L_{\mathrm{iBOT}} + 0.1L_{\mathrm{DKoLeo}} }$

其中：

- DINO权重：1；
- iBOT权重：1；
- Distributed KoLeo权重：0.1。

## 6.5 局部和全局裁剪使用独立归一化

DINOv3为局部裁剪和全局裁剪的backbone输出使用专门的LayerNorm处理。论文报告这一改动带来：

- ImageNet k-NN约 \(+0.2\)；
- ADE20K约 \(+1\) mIoU；
- NYUv2 RMSE约下降0.02。

# 七、第一阶段优化超参数

| 超参数                    | DINOv3 ViT-7B   |
| ------------------------- | --------------- |
| 优化器                    | AdamW           |
| 总batch size              | 4096张原图      |
| GPU数量                   | 256             |
| 每GPU原图数               | 约16            |
| 主训练步数                | 1M              |
| 基础学习率                | 0.0004          |
| 学习率warm-up             | 100k步          |
| warm-up后学习率           | 常数            |
| Weight Decay              | 0.04，常数      |
| Layer-wise LR Decay       | 0.98            |
| Teacher EMA               | 0.999，常数     |
| Stochastic Depth/DropPath | 0.4             |
| 主干计算精度              | bfloat16        |
| 矩阵乘法                  | FP8             |
| 分布式训练                | PyTorch FSDP    |
| 全局裁剪                  | 2个，256×256    |
| 局部裁剪                  | 8个，112×112    |
| 学生patch token/batch     | 约3.7M          |
| iBOT遮挡概率              | 0.5             |
| iBOT遮挡比例              | 0.1～0.5        |
| KoLeo局部batch            | 16              |
| RoPE box scale            | \(s\in[0.5,2]\) |

DINOv3刻意取消了DINOv2中复杂的余弦学习率、权重衰减和EMA调度。除初始warm-up外，学习率、权重衰减和EMA动量保持恒定，使训练可以根据下游表现持续延长。

论文还提到教师温度采用线性warm-up，但PDF没有给出：

- 教师温度起始值；
- 教师温度最终值；
- 学生温度；
- 温度warm-up确切长度；
- AdamW的 \(\beta_1,\beta_2\)；
- 梯度裁剪阈值。

这些被归入代码配置中的剩余超参数。

## 7.1 训练计算规模

论文表20给出的单次完整预训练计算量为：

| 项目        | 数值      |
| ----------- | --------- |
| GPU         | H100-SXM5 |
| GPU功率假设 | 700 W     |
| GPU小时     | 61,440    |
| 总电力估计  | 47 MWh    |
| 碳排放估计  | 18 tCO₂e  |

若简单按256张GPU换算：

$\frac{61440}{256}=240\text{小时}$

约等于10天连续训练，但实际墙钟时间还受集群利用率、通信和故障恢复影响。

# 八、第二阶段：为什么要进行Gram Anchoring？

训练到约200k时，patch相似度图较平滑、局部化，密集任务性能较好；继续训练到1M时：

- ImageNet分类持续提高；
- VOC、ADE20K等密集任务开始下降；
- patch越来越像CLS全局表示；
- 无关patch之间出现较高余弦相似度。

因此在主训练1M步后，增加专门的Gram修复阶段。

## 8.1 Gram Teacher怎么选择？

主要选择约200k迭代的早期EMA Teacher。论文消融表明：

- 100k教师和200k教师效果接近；
- 1M教师效果较差；
- 关键是选择局部特征尚未明显退化的早期checkpoint。

## 8.2 Gram损失

设当前学生与Gram Teacher的归一化patch特征分别为：

$X_s,X_g\in\mathbb{R}^{P\times d}$

计算patch相似度矩阵：

$G_s=X_sX_s^\top $$$$ G_g=X_gX_g^\top$

Gram Anchoring损失为：

$L_{\mathrm{Gram}} = \left\| X_sX_s^\top-X_gX_g^\top \right\|_F^2$

它不要求学生复制教师的具体特征，只要求保持patch之间的相似关系。

## 8.3 高分辨率Gram Teacher

为了产生更平滑的Gram目标，教师以学生两倍的分辨率处理图片。例如：

```
Student：256×256
Gram Teacher：512×512
```

教师得到高分辨率patch特征后，用双三次插值进行2倍下采样，使特征图尺寸与学生匹配，再计算Gram矩阵。

论文结果显示：

| 方法                 | ADE20K mIoU | NYU RMSE↓ |
| -------------------- | ----------- | --------- |
| 不使用Gram           | 50.3        | 0.307     |
| 200k教师，普通分辨率 | 53.6        | 0.285     |
| 200k教师，2倍分辨率  | 55.7        | 0.281     |

高分辨率教师带来的平滑结构非常重要。

## 8.4 Gram阶段总损失

$L_{\mathrm{Ref}} = w_D L_{\mathrm{DINO}} + L_{\mathrm{iBOT}} + w_{DK}L_{\mathrm{DKoLeo}} + w_{\mathrm{Gram}}L_{\mathrm{Gram}}$

论文明确给出：

$w_{\mathrm{Gram}}=2$

但正文和附录没有给出该阶段 \(w_D\) 与 \(w_{DK}\) 的具体值。

Gram损失只在全局裁剪上计算。Gram Teacher每10k步更新一次，更新时将当前主EMA Teacher复制为新的Gram Teacher，最多更新三次。

论文图7展示的Gram修复区间约从1M到1.05M，即大约50k步，但正文只明确写了“每10k步更新、最多三次”，没有把修复阶段总步数作为独立超参数明确列出。

# 九、第三阶段：高分辨率适配

基础训练的主分辨率只有256。为了提高512、768甚至4K输入下的特征质量，DINOv3额外进行：

$10,000\text{ iterations}$

的高分辨率适配。

沿用多裁剪框架，但每个batch从以下“全局裁剪、局部裁剪、Gram Teacher裁剪”组合中选择：

| Global | Local | Gram Teacher | 概率 |
| ------ | ----- | ------------ | ---- |
| 512    | 112   | 768          | 0.30 |
| 768    | 112   | 1152         | 0.30 |
| 768    | 168   | 1152         | 0.30 |
| 768    | 224   | 1152         | 0.05 |
| 768    | 336   | 1152         | 0.05 |

概率总和为：

$0.3+0.3+0.3+0.05+0.05=1$

这一阶段仍使用Gram Anchoring，因为论文发现单纯提高输入分辨率会再次损害局部特征。经过适配后，模型不仅能处理训练时最高768的全局裁剪，还能在4096及以上分辨率上产生稳定特征图。

# 十、主模型训练伪代码

```
student = ViT7B()
teacher = copy(student)
teacher.requires_grad_(False)

for step in range(1_000_000):
    images = sampler(batch_size=4096)

    # 每张图片产生2个全局裁剪和8个局部裁剪
    g1, g2 = global_crops(images, output_size=256)
    locals = local_crops(images, num_crops=8, output_size=112)

    # 50%概率对学生全局裁剪遮挡10%～50%的patch
    masked_g1 = random_patch_mask(g1, probability=0.5,
                                  ratio_range=(0.1, 0.5))
    masked_g2 = random_patch_mask(g2, probability=0.5,
                                  ratio_range=(0.1, 0.5))

    with torch.no_grad():
        teacher_global = teacher([g1, g2])
        teacher_targets = sinkhorn_knopp(teacher_global)

    student_output = student(
        [masked_g1, masked_g2] + locals
    )

    loss_dino = cross_view_cls_loss(
        student_output, teacher_targets
    )

    loss_ibot = masked_patch_loss(
        student_output, teacher_targets
    )

    loss_koleo = distributed_koleo(
        student_output.first_global_cls,
        local_batch_size=16
    )

    loss = (
        loss_dino
        + loss_ibot
        + 0.1 * loss_koleo
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # EMA更新教师
    teacher = 0.999 * teacher + 0.001 * student
```

1M步后加入：

```
loss_gram = frobenius_norm(
    student_patch @ student_patch.T
    - gram_teacher_patch @ gram_teacher_patch.T
) ** 2

loss = (
    w_dino * loss_dino
    + loss_ibot
    + w_koleo * loss_koleo
    + 2.0 * loss_gram
)
```

# 十一、发布的小模型是怎么得到的？

训练好ViT-7B后，论文再把它蒸馏到多个ViT和ConvNeXt模型。

## 11.1 ViT模型家族

| 模型   | 参数量 | 256分辨率GFLOPs | 512分辨率GFLOPs |
| ------ | ------ | --------------- | --------------- |
| ViT-S  | 21M    | 12              | 63              |
| ViT-S+ | 29M    | 16              | 79              |
| ViT-B  | 86M    | 47              | 216             |
| ViT-L  | 300M   | 163             | 721             |
| ViT-H+ | 840M   | 450             | 1903            |
| ViT-7B | 6716M  | 3550            | 14515           |

## 11.2 ConvNeXt模型家族

| 模型           | 参数量 |
| -------------- | ------ |
| ConvNeXt-Tiny  | 29M    |
| ConvNeXt-Small | 50M    |
| ConvNeXt-Base  | 89M    |
| ConvNeXt-Large | 198M   |

蒸馏阶段与7B自监督阶段不同：

- 教师是已经训练完成、固定不动的ViT-7B；
- 不再使用学生参数的EMA作为教师；
- 使用与第一阶段相似的DINO、iBOT和KoLeo训练目标；
- 不使用Gram Anchoring，因为固定7B教师已经提供稳定优质的patch目标；
- 蒸馏训练1M步；
- 再进行250k步余弦学习率cooldown；
- 最后进行高分辨率阶段，但不再需要Gram Anchoring。

# 十二、最简洁的阶段总结

| 阶段               | 输入分辨率                | 步数              | 教师                        | 训练目标              |
| ------------------ | ------------------------- | ----------------- | --------------------------- | --------------------- |
| 数据整理           | 原始网络图片              | —                 | DINOv2嵌入器                | 聚类平衡＋检索        |
| 主自监督预训练     | Global 256，Local 112     | 1M                | 学生EMA                     | DINO＋iBOT＋0.1 KoLeo |
| Gram修复           | Student 256，Teacher约512 | 论文图示约50k     | 早期200k模型，后续每10k更新 | 上述目标＋2×Gram      |
| 高分辨率适配       | Global 512/768            | 10k               | 7B Gram Teacher             | 混合分辨率＋Gram      |
| 小模型蒸馏         | 多分辨率                  | 1M＋250k cooldown | 固定ViT-7B                  | DINO＋iBOT＋KoLeo     |
| 小模型高分辨率适配 | 混合分辨率                | 额外阶段          | 固定ViT-7B                  | 不使用Gram            |

最核心的理解是：**DINOv3不是简单地用17亿图片训练一个7B ViT，而是先用DINOv2整理170亿原始图片，再用全局DINO任务学习图像语义、用iBOT学习局部patch、用KoLeo防止表示拥挤；训练足够久后，再用早期模型的高分辨率Gram结构修复密集特征，最后通过混合分辨率适配获得高分辨率泛化能力。**
