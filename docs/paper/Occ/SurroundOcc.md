# SurroundOcc: Multi-Camera 3D Occupancy Prediction for Autonomous Driving

## Abstract

三维场景理解在基于视觉的自动驾驶中起着至关重要的作用。尽管大多数现有方法专注于三维目标检测，但它们难以描述具有任意形状和无限类别的真实世界物体。为了实现对三维场景更全面的感知，本文提出了一种 SurroundOcc 方法，利用多相机图像预测三维占用情况。我们首先提取每幅图像的多尺度特征，并采用空间 2D-3D 注意力机制将其提升到三维体素空间。然后通过 3D 卷积逐步上采样体素特征，并在多个层次施加监督。为了获得密集的占用预测结果，我们设计了一个无需昂贵占用标注即可生成密集占用真值的流程。具体而言，我们分别融合动态物体和静态场景的多帧 LiDAR 扫描数据，随后采用泊松重建（Poisson Reconstruction）填充空洞，并将网格体素化以获得密集的占用标签。在 nuScenes 和 SemanticKITTI 数据集上的大量实验验证了我们方法的优越性。代码和数据集详见 <https://github.com/weiyithu/SurroundOcc>

![image-20260630114951514](https://fastly.jsdelivr.net/gh/Gongzihang6/Pictures@main/Medias/20260630114951726.png)

## 1.Introduction

理解周围场景的三维几何结构是自动驾驶系统中的基本步骤。尽管 LiDAR 能够直接获取此类几何信息，但其存在传感器成本高以及扫描点稀疏的问题，限制了其进一步应用。近年来，以视觉为中心的自动驾驶技术因其前景广阔而受到广泛关注。采用多摄像头视角作为输入的方法，在包括深度估计 [18, 57]、3D 目标检测 [29, 28, 35, 33, 21] 和语义地图构建 [65, 20, 1] 在内的多种 3D 感知任务中已展现出具有竞争力的性能。

尽管多相机 3D 目标检测在基于视觉的 3D 感知中扮演着重要角色 [29, 28, 33, 21]，但其容易受到长尾问题的影响，难以识别现实世界中所有类别的物体。作为 3D 检测的补充，重建周围 3D 场景能更有效地支持下游感知任务。近期工作 [18, 57] 通过融合多视角信息来预测周围深度图。然而，深度图仅预测每条光路中的最近占据点，无法恢复 3D 场景中被遮挡的部分。与基于深度的方法不同，另一趋势 [8, 22] 是直接预测场景的 3D 占据情况。该方法通过为 3D 空间中的每个体素分配占据概率来描述 3D 场景。我们主张将 3D 占据作为多相机场景重建的良好 3D 表示形式，其天然保证了多相机几何一致性，并能够恢复被遮挡区域。此外，它还易于拓展至其他 3D 下游任务，如 3D 语义分割 [68, 72, 16]。作为开创性工作之一，MonoScene [8] 利用单目图像推断密集的 3D 体素化语义场景。然而，仅通过跨相机后处理简单融合多相机结果会导致性能低下 [29]。TPVFormer [22] 使用稀疏 LiDAR 点作为监督信号，导致占据预测结果稀疏。

为解决此问题，我们提出了一 SurroundOcc 方法，旨在通过多相机图像输入预测密集且准确的 3D 占据情况。我们首先使用 2D 主干网络从每张图像中提取多尺度特征图。随后，通过 2D-3D 空间注意力机制将多相机图像信息提升至 3D 体素特征空间，而非 BEV 特征。接着，采用 3D 卷积网络逐步上采样低分辨率的体素特征，并将其与高分辨率特征融合，以获得细粒度的 3D 表示。在每一层级，我们使用衰减加权损失对网络进行监督。为了获得密集预测结果，需要密集的占据标签。然而，主流多相机数据集 nuScenes [7] 仅提供稀疏的 LiDAR 点云。为避免昂贵的占据标注，我们设计了一种仅利用现有 3D 检测与 3D 语义分割标签即可生成密集占据真值的流水线。具体而言，我们首先分别融合动态物体与静态场景的多帧点云。然后，利用 Poisson Reconstruction [24] 算法进一步填补空洞。最后，通过最近邻（NN）插值与体素化处理获得密集的 3D 占据标签。

在密集占据真值的指导下，我们训练模型，并在 nuScenes [7] 数据集上将其与其它最先进方法进行比较。定量结果与可视化分析均证明了我们方法的有效性。此外，我们还在 SemanticKITTI 数据集 [2] 上进一步开展实验。尽管我们的方法并非为单目场景设计，但在单目 3D 语义场景补全基准测试中仍达到了最先进水平。

## 2.Related Work

基于体素的场景表示：如何有效表示三维场景是自动驾驶感知的核心问题。基于体素的场景表示将三维空间离散化为体素，并通过向量特征描述每个体素。该表示方法已推动了众多在激光雷达分割 [32, 51, 12, 61, 60] 与三维场景补全 [8, 45, 10, 26, 58, ?, ?] 任务上的方法取得成功。针对三维占用预测任务，我们也倡导使用体素表示，因其更适合建模三维场景的占用场。MonoScene [8] 是首个仅利用 RGB 输入重建室外场景的工作。TPVFormer [22] 进一步将其推广至多相机三维语义占用预测。然而，由于缺乏密集监督，其预测结果较为稀疏。相比之下，我们设计了一套流水线以生成用于训练的密集占用真值，从而使我们的占用预测结果更加密集。

3D 场景重建：3D 重建 [41, 48, 47, 40, 70, 17, 5, 37, 49, 6] 是计算机视觉中一个传统但重要的课题。一种方法是通过深度估计，即为图像中的每个像素预测一个深度值。早期的方法需要完整的深度标注来监督深度估计模型 [15, 25, 66]，而后续研究则聚焦于自监督深度估计，因其无需大量人工标注 [70, 17, 5, 67, 62, 56, 69, 43, 9]。最近，SurroundDepth [57] 进一步引入了周围视图之间的交互，以捕捉更多的空间相关性。与深度估计不同，3D 场景重建方法 [23, 37, 49, 6, 8] 直接重建场景的全面且精确的 3D 几何结构。SurfaceNet [23] 利用 3D 卷积网络，从两幅图像的 RGB 颜色重建 3D 表面占据情况。Atlas [37] 进一步将其扩展至多视角设置，并利用学习到的特征预测占据情况。NeuralRecon [49] 和 TransformerFusion [6] 以在线方式融合来自不同视角的学习图像特征，实现更准确的 3D 重建。然而，大多数这些 3D 场景重建方法专为室内场景设计，与室外环境中多摄像头设置存在差异。

基于视觉的 3D 感知：由于缺乏直接的几何输入，基于视觉的 3D 环视感知方法需依赖语义线索推断 3D 场景几何结构。基于深度的方法显式地预测图像输入的深度图，以提取场景的 3D 几何信息，再进行感知 [54, 36, 44, 39, 28, 35, 30, 42, 21, 65]。**广泛采用的流程是预测类别化的深度分布，并利用其将语义特征投影至 3D 空间 [42]。其他方法则隐式学习 3D 特征，不生成显式的深度图 [53, 29, 55, 34, 52, 63]。例如，BEVFormer [29] 通过交叉注意力从 2D 图像特征逐步优化 BEV 网格特征。** 尽管大多数现有工作采用 BEV 表示来描述场景，我们提出采用体素占据表示重建 3D 场景，该表示能够提供更为精细且全面的场景建模。

## 3.Approach

### 3.1Problem Formulation

在本工作中，我们旨在利用多摄像头图像 $I = \{I^1, I^2, \cdots I^N\}$ 预测周围场景的 3D 占据情况。形式上，3D 占据预测表示为：

$$
 V = G(I^1, I^2, \cdots I^N)
$$

其中 $G$ 为神经网络，$V \in \mathbb{R}^{H \times W \times Z}$ 为 3D 占据张量。$V$ 的取值范围在 0 到 1 之间，表示网格的占据概率。将 $V$ 提升为一个 $(L, H, W, Z)$ 的张量，可得到 3D 语义占据结果，其中 $L$ 为类别数，类别 0 表示非占据网格。

3D 占据是多相机 3D 场景重建的良好表示。首先，由于 3D 占据是在 3D 空间中预测的，理论上它满足多相机一致性。其次，网络可以根据周围语义信息预测被遮挡区域，而这是深度估计中无法实现的。第三，3D 占据易于扩展到其他下游任务，例如 3D 语义分割和场景流估计。

### 3.2Overview

图2展示了我们方法的流程。给定一组周围多视角相机图像，我们首先使用骨干网络（例如ResNet-101 [19]）提取$N$个相机和$M$个层级的多尺度特征$X = \{\{X_i^j\}_{i=1}^N\}_{j=1}^M$。在每个层级上，我们使用Transformer通过空间交叉注意力融合多相机特征。2D-3D空间注意力层的输出是3D体素特征而非BEV特征。然后利用3D卷积网络对多尺度体素特征进行上采样并融合。每个层级的占据预测都由生成的密集占据真值进行监督，并采用衰减的损失权重。

![image-20260630110849159](https://fastly.jsdelivr.net/gh/Gongzihang6/Pictures@main/Medias/20260630110849323.png)

### 3.3 2D-3D Spatial Attention

许多3D场景重建方法[8, 37]通过将2D特征根据已知的位姿反投影回3D体素空间，从而将多视角2D特征融合到3D空间中。网格特征通过简单平均该网格内所有2D特征计算得到。然而，这类方法假设不同视角对3D体素的贡献是相等的， 但这并不总是成立，尤其是在某些视角被遮挡或模糊时。

![image-20260630115146606](https://fastly.jsdelivr.net/gh/Gongzihang6/Pictures@main/Medias/20260630115146756.png)

为了解决这一问题，我们利用跨视图注意力机制来融合多相机特征。我们将3D参考点投影到2D视图，并使用可变形注意力（deformable attention）[71, 29]对点进行查询并聚合信息。如图3所示，与传统的2D BEV查询不同，我们构建了3D体素查询以进一步保留3D空间信息。具体而言，3D体素查询定义为 $Q \in \mathbb{R}^{C \times H \times W \times Z}$。对于每个查询，我们根据给定的内参和外参将其对应的3D点投影到2D视图中。我们仅使用那些被3D参考点投射到的视图，然后在这些投影的2D位置周围采样2D特征。跨视图注意力层的输出 $F \in \mathbb{R}^{C \times H \times W \times Z}$ 是根据可变形注意力机制对采样特征进行加权求和的结果：

$$
\mathrm{DeformAttn}(q, p, x) = \sum_{i=1}^{N_{\mathrm{head}}} \mathcal{W}_i \sum_{j=1}^{N_{\mathrm{key}}} \mathcal{A}_{ij} \cdot \mathcal{W}'_i x(p + \Delta p_{ij}) \\
F^p = \frac{1}{|\mathcal{V}_{\mathrm{hit}}|} \sum_{i \in \mathcal{V}_{\mathrm{hit}}} \mathrm{DeformAttn}(Q^p, \mathcal{P}(q^p, i), X_i)
$$

其中 $F^p$ 和 $Q^p$ 表示输出特征和 3D 体积查询的第 $p$ 个元素。$q^p$ 是查询对应的 3D 位置，$\mathcal{P}$ 是 3D 到 2D 的投影函数。$\mathcal{V}_{\text{hit}}$ 表示 3D 查询点的命中视图。$\mathcal{W}_i$ 和 $\mathcal{W}'_i$ 是可学习权重，$\mathcal{A}_{ij} \in [0, 1]$ 是通过查询（query）与键（key）的点积计算得到的注意力权重。$x(p + \Delta p_{ij})$ 是位置 $p + \Delta p_{ij}$ 处的 2D 特征。 我们没有采用计算代价高昂的3D自注意力机制，而是使用3D卷积来实现相邻3D体素之间的特征交互。

### 3.4Multi-scale Occupancy Prediction

我们进一步将2D-3D空间注意力扩展为多尺度形式。不同于3D检测任务，3D场景重建需要更多的低层特征以帮助网络学习细粒度细节。为解决这一问题，我们设计了一种2D-3D U-Net架构。具体而言，给定多尺度2D特征 $\{X_i^j\}_{i=1}^N\}_{j=1}^M$，我们采用不同数量的2D-3D空间注意力层来提取多尺度3D体素特征 $\{F_j \in \mathbb{R}^{C_j \times H_j \times W_j \times Z_j}\}_{j=1}^M$。然后，我们使用3D反卷积层对第 $j-1$ 层的3D体素特征 $Y_{j-1}$ 进行上采样，并将其与 $F_j$ 融合：

$$
Y_j = F_j + \text{Deconv}(Y_{j-1})
$$

对于每个层级，网络输出具有不同分辨率的占据预测结果 $V_j \in \mathbb{R}^{C_j \times H_j \times W_j \times Z_j}$。为了获得强健的高层和低层 3D 特征，网络在每一尺度上均进行监督。具体而言，我们采用文献 [8] 中引入的交叉熵损失和场景类别亲和性损失作为监督信号。对于 3D 语义占据预测，我们使用多类交叉熵损失；而对于 3D 场景重建，则将其改为二类形式。由于高分辨率预测更为重要，我们对第 $j$ 个层级的监督采用衰减的损失权重 $\alpha_j = \frac{1}{2^j}$。

## 4.Dense Occupancy Ground Truth

在我们的实验中，我们发现仅由稀疏LiDAR点监督的网络无法预测足够稠密的占用情况。因此，生成稠密的占用标签是必要的。然而，正如SemanticKITTI [2] 中所提到的，标注具有数百万个体素的3D场景的稠密占用需要复杂的流程和大量的人工努力。为此，我们设计了一条生成稠密占用真值的流水线，该方法利用现有的3D检测和3D语义分割标签，无需额外的人工标注，如图4所示。一种直观的方法是将多帧LiDAR点序列直接变换到统一坐标系下，然后将拼接后的稠密点云体素化为体素网格。然而，这种简单直接的方法仅适用于完全静态的场景，并忽略了运动物体。此外，多帧点云本身并不足够稠密，仍然存在许多空洞，这将导致错误的占用标签。为了解决这些问题，我们提出分别对动态物体和静态场景的多帧LiDAR点进行拼接。此外，我们采用Poisson重建 [24] 来填充空洞，并将得到的网格体素化以获得稠密的体积极占用。由于LiDAR扫描的是表面点，我们的方法也生成表面占用。

### 4.1 Multi-frame Point Cloud Sitiching

我们提出了一种双分支流程，分别对静态场景和动态物体进行拼接，并在体素化之前将它们融合为一个完整的场景。具体而言，对于每一帧，我们首先根据3D边界框标签从LiDAR点云中裁剪出运动物体，从而获得静态场景和运动物体的3D点云。遍历场景中的所有帧后，我们分别将收集到的静态场景片段和运动物体片段整合成集合。为了融合多帧片段，我们随后通过已知的标定矩阵和自车姿态将它们的坐标变换至世界坐标系下。我们将转换后的静态场景片段和动态物体片段分别表示为 $P_{ss} = \{P_{ss}^1, P_{ss}^2, \cdot\cdot\cdot P_{ss}^n\}$ 和 $P_{os} = \{P_{os}^1, P_{os}^2, \cdot\cdot\cdot P_{os}^m\}$ ，其中 $n$ 和 $m$ 分别是序列中的帧数和物体数量 。<span style="color:#d59bf6;">需要注意的是，可以通过边界框索引来识别不同帧中的同一物体 。</span>因此，我们可以将整个静态场景表示为 $P_s = [P_{ss}^1, P_{ss}^2, \cdot\cdot\cdot P_{ss}^n]$，而将物体表示为 $P_o = [P_{os}^1, P_{os}^2, \cdot\cdot\cdot P_{os}^m]$，其中 $[\cdot]$ 是拼接（concatenation）操作符 。最后，根据物体的位置和当前帧的自车位姿（ego-pose），可以通过合并静态场景和物体来获得当前帧的 3D 点云：$P = [T_s(P_s), T_o(P_o)]$，其中 $T_s$ 和 $T_o$ 分别是静态场景和动态物体从世界坐标系到当前帧坐标系的变换矩阵 。通过这种方式，当前帧的占据标签利用了序列中所有帧的 LiDAR 点云数据 。

### 4.2 Densifying with Poisson Reconstruction

虽然点云$P$的密度远大于单帧LiDAR，但仍存在许多间隙，且点分布不均匀，这是由于LiDAR束的数量有限所致。为解决这一问题，我们首先根据局部邻域内的空间分布计算法向量，然后通过泊松曲面重建（Poisson Surface Reconstruction）[24]将$P$重构为三角网格$M$，其输入为带有法向量的点云，输出为三角网格（见图4）。所获得的网格$M = \{V, E\}$通过均匀分布的顶点$V$填补了点云中的空洞，从而可进一步将网格转换为稠密体素$V_d$。

![image-20260630162810833](https://fastly.jsdelivr.net/gh/Gongzihang6/Pictures@main/Medias/20260630162811453.png)

### 4.3 Semantic Labeling with NN Algorithm

在获得稠密体素 $V_d$ 的占据状态后，我们的目标是为每个体素分配语义标签，因为位置重建只能应用于三维空间，而不能直接用于语义空间。为此，我们提出利用最近邻（Nearest Neighbors, NN）算法为每个体素搜索最近的语义标签。具体而言，我们首先将带有语义信息的点云 $P$ 体素化为体素 $V_s$，由于受限于LiDAR射线的数量，$V_s$ 比 $V_d$ 更稀疏。然后，对于 $V_d$ 中的每一个被占据的体素，我们使用NN算法在 $V_s$ 中搜索最近的体素，并将其语义标签赋予该体素。需要注意的是，此过程可通过GPU上的并行计算进行加速。因此，$V_d$ 中所有被占据的体素均可从 $V_s$ 中获取其语义标签。

图5展示了单帧LiDAR点云、稀疏占用标签与密集占用标签之间的详细可视化对比。我们观察到，我们的密集体素能够提供更加真实、语义边界更清晰的占用标签。

我们认为，将稀疏语义标签传播到密集标签并非易事，因为这是一个病态问题。所提出的多帧点云拼接方法能够聚合多帧语义信息，并为最近邻（NN）提供足够密集的参考点。然而，我们发现最近邻方法对原始LiDAR语义标签中的标注噪声较为敏感，这将在未来的工作中加以解决。









---

SurroundOcc（ICCV 2023）提出的 2D-3D Spatial Attention（二维到三维空间注意力），可以理解为将 BEVFormer 中的 Spatial Cross-Attention 从二维 BEV 网格扩展到了完整的三维体素网格，并在此基础上加入了 3D 卷积和多尺度特征融合。

它的核心思想是：在三维空间中预先建立大量具有固定空间位置的 Volume Query，将每个 Query 对应的三维参考点投影到不同相机的二维特征图上，通过 Deformable Attention 主动采样图像特征，再利用这些特征更新对应的 3D Query，最终构建整个三维空间的体素特征。

我结合论文第 3.2～3.4 节、图 2～3，以及作者开源的实际实现代码来解释。特别需要关注以下几个问题：

1.  三维 Volume Query 如何初始化？每个 Query 对应什么空间位置？
2.  一个 3D Query 如何找到不同相机中对应的二维图像位置？
3.  Deformable Attention 如何确定采样位置、计算注意力权重，以及聚合图像特征？
4.  多个相机的特征如何融合？对于遮挡、视野重叠如何处理？
5.  经过一次 Cross-Attention 后，3D Query 为什么就能包含合理的三维场景信息？是否需要多轮迭代？
6.  为什么还需要 3D 卷积、多尺度上采样和 Occupancy Head？

## 一、先理解 SurroundOcc 的整体架构

论文第 3 页 Figure 2 展示了完整流程。

6 路相机图像

Backbone + FPN

2D-3D Spatial Attention

3D Volume Query → 3D-2D 投影 → 可变形采样 → 多相机特征融合 → Query 更新

多尺度 3D Volume Features

3D Conv + 3D Deconv + Skip Connection

3D Occupancy Prediction

200 × 200 × 16 体素，每个体素预测语义类别或空闲状态

整个网络可以划分为三个主要阶段。

第一阶段：二维特征提取。 使用 ResNet101-DCN 和 FPN，从六路相机图像中分别提取多尺度二维特征。

第二阶段：2D-3D 特征提升。 在三维空间中建立 Volume Queries，通过三维参考点投影和 Deformable Cross-Attention，从多个相机的二维特征中提取信息，构建不同分辨率的 3D Volume Features。

第三阶段：三维特征融合与预测。 使用 3D 卷积构建相邻体素之间的空间关联，通过 3D Deconvolution 将低分辨率体素特征逐步上采样，并融合更高分辨率的体素特征，最后预测每个体素的 Occupancy 类别。

论文的 nuScenes 实验中，预测范围为：

\[ x,y\in[-50,50]\text{ m},\quad z\in[-5,3]\text{ m} \]

最终体素分辨率为 \(200\times200\times16\)，每个体素边长 \(0.5\) m。换句话说，模型最终需要预测 640,000 个体素的占据状态。

接下来重点解释最核心的第二阶段。

## 二、第一步：如何构建 3D Volume Queries？

这是整个方法最重要的起点。

### 2.1 每个 3D Query 对应一个三维体素

回顾 BEVFormer：它首先在 BEV 平面建立 \(H\times W\) 个可学习的 BEV Query，每个 Query 对应一个二维 BEV 网格。

SurroundOcc 将这个过程推广到三维：

\[ Q\in\mathbb R^{H\times W\times Z\times C} \]

其中：

-   \(H,W,Z\)：三维体素网格的空间分辨率。
-   \(C\)：每个体素的特征维度。
-   \(Q_{i,j,k}\in\mathbb R^C\)：位于第 \((i,j,k)\) 个体素的特征向量。

论文第 3.3 节明确提出了这样的 3D Volume Query 表示。





可以将空间理解为一个规则的立方体网格，每个小方块都有一个特征向量。

概念示意：每个三维体素都有独立的特征 Query，蓝色体素的中心就是对应的三维参考点。示意图不代表论文中的实际网格数量。

这里有两个需要区分的概念：

（1）Volume Query：可学习的特征向量。

例如，对于一个 256 维 Query：

\[ Q_{i,j,k}=[q_1,q_2,\ldots,q_{256}] \]

这个向量在训练开始时通过参数初始化产生，经过训练后，学会如何从二维图像中提取与该空间位置相关的信息。

它与 BEVFormer 使用的 `nn.Embedding` 思路类似。作者的开源代码中明确使用：

```
self.volume_embedding.append(    nn.Embedding(        volume_h * volume_w * volume_z,        embed_dims    ))
```

这意味着每个体素都有独立的可学习 Embedding。

GitHub



（2）3D Reference Point：具有固定空间坐标的参考点。

每个 Query 对应一个确定的三维位置，通常取体素中心。

例如，一个体素对应的物理坐标为：

\[ \mathbf p_{i,j,k}=(x_{i,j,k},y_{i,j,k},z_{i,j,k}) \]

这个位置用于投影到相机图像中。

在 SurroundOcc 的具体实现中，Query 的特征向量会随着 Transformer 更新，但它对应的三维体素中心是固定的。

这一点尤其重要，因为它决定了 SurroundOcc 的空间采样方式。

### 2.2 如何确定每个 Query 的三维空间坐标？

假设感知空间的范围是：

\[ [x_{\min},x_{\max}]\times[y_{\min},y_{\max}] \times[z_{\min},z_{\max}] \]

体素分辨率为 \(W\times H\times Z\)，那么单个体素的实际尺寸为：

\[ \Delta x=\frac{x_{\max}-x_{\min}}{W} \]

\[ \Delta y=\frac{y_{\max}-y_{\min}}{H},\qquad \Delta z=\frac{z_{\max}-z_{\min}}{Z} \]

因此，第 \((i,j,k)\) 个体素的中心坐标为：

\[ \boxed{ \mathbf p_{i,j,k}= \begin{bmatrix} x_{\min}+(i+\frac12)\Delta x\\ y_{\min}+(j+\frac12)\Delta y\\ z_{\min}+(k+\frac12)\Delta z \end{bmatrix} } \]

对应的归一化坐标为：

\[ \mathbf r_{i,j,k}= \left( \frac{i+0.5}{W}, \frac{j+0.5}{H}, \frac{k+0.5}{Z} \right) \]

这里假定 \(i,j,k\) 分别对应 \(x,y,z\) 轴。

作者的 `OccEncoder.get_reference_points()` 正是通过各轴体素中心坐标生成归一化的 3D Reference Points，并将其展平，随后用于全部 Query 的空间投影。

GitHub



举个具体例子。 假设当前三维体素特征的分辨率为 \(25\times25\times2\)，整个空间范围是 \(100\text{ m}\times100\text{ m}\times8\text{ m}\)。

这时每个体素尺寸是 \(4\times4\times4\) m。

索引为 \((15,12,1)\) 的体素，其参考点为：

\[ \mathbf p_{15,12,1}=(12,0,1)\text{ m} \]

对应的 Volume Query 就会通过这个三维坐标，在多个相机中寻找相关的图像特征。

注意，体素坐标由几何规则确定，初始化 Query 时无须知道该位置有没有物体。即使是空地、建筑物内部或者相机无法直接观测的区域，也可以建立相应的 Query。

### 2.3 实际上有多少个 3D Queries？

这是查看开源代码后可以进一步明确的细节。

作者的 nuScenes 配置中，建立了三个分辨率不同的 Volume Query Grid：

| 三维 Query 网格         | Query 数量 | 特征维度 | Transformer 层数 |
| ----------------------- | ---------- | -------- | ---------------- |
| \(25\times25\times2\)   | 1,250      | 512      | 6                |
| \(50\times50\times4\)   | 10,000     | 256      | 3                |
| \(100\times100\times8\) | 80,000     | 128      | 1                |

这些是作者实际代码中的参数，而不仅是示意图上的配置。

GitHub



因此，SurroundOcc 实际有三套不同分辨率的可学习 3D Queries，它们分别从不同尺度的二维 FPN 特征中聚合信息。

最后的 \(200\times200\times16\) 分辨率，是通过 3D Decoder 进一步上采样得到的。这样就避免了直接在全部 640,000 个高分辨率体素上执行昂贵的 Cross-Attention。

## 三、第二步：3D Query 如何投影到多个相机的二维特征图？

这是 2D-3D Spatial Attention 中的几何基础。

### 3.1 从 3D 体素坐标到 2D 像素坐标

假设第 \(p\) 个体素的三维参考点是：

\[ \mathbf p=(x,y,z)^T \]

对于第 \(n\) 个相机，我们已知：

-   相机内参矩阵 \(K_n\)。
-   车体或 LiDAR 坐标系到相机坐标系的外参 \(R_n,t_n\)。

可以直接使用针孔相机投影公式：

\[ \lambda \begin{bmatrix} u\\v\\1 \end{bmatrix} = K_n \begin{bmatrix} R_n&t_n \end{bmatrix} \begin{bmatrix} x\\y\\z\\1 \end{bmatrix} \]

先将点从统一三维坐标系转换到相机坐标系：

\[ \mathbf p_c=R_n\mathbf p+t_n = (X_c,Y_c,Z_c)^T \]

然后计算图像坐标：

\[ u=f_x\frac{X_c}{Z_c}+c_x \]

\[ v=f_y\frac{Y_c}{Z_c}+c_y \]

这样，一个固定在三维空间中的 Query，就找到了它在第 \(n\) 个相机上的投影位置 \((u_n,v_n)\)。

论文将投影函数表示为：

\[ P(\mathbf p,n) \]

它代表将三维位置 \(\mathbf p\) 投影到第 \(n\) 个相机的二维图像中。

作者的代码中使用 `lidar2img` 4×4 投影矩阵完成这一步，将齐次三维坐标转换为图像坐标，然后进行透视除法。

GitHub



### 3.2 投影后的点可能落在相机视野之外

假设一个 Volume Query 对应的三维位置在车辆左前方。

那么它可能同时被前视相机和左前视相机覆盖，但在后视相机中处于视野之外。

SurroundOcc 会检查：

\[ Z_c>0 \]

以及：

\[ 0<u<W_{\text{img}},\qquad 0<v<H_{\text{img}} \]

只有满足这些条件，才将该相机纳入这个 Query 的有效相机集合：

\[ \mathcal V_{\text{hit}}(p) \]

例如：

\[ \mathcal V_{\text{hit}}(p) =\{\text{CAM\_FRONT},\text{CAM\_FRONT\_LEFT}\} \]

那么这个 Query 就会从这两个相机中采样图像特征。

这种有效相机筛选是通过相机标定与投影坐标完成的，在代码中对应 `volume_mask`。

GitHub



这里有一个容易忽略的细节：该 Mask 判断的是三维参考点是否落入相机的几何视野，并没有直接判断该点是否被前面的物体遮挡。 因此，落在视野内的体素仍然可能采样到遮挡物表面的图像特征。这个问题后面还会进一步解释。

### 3.3 从原始像素坐标映射到 FPN 特征图

假设相机输入分辨率为：

\[ 1600\times900 \]

三维参考点投影到像素坐标：

\[ (u,v)=(800,450) \]

相机特征图可能已经经过 8 倍下采样：

\[ H_f=112.5,\qquad W_f=200 \]

实际网络通常需要经过 Padding，使特征图的形状为整数。

可以先将图像坐标归一化：

\[ u_{\text{norm}}=\frac{u}{W_{\text{img}}}, \qquad v_{\text{norm}}=\frac{v}{H_{\text{img}}} \]

在这个例子中：

\[ (u_{\text{norm}},v_{\text{norm}})=(0.5,0.5) \]

这就使得投影位置可以适配不同尺度的二维特征图。

需要注意，到这里为止，整个流程仅仅完成了几何投影，尚未真正将图像特征写入 3D Query。 下一步的 Deformable Attention 才是关键。

## 四、第三步：使用 Deformable Attention 从图像中主动采样特征

### 4.1 为什么还需要 Deformable Attention？

假设已经知道三维点 \(\mathbf p\) 在相机中的二维投影位置是：

\[ (u_0,v_0) \]

最简单的方法是直接读取：

\[ f_p=X_n(u_0,v_0) \]

其中 \(X_n\) 是第 \(n\) 个相机的二维特征图。

但直接读取单个投影位置存在几个问题：

1.  相机外参存在误差，导致投影位置有所偏差。
2.  一个图像特征点具有有限的感受野，单个位置的信息可能不足以表达一个三维体素的语义。
3.  目标可能被遮挡，需要从附近的图像区域寻找补充信息。
4.  三维体素存在一定大小，中心点投影对应的图像位置未必包含最有代表性的特征。

因此，SurroundOcc 沿用 Deformable DETR 和 BEVFormer 的思路：先通过几何投影确定参考位置，再由 Query 学习多个二维采样偏移，对局部图像特征进行加权聚合。

### 4.2 每个 Query 如何预测采样偏移？

设当前三维体素 Query 为：

\[ q_p\in\mathbb R^C \]

其在某个相机中的二维参考位置为：

\[ \mathbf r_{p,n}=(u_{p,n},v_{p,n}) \]

Deformable Attention 使用线性映射，从 Query 中预测采样偏移：

\[ \Delta\mathbf p_{p,h,k} = W_{\Delta,h,k}q_p+b_{\Delta,h,k} \]

其中：

-   \(h\)：Attention Head 的索引。
-   \(k\)：该 Head 的采样点索引。
-   \(\Delta\mathbf p_{p,h,k}\in\mathbb R^2\)：二维采样偏移。
-   \(W_{\Delta,h,k}\)：可学习的偏移预测参数。

因此，实际采样坐标为：

\[ \boxed{ \mathbf s_{p,n,h,k} = \mathbf r_{p,n} + \Delta\mathbf p_{p,h,k} } \]

实现中还要根据特征图的宽高，对偏移量进行归一化。

注意两种位置的来源：

-   参考位置 \(\mathbf r_{p,n}\)：由 3D 体素中心和相机标定确定。
-   偏移量 \(\Delta\mathbf p_{p,h,k}\)：由神经网络根据 Query 特征学习得到。

这样既保留了三维投影的几何约束，又允许网络在投影位置附近自适应寻找更有用的特征。

### 4.3 一个可交互的采样过程示意

下面的图可以帮助理解，一个 3D Query 投影到二维图像后，多个采样点是如何围绕参考位置分布的。可以拖动参考点、调整偏移范围来观察采样位置的变化。

几何投影参考点

可变形采样点

投影横坐标

52%

投影纵坐标

47%

采样偏移范围

这是为了说明几何关系而构建的交互示意，采样偏移方向与权重均为示例。实际模型使用可学习参数为不同 Query、Attention Head 及迭代层预测偏移。

例如，一个 Query 在某个相机中的投影位置是 \((100,50)\)，假设学习到四个偏移：

\[ (-2,-1),\quad(1,-2),\quad(3,1),\quad(0,2) \]

那么它实际采样的位置分别为：

\[ (98,49),\quad(101,48),\quad(103,51),\quad(100,52) \]

这些采样位置可以通过双线性插值从二维特征图上读取特征，即使位置并非整数像素坐标也可以计算。

### 4.4 每个采样点的注意力权重如何计算？

确定采样坐标之后，还需要判断不同采样点的重要程度。

在实际开源实现中，注意力权重同样由 Query 经过线性层产生：

\[ \mathbf a_p=W_a q_p+b_a \]

之后通过 Softmax 进行归一化：

\[ A_{p,h,k} = \frac{\exp(a_{p,h,k})} {\sum_t\exp(a_{p,h,t})} \]

对于某一个 Attention Head，它最终聚合的特征可以写为：

\[ \boxed{ f_{p,n,h} = \sum_{k=1}^{K} A_{p,h,k} W_h^V X_n(\mathbf s_{p,n,h,k}) } \]

多个 Head 的结果再组合和投影：

\[ f_{p,n} = W^O\operatorname{Concat} (f_{p,n,1},\ldots,f_{p,n,H_a}) \]

这里 \(H_a\) 表示 Attention Head 数量，避免与三维网格高度混淆。

这里有一个论文描述与实际代码之间的区别，值得特别注意： 论文公式（2）下方将 \(A_{ij}\) 描述为由 Query 和 Key 点积计算得到的注意力权重，但作者发布的 `MSDeformableAttention3D` 代码采用 `nn.Linear(embed_dims, ...)` 从 Query 直接预测采样偏移和注意力权重，再执行 Softmax。这与标准 Deformable DETR 的实现方式一致。

GitHub



因此，如果你打算复现 SurroundOcc，应以实际代码中的 Query-to-Offset 和 Query-to-Attention-Weight 两条线性预测分支为准。

### 4.5 论文公式（2）到底表达了什么？

论文给出的核心公式是：

\[ \operatorname{DeformAttn}(q,p,x) = \sum_{h=1}^{N_{\mathrm{head}}} W_h \left[ \sum_{k=1}^{N_{\mathrm{key}}} A_{hk}W_h' x(p+\Delta p_{hk}) \right] \]

我们可以把它拆解成：

\[ \underbrace{p+\Delta p_{hk}}_{\text{确定采样位置}} \quad\longrightarrow\quad \underbrace{x(p+\Delta p_{hk})}_{\text{读取二维特征}} \]

\[ \longrightarrow \underbrace{A_{hk}W'_h x(\cdot)}_{\text{加权特征}} \quad\longrightarrow\quad \underbrace{\sum_{h,k}W_h(\cdot)}_{\text{多头融合}} \]

通过以上过程，一个原本只有可学习 Embedding 的 3D Query，就可以获得来自二维相机图像的语义和几何线索。

这一过程的一个重要优势是计算复杂度：对于每个 Query，只需要访问有限个采样点，计算量主要与 Attention Head 数量和采样点数量相关，从而避免对整张图像特征图进行全局密集注意力计算。

实际配置采用 8 个 Attention Heads；在细、中、粗三个尺度上，每个 Head 分别设置 2、4、8 个采样点。

GitHub

GitHub



## 五、第四步：如何融合不同相机采样得到的特征？

对于一个三维 Query，假设能够投影到 \(N_{\text{hit}}\) 个相机中。

每个有效相机都会独立执行一次 Deformable Attention，得到：

\[ f_p^{(1)},f_p^{(2)},\ldots,f_p^{(N_{\text{hit}})} \]

论文公式（2）的第二部分是：

\[ \boxed{ F_p= \frac{1}{|\mathcal V_{\mathrm{hit}}|} \sum_{n\in\mathcal V_{\mathrm{hit}}} \operatorname{DeformAttn} \left( Q_p, P(\mathbf p,n), X_n \right) } \]

各符号的含义如下：

| 符号                          | 含义                                |
| ----------------------------- | ----------------------------------- |
| \(Q_p\)                       | 第 \(p\) 个三维体素的 Query         |
| \(\mathbf p\)                 | 该 Query 对应的三维空间坐标         |
| \(P(\mathbf p,n)\)            | 三维点在第 \(n\) 个相机中的投影位置 |
| \(X_n\)                       | 第 \(n\) 个相机的二维图像特征       |
| \(\mathcal V_{\mathrm{hit}}\) | 参考点落入视野的相机集合            |
| \(F_p\)                       | 多相机特征融合后的三维体素特征      |

因此，多相机融合采取“每个相机独立进行可变形注意力采样，再对有效相机的输出进行聚合”的方式。

这里也有一个细节：开源实现中，`SpatialCrossAttention` 将每个有效相机采样得到的特征累加，再除以有效相机数，最后使用 `output_proj` 做线性映射并进行残差更新。也就是说，跨相机的最终组合采用平均操作；可学习的注意力主要发生在各个相机内部的采样点之间。

GitHub



### 5.1 为什么采用 3D Query 可以实现跨相机信息融合？

考虑一辆汽车同时出现在前视相机和左前视相机的重叠视野中。

假设三维空间中有一个体素：

\[ \mathbf p=(12,3,0.5) \]

它投影到前视相机：

\[ (u_1,v_1) \]

也投影到左前视相机：

\[ (u_2,v_2) \]

尽管这两个相机中的图像坐标不同，但它们对应同一个三维体素，因此经过两个相机采样得到的特征，最终会共同更新：

\[ Q_{12,3,0.5} \]

这里的下标表示物理位置，用于理解，实际 Query 由离散体素索引标识。

这就是 SurroundOcc 实现多相机空间融合的基础：以统一的三维体素空间作为特征聚合坐标系，让不同视角对同一个物理空间位置提供信息。

### 5.2 遮挡问题如何处理？

这一点需要从几何机制和网络学习能力两个层面理解。

假设某个 Query 位于一辆汽车的后方，被汽车挡住。其三维参考点虽然位于相机的视锥内，但投影得到的像素可能是汽车表面。

在这种情况下，Deformable Attention 仍会采样该像素附近的特征，而这些特征直接提供的是遮挡物的信息。

SurroundOcc 主要依靠以下机制进行推断：

-   可学习的 Query 保留与空间位置有关的特征先验。
-   Deformable Attention 可以从投影位置附近选择多个特征。
-   多相机重叠视野可能提供其他观察角度。
-   3D 卷积能够将相邻体素的结构信息传播到当前体素。
-   Dense Occupancy GT 监督网络学习物体的几何连续性与场景结构。

例如，车辆后部缺失时，网络可能通过前部、侧面、相邻体素的特征以及训练过程中形成的车辆形状先验，预测后部的占据状态。

但需要进一步认识到：视野筛选仅执行几何有效性判断，SurroundOcc 没有在上述注意力模块中显式进行基于深度的遮挡排序或可见性推理。因此，其补全效果依赖训练数据和学习到的上下文先验。

## 六、第五步：一次 Cross-Attention 后，如何更新 3D Query？需要多轮迭代吗？

这是理解 SurroundOcc 的另一个关键问题。你之前研究 BEVFormer 和 Sparse4D 时，也涉及过类似问题：为什么一个初始化 Query 可以通过有限次数的特征采样形成有意义的场景表征？

SurroundOcc 采用了多轮 Cross-Attention + FFN + 3D Convolution 的方式来逐步更新三维体素特征。

### 6.1 单个 Transformer Layer 的完整流程

论文 Figure 2 的模块内部包含：

当前 3D Volume Queries \(Q^{(t)}\)

Spatial Cross-Attention

从多相机二维特征图采样并融合

Residual + LayerNorm

FFN + Residual + LayerNorm

3D Convolution × 2

通过局部三维卷积交换邻居体素信息

Residual → 更新后的 \(Q^{(t+1)}\)

实际代码中，每层的 `operation_order` 为：

```
('cross_attn', 'norm', 'ffn', 'norm', 'conv')
```

其中 `conv` 包含两个 3×3×3 的 3D Convolution，每个卷积后还包含 GroupNorm 和 ReLU，并使用残差连接。

GitHub

GitHub



假设当前 Query 为 \(Q_p^{(t)}\)，Cross-Attention 得到的图像特征为 \(F_p^{(t)}\)，那么可以概括为：

\[ \widetilde Q_p^{(t)} = \operatorname{LN} \left( Q_p^{(t)}+W_OF_p^{(t)} \right) \]

\[ \widehat Q_p^{(t)} = \operatorname{LN} \left( \widetilde Q_p^{(t)} + \operatorname{FFN}(\widetilde Q_p^{(t)}) \right) \]

然后将所有 Query 重新排列成三维特征网格，执行 3D 卷积：

\[ Q^{(t+1)} = \widehat Q^{(t)} + \operatorname{Conv3D} \left(\widehat Q^{(t)}\right) \]

这些是便于理解的简化表达，实际实现的最后一项由两个 3D Conv-GN-ReLU 模块组成。

### 6.2 为什么还需要 3D Convolution？

仅进行 Cross-Attention 时，每个体素主要依靠自己投影到相机中的位置来获取图像特征。

但是，三维场景中的占据状态具有很强的局部结构相关性。

例如，假设三个相邻体素分别位于：

\[ p_1=(10,0,0),\quad p_2=(10,0,0.5),\quad p_3=(10,0,1) \]

它们可能属于同一辆汽车，或者同一根杆状物体。

如果完全独立地预测三个体素，可能出现：

-   \(p_1\) 预测为汽车。
-   \(p_2\) 预测为空。
-   \(p_3\) 又预测为汽车。

三维结构就可能出现不合理的断裂。

3D 卷积可以通过周围体素的特征进行信息交换，使模型学习物体表面的连续性、不同高度的空间结构以及上下文关联。

对于一个 3×3×3 卷积核，当前体素可以聚合自身和最多 26 个邻近体素的特征：

\[ F'_{i,j,k} = \sum_{a=-1}^{1} \sum_{b=-1}^{1} \sum_{c=-1}^{1} W_{a,b,c} F_{i+a,j+b,k+c} \]

这里省略了特征通道维度的求和。

随着多个 Transformer Layer 堆叠，三维体素特征的有效感受野不断扩大。

因此，SurroundOcc 结合了两类互补操作：

-   Cross-Attention： 将二维图像中的观测信息注入三维体素。
-   3D Convolution： 通过局部空间关系完善三维体素表征。

### 6.3 多轮迭代时，参考点会不会移动？

在 SurroundOcc 中，3D Query 对应的体素中心保持固定；Query 特征和采样偏移可以逐轮变化。

假设体素中心为：

\[ \mathbf p=(10,5,1) \]

投影到相机中：

\[ P(\mathbf p,n)=(u,v) \]

第一次迭代：

\[ \Delta p^{(1)} = W_{\Delta}^{(1)}Q^{(0)} \]

\[ Q^{(1)} = \operatorname{Layer}^{(1)} (Q^{(0)},X) \]

第二次迭代：

\[ \Delta p^{(2)} = W_{\Delta}^{(2)}Q^{(1)} \]

\[ Q^{(2)} = \operatorname{Layer}^{(2)} (Q^{(1)},X) \]

由于 \(Q^{(0)}\) 和 \(Q^{(1)}\) 的特征不同，且不同层有独立的可学习参数，因此两次预测出来的采样偏移和注意力权重通常也会不同。

你可以把它理解为：

第一次先通过几何位置从图像中获得初步特征，之后结合这些特征和周围三维体素的信息，逐轮改进后续的图像采样与特征表示。

这里与 Sparse4D 有一个重要差异：

| 对比维度       | SurroundOcc                  | Sparse4D                          |
| -------------- | ---------------------------- | --------------------------------- |
| Query 对应对象 | 固定三维体素                 | 场景中的目标实例                  |
| Query 数量     | 由 3D 网格分辨率决定         | 相对稀疏的实例 Query              |
| 空间位置       | 体素中心固定                 | 目标 Anchor 可以被修正            |
| 图像采样       | 3D 中心投影 + 可学习二维偏移 | 基于当前实例 Anchor 的采样        |
| 多轮更新       | 体素特征逐轮更新             | 实例特征及目标状态迭代 Refinement |
| 输出           | Dense 3D Occupancy           | 3D Detection 等实例级预测         |

SurroundOcc 的几何参考点保持固定，但不同层可以改变采样范围和注意力分布。Sparse4D 则可以进一步迭代修正目标的空间 Anchor。

## 七、一个关键疑问：没有显式深度预测，怎么知道图像特征属于哪个体素？

这也是理解整个 2D-3D Lifting 机制的难点。

假设一个二维像素为：

\[ (u,v) \]

根据相机内参，可以得到该像素对应的三维射线：

\[ \mathbf P(\lambda) = \lambda K^{-1} \begin{bmatrix} u\\v\\1 \end{bmatrix} \]

其中 \(\lambda>0\) 为深度参数。为方便表达，这里省略了从相机到车体坐标系的外参变换。

因此，一个像素实际上对应无数个潜在三维位置：

\[ \mathbf P(5),\quad\mathbf P(10),\quad\mathbf P(20),\ldots \]

它们具有不同的深度，却都可能投影到同一个二维像素。

那么，对于这些位于同一射线上的体素，SurroundOcc 如何区分它们？

### 7.1 多个不同深度的 Query 可能采样相同的像素特征

假设有三个三维体素：

\[ p_1=(5,0,0),\quad p_2=(10,0,0),\quad p_3=(20,0,0) \]

为了便于讨论，假设它们都位于一个朝向 \(+x\) 方向的相机主光轴上。

那么它们可能都投影到图像中心：

\[ P(p_1)=P(p_2)=P(p_3)=(c_x,c_y) \]

这意味着，它们采样的二维特征可能非常相似。

因此，仅从某个像素的二维特征出发，无法直接唯一确定对应的三维深度。

### 7.2 SurroundOcc 如何学习深度和占据信息？

虽然这些 Query 可能采样到相似的图像位置，但它们仍然具有几个差异：

第一：每个体素的可学习 Query 不同。

三个体素具有独立的 Embedding：

\[ Q_1^{(0)},Q_2^{(0)},Q_3^{(0)} \]

因此，即使采样相同的二维图像特征，也可以产生不同的采样偏移、权重和后续特征表示。

第二：多相机几何关系能够提供额外约束。

同一物理位置在其他相机中的投影可能不同，不同体素能够利用多视角信息形成区分。

第三：3D Convolution 建模周围体素的空间关系。

例如，当前体素是否可能属于汽车，可以结合其周围体素的语义与几何结构进行推断。

第四：密集 Occupancy GT 提供训练监督。

最终网络需要对不同位置的体素分别预测：

\[ \hat y(p_1),\quad\hat y(p_2),\quad\hat y(p_3) \]

如果只有 \(p_2\) 属于车辆表面，训练标签便会要求模型学习相应的空间差异。

通过反向传播，Occupancy Loss 会更新 Volume Embedding、注意力参数、3D 卷积参数和二维图像特征提取网络。

于是模型逐渐学习图像外观、空间位置、上下文和三维占据状态之间的统计关系。

### 7.3 与 LSS 的区别是什么？

这两种 Lifting 思路很有代表性。

LSS（Lift-Splat-Shoot） 首先对每个图像像素预测深度概率分布：

\[ P(d\mid u,v) \]

然后通过：

\[ F_{3D}(u,v,d) = P(d\mid u,v)\cdot F_{2D}(u,v) \]

将二维图像特征分配到不同深度位置，并进一步聚合到 BEV。

SurroundOcc 则从已经建立的三维体素 Query 出发，主动投影到图像空间寻找特征：

\[ F_{3D}(p) = \operatorname{CrossAttention} \left( Q_p,F_{2D},P(p) \right) \]

可以概括为：

|          | LSS                        | SurroundOcc                  |
| -------- | -------------------------- | ---------------------------- |
| 主要方向 | 从二维像素向三维空间展开   | 从三维体素向二维图像主动查询 |
| 深度信息 | 显式深度分布               | 通过特征学习隐式推断         |
| 空间位置 | 像素射线和深度 Bin         | 固定的三维体素中心           |
| 特征聚合 | 深度概率加权、空间投影聚合 | Deformable Cross-Attention   |
| 输出空间 | 经典 LSS 主要生成 BEV      | 直接生成 3D Volume           |

这里最重要的认识是：

SurroundOcc 的 2D-3D Lifting 并不会通过单次几何投影直接恢复准确的三维结构。它通过训练得到的 Query 特征、跨相机采样、3D 卷积和 Occupancy 监督，逐步建立合理的三维场景表征。

这也是单目或多目视觉 Occupancy Prediction 存在几何不确定性的根本原因。

## 八、第六步：Multi-scale 3D Volume 如何构建和融合？

回到论文 Figure 2 和第 3.4 节。

为什么 SurroundOcc 在获得 3D Volume Features 之后，还需要一个类似 U-Net 的多尺度结构？

原因在于三维场景重建要求兼顾：

-   大范围的三维空间上下文。
-   物体整体结构与语义。
-   细小物体、边缘、路面等高分辨率几何细节。

因此，作者分别从三个尺度的二维 FPN 特征中构建 3D Volume Features，然后逐步上采样。

### 8.1 三个不同尺度的 2D-3D Feature Extraction

实际配置为：

粗尺度

### 25×25×2

512 通道 · 6 层 Attention

中尺度

### 50×50×4

256 通道 · 3 层 Attention

细尺度

### 100×100×8

128 通道 · 1 层 Attention

最终输出

### 200×200×16

3D Decoder 上采样获得

有两个设计需要重点关注。

首先，不同尺度分别具有自己的 Volume Queries。 每个尺度从对应尺度的二维特征中，通过各自的 Transformer 构建三维体素特征。

其次，粗尺度使用更多 Transformer Layers，细尺度使用更少 Layers。原因可以从计算效率和语义特征需求理解：粗尺度拥有较少的 Queries，适合通过多轮注意力与 3D 卷积建立深层次空间语义；细尺度的 Query 数量较大，采用更浅的网络控制计算成本，同时保留高分辨率信息。

### 8.2 如何进行 3D Deconvolution 上采样？

假设粗尺度输出：

\[ F_0\in\mathbb R^{C_0\times25\times25\times2} \]

通过步长为 2 的 3D 转置卷积（Deconv3D）：

\[ \operatorname{Deconv3D}(F_0) \in \mathbb R^{C_1\times50\times50\times4} \]

这样就实现了三维空间三个轴的同时上采样。

接下来将它与对应尺度的 3D Volume Features 融合：

\[ \boxed{ Y_j=F_j+\operatorname{Deconv3D}(Y_{j-1}) } \]

这就是论文公式（3）。





其中：

-   \(Y_{j-1}\)：前一级的低分辨率三维体素特征。
-   \(\operatorname{Deconv3D}(Y_{j-1})\)：上采样后的特征。
-   \(F_j\)：当前尺度通过 2D-3D Attention 获得的 3D Volume Features。
-   \(Y_j\)：融合后得到的当前尺度特征。

完整空间分辨率变化为：

\[ 25\times25\times2 \]

\[ \downarrow\ \operatorname{Deconv3D} \]

\[ 50\times50\times4 \]

\[ \downarrow\ \operatorname{Deconv3D} \]

\[ 100\times100\times8 \]

\[ \downarrow\ \operatorname{Deconv3D} \]

\[ 200\times200\times16 \]

在中间两级，融合来自相应尺度的 2D-3D Attention 特征。这相当于将低分辨率的高层语义，与高分辨率的空间细节结合起来。

需要注意，最终的 200×200×16 特征是通过 3D Decoder 生成的，作者的 nuScenes 配置没有为这个最终尺度再创建一套 640,000 个独立的 Cross-Attention Queries。

### 8.3 为什么每个尺度都要预测 Occupancy？

如果仅使用最终分辨率的 Occupancy Loss，浅层和中间层主要通过最终输出的梯度间接接受监督。

SurroundOcc 则在四个输出尺度分别设置 Occupancy Prediction Head，形成多尺度监督：

\[ \mathcal L = \sum_{j=0}^{3} \alpha_j\mathcal L_j \]

其中不同尺度的 GT 由最终的 Occupancy GT 下采样得到。

在作者的实现中，从粗到细四个尺度的 Loss 权重为：

\[ \alpha=(0.125,\ 0.25,\ 0.5,\ 1.0) \]

高分辨率预测获得更大的监督权重。

GitHub



对于语义 Occupancy 任务，每个体素最终预测一个类别分布：

\[ P(y_{i,j,k}=c\mid I_1,\ldots,I_N) \]

其中 \(c=0\) 表示空闲类别，其余类别对应车辆、行人、建筑物、植被等语义类别。

在 nuScenes 配置中，最终预测 17 类，包括 16 个语义类别和一个 Empty 类别。多尺度训练还使用了 Cross-Entropy、Semantic Scaling Loss 和 Geometric Scaling Loss。

GitHub

GitHub



## 九、将整个 2D-3D Spatial Attention 用伪代码串起来

下面这段伪代码可以作为你之后阅读 SurroundOcc 源码的主线。它概括了数据流，省略了 Batch 维度处理、归一化层和具体 CUDA 算子的实现。

```
# 1. 六路相机分别提取多尺度图像特征image_features = FPN(Backbone(images))volume_features = []# 2. 为每个尺度独立构建 3D Volumefor level in range(3):    feat_2d = image_features[level]    H, W, Z = volume_shapes[level]    # 每个 3D 体素有一个可学习 Query    queries = volume_embeddings[level]   # [H*W*Z, C]    # 根据规则网格生成固定的三维体素中心    points_3d = build_voxel_centers(H, W, Z, pc_range)    # 将每个体素中心投影到六路相机    points_2d, valid_mask = project_to_cameras(        points_3d, camera_matrices    )    # 3. 多个 Transformer Layer 迭代更新    for layer in transformer_layers[level]:        # 为每个有效相机计算采样偏移和权重        sampled_features = deformable_cross_attention(            queries,            feat_2d,            points_2d,            valid_mask        )        # Attention + FFN + Residual + Norm
```

如果你希望对照开源工程，可以从以下四处代码开始阅读：

-   [occ_head.py](https://github.com/weiyithu/SurroundOcc/blob/main/projects/mmdet3d_plugin/surroundocc/dense_heads/occ_head.py?utm_source=chatgpt.com)：创建三维 Query、调用各尺度 Transformer、执行 3D Decoder。
-   [encoder.py](https://github.com/weiyithu/SurroundOcc/blob/main/projects/mmdet3d_plugin/surroundocc/modules/encoder.py?utm_source=chatgpt.com)：生成三维参考点、投影到各相机、更新体素特征。
-   [spatial_cross_attention.py](https://github.com/weiyithu/SurroundOcc/blob/main/projects/mmdet3d_plugin/surroundocc/modules/spatial_cross_attention.py?utm_source=chatgpt.com)：有效相机筛选、Deformable Attention 采样、多相机特征聚合。
-   [surroundocc.py](https://github.com/weiyithu/SurroundOcc/blob/main/projects/configs/surroundocc/surroundocc.py?utm_source=chatgpt.com)：实际的体素分辨率、Query 维度、采样点数量、Transformer 深度等参数。

## 十、最后再和 BEVFormer、OccNet 对比一下

考虑到你前面学习了 BEVFormer、OccNet 以及 Sparse4D，我认为最值得真正理解的是三种方法对空间 Query 的设计思路。

|                | BEVFormer                             | OccNet                         | SurroundOcc          |
| -------------- | ------------------------------------- | ------------------------------ | -------------------- |
| 主要空间表征   | 2D BEV                                | BEV → 3D Occ                   | 3D Volume            |
| Query 对应位置 | \((x,y)\)                             | BEV 网格                       | \((x,y,z)\)          |
| 二维图像采样   | BEV Query 使用不同高度的参考点        | 先通过 BEVFormer 构建 BEV 特征 | 每个体素中心独立投影 |
| 高度信息处理   | 一个 BEV Query 聚合多个高度的图像信息 | 通道映射与 Reshape 恢复高度维  | 显式保留三维体素索引 |
| 空间信息交互   | BEV Attention 等                      | BEV 表征及后续 3D 建模         | 3D Conv              |
| 最终输出       | BEV Features                          | 3D Occupancy                   | 3D Occupancy         |

以 BEVFormer 为例，同一个 BEV Query 可以使用不同高度的三维参考点，从多个二维视角中聚合信息：

\[ Q_{x,y}\leftarrow \operatorname{Attention} \big(P(x,y,z_1),P(x,y,z_2),\ldots\big) \]

但最终的 BEV Query 仍对应二维空间 \((x,y)\)，不同高度的信息会被聚合到该 Query 的特征中。

SurroundOcc 则为各高度分别设置 Query：

\[ Q_{x,y,z_1},\quad Q_{x,y,z_2},\quad Q_{x,y,z_3} \]

每个 Query 独立进行图像采样与特征更新。

这样，模型能够在初始特征构建阶段就分别表达同一水平位置、不同高度处的空间信息，例如道路、车辆表面、树冠或者建筑物的不同高度部分。

论文第 3 页 Figure 3 正是通过图示强调这一差异。

从表征能力上看，直接构建 3D Volume 能够保留更细致的高度信息；代价是三维 Query 数量及后续 3D Conv 的计算和显存开销。

作者的消融实验也支持这一设计：在相同实验设置下，BEV-based Attention 的 SSC mIoU 为 18.94%，SurroundOcc 使用 3D-based Attention 后达到 20.30%。





另外，结合你之前关注的 Occupancy GT 问题，还要留意论文第 4.2 节的一点：SurroundOcc 使用多帧 LiDAR 拼接、Poisson Surface Reconstruction 和体素化构建 Dense GT，其主要目标是得到更完整的表面 Occupancy。论文明确指出，考虑到 LiDAR 扫描的是物体表面，生成的也是表面占据表示；它并未通过这一流程可靠地恢复所有物体内部体素的真实占据状态。





## 十一、如何判断自己真正理解了这套机制？

可以用下面五个问题检验：

1.  Volume Query 的空间位置如何产生？ 来自规则三维网格，通常取体素中心；Query 自身的特征向量通过学习得到。
2.  2D-3D Lifting 如何完成？ 将三维参考点投影到多个相机，使用 Query 预测偏移和注意力权重，对二维图像特征进行可变形采样，并将特征聚合回对应的三维 Query。
3.  为什么还需要 3D Conv？ 用于建立相邻体素的空间关联，帮助网络学习物体结构、空间连续性和上下文信息。
4.  Query 是否会反复更新？ 会。粗、中、细三个尺度分别使用 6、3、1 层 Transformer；体素参考点固定，Query 特征以及各层的可学习采样位置会变化。
5.  模型如何学会区分同一相机射线上不同深度的体素？ 依靠独立的三维 Query、相机几何、多视角约束、三维空间上下文，以及密集 Occupancy GT 的训练监督。

最终，SurroundOcc 的整套机制可以用一个公式概括：

\[ \boxed{ \begin{aligned} \text{3D Volume Queries} &\xrightarrow{\text{3D}\to\text{2D Projection}} \text{Image Sampling}\\ &\xrightarrow{\text{Deformable Cross-Attention}} \text{3D Feature Aggregation}\\ &\xrightarrow{\text{3D Conv + Iteration}} \text{3D Volume Features}\\ &\xrightarrow{\text{Multi-scale 3D Decoder}} \text{Dense Occupancy} \end{aligned} } \]

从技术演进角度看，SurroundOcc 的重要性在于：它将 BEVFormer 的基于 Query 的跨视角特征聚合扩展到完整的三维空间，使网络能够直接学习统一的 3D Voxel Representation，并以此完成场景级的几何与语义预测。这套思路也是理解后续基于 3D Query 的 Occupancy Prediction 方法的一个重要基础。
