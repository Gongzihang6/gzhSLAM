# DDPM

DDPM（Denoising Diffusion Probabilistic Models，去噪扩散概率模型），是当今生成式 AI 浪潮中当之无愧的引擎，它生成的图片，在真实感、细腻度和多样性上都达到了前所未有的高度，彻底碾压了过去的传统方法。

生成算法的目的是无中生有，这是非常困难的，就像让我们直接去画一幅画是困难的，但是在一幅画上进行随机的涂抹，直到让这幅画看不出来原来画的是什么，这是容易的。如果我们在随机涂抹的其中一步停下来，想要把这幅画恢复到上一步的状态，这也是比让你直接画出这幅画要容易多的。

<div style="display: flex; justify-content: space-between; align-items: center;">
  <img src="https://fastly.jsdelivr.net/gh/Gongzihang6/Pictures@main/Medias/20261103205237135.png" style="width: 30%;">
  <img src="https://fastly.jsdelivr.net/gh/Gongzihang6/Pictures@main/Medias/20261103205216173.png" style="width: 30%;">
      <img src="https://fastly.jsdelivr.net/gh/Gongzihang6/Pictures@main/Medias/20261103205231003.png" style="width: 30%;">
</div>



<div style="display: flex; justify-content: space-between; align-items: center;">
  <img src="https://fastly.jsdelivr.net/gh/Gongzihang6/Pictures@main/Medias/20261103205644046.png" style="width: 30%;">
  <img src="https://fastly.jsdelivr.net/gh/Gongzihang6/Pictures@main/Medias/20261103205739765.png" style="width: 30%;">
      <img src="https://fastly.jsdelivr.net/gh/Gongzihang6/Pictures@main/Medias/20261103205237135.png" style="width: 30%;">
</div>



让我们来看一下 DDPM 里面是怎么做的。首先我们拿一张原始的图片 $x_0$，后面我们统一用 $x_0$ 来表示原始清晰的图片，然后逐步给它添加随机噪声，比如经过 1000 步，最后图片完全变为噪声数据 $x_T$，我们用 $x_T$ 来表示最后完全为噪声的图片，我们希望能够通过一个神经网络来学习逐步加噪的逆过程（也就是学习如何逐步去噪），一步步把随机噪声还原为原始清晰的图像。当我们训练好这个逆向去噪的模型后，就可以随机生成一个噪声数据，然后让逆向去噪的模型来逐步去噪，直到生成一个清晰的图片了。

![加噪过程](https://fastly.jsdelivr.net/gh/Gongzihang6/Pictures@main/Medias/20261103210048081.png)

## 正向加噪过程。

正向加噪过程就是一步步往图片里面加噪声，直到图片变得完全随机，每个像素的值看起来就像是从标准正态分布里随机抽出来的一样。那我们怎么给图片里添加噪声呢？在原始图片 $x_0$ 的基础上，我们首先从标准正态分布里采样一个 $\epsilon$，然后让它乘以一个噪声强度系数 $\beta$，这实际上就相当于从以 $x_0$ 为均值，标准差为 $\beta$ 的正态分布里进行采样，这样就完成了从 $x_0$ 到 $x_1$ 的加噪过程。类似的，对于 $x_1$，继续添加噪声，从以 $x_1$ 为均值，标准差为 $\beta$ 的分布里面采样，得到 $x_2$。加噪过程中，每个像素值都是独立的，生成的噪声是一个多维度的噪声，它的形状和图片的形状是一致的。

![image-20261103211410644](https://fastly.jsdelivr.net/gh/Gongzihang6/Pictures@main/Medias/20261103211410879.png)

通过观察，不难发现，我们实际上可以一次性给 $x_0$ 增加两倍的噪声，直接从 $x_0$ 到达 $x_2$，而不用通过中间步骤 $x_1$。同理，对于任意一步的加噪结果，我们可以直接从 $x_0$ 增加 $t$ 倍的噪声直接到达 $x_t$。

$$
\boxed{x_t = x_0 + t\beta \cdot \epsilon}
$$
但实际上这样给原始图片添加噪声有两个问题：

-   第一，就是随着时间步t的增加，均值一直为x_0，方差一直增大，而我们希望最终x_T \sim \mathcal{N}(0, I)，让图片每个像素变为从均值为0，方差为1的正态分布里的采样。
-   第二，在加噪过程中，每一步加入的噪声强度\beta是固定不变的，可以想象，随着图片逐渐变得杂乱，想要在后期达到与前期相同的破坏效果，实际上需要更大的噪声强度，也就是说，随着时间步t的增加，噪声应该越加越多。

因此，针对以上两点，DDPM算法里做了如下的改进。首先，人为定义了不同的噪声强度，从\beta_1一直到\beta_T，噪声强度从0.0001增加到0.02；
$$
0<\beta_1<\beta_2< \dots < \beta_T <1， \qquad 0.0001-0.02
$$
然后对于加噪的公式也做了改进，从t-1步到第t步，首先通过\sqrt{1-\beta_t}对均值进行缩小，这样经过多次迭代后，才能让均值变为0，后边的误差强度部分，给\epsilon乘以\sqrt{\beta_t}，也就是从均值为\sqrt{1-\beta_t}x_{t-1}，方差为\beta_t I的正态分布里面采样。
$$
q(x_t|x_{t-1})=\sqrt{1-\beta_t}x_{t-1}+\sqrt{\beta_t}\cdot \epsilon_t = \mathcal{N}(x_t;\sqrt{1-\beta_t}x_{t-1}, \beta_t I)
$$
为了让后边公式形式的简单，这里定义了一个新的变量\alpha，\alpha_t = 1-\beta_t，如果用\alpha_t来表示，这里就可以把1-\bata_t替换为\alpha_t，\beta_t替换为1-\alpha_t
$$
\alpha_t = 1 - \beta_t	\\
q(x_t|x_{t-1})=\sqrt{\alpha_t}x_{t-1}+\sqrt{1-\alpha_t}\cdot \epsilon_t = \mathcal{N}(x_t;\sqrt{\alpha_t}x_{t-1},(1-\alpha_t)I)
$$
你可能异或这里为什么加噪系数要设置为\sqrt{1-\beta_t}和\sqrt{\beta_t}？实际上加噪系数可以有不同的设置，要求只有一个，就是当t趋于无穷大时，让x_t服从均值为0，方差为I的标准正态分布。但是这里这样设置有个好处，就是在后面的推导里，可以让x_t有一个非常简洁的表达式。我们接下来就来推导在这样的加噪系数的设置下，x_t的表达式是如何的。

根据公式（5）的递推关系，我们可以写出：
$$
x_1 = \sqrt{\alpha_1}x_0 + \sqrt{1 - \alpha_1} \cdot \epsilon_1	\\

\begin{aligned}x_2 &= \sqrt{\alpha_2}x_1 + \sqrt{1 - \alpha_2} \cdot \epsilon_2 \\
				   &= \sqrt{\alpha_2}(\sqrt{\alpha_1}x_0 + \sqrt{1 - \alpha_1} \cdot \epsilon_1) + \sqrt{1 - \alpha_2} \cdot \epsilon_2 \\
				   &= \sqrt{\alpha_1\alpha_2}x_0 + \sqrt{\alpha_2(1 - \alpha_1)} \cdot \epsilon_1 + \sqrt{1 - \alpha_2} \cdot \epsilon_2 \end{aligned}	\\

\text{两个独立高斯分布的随机变量之和仍服从高斯分布，均值和方差等于原来两个高斯分布的均值与方差之和。}	\\

x_2 \sim \mathcal{N}(\sqrt{\alpha_1\alpha_2}x_0, (\alpha_2(1 - \alpha_1) + (1 - \alpha_2))\mathbf{I}) \qquad x_2 = \sqrt{\alpha_1\alpha_2}x_0 + \sqrt{(\alpha_2(1 - \alpha_1) + (1 - \alpha_2))}\epsilon	\\

\alpha_2(1 - \alpha_1) + (1 - \alpha_2) = \alpha_2 - \alpha_1\alpha_2 + 1 - \alpha_2 = 1 - \alpha_1\alpha_2	\\

x_2 \sim \mathcal{N}(\sqrt{\alpha_1\alpha_2}x_0, (1 - \alpha_1\alpha_2)\mathbf{I}) \\
x_3 \sim \mathcal{N}(\sqrt{\alpha_1\alpha_2\alpha_3}x_0, (1 - \alpha_1\alpha_2\alpha_3)\mathbf{I})
$$
可以发现这里的均值和方差都可以写成一个很简洁的表达式，这正式为什么前边要设置加噪系数为\sqrt{1-\beta_t}和\sqrt{\beta_t}的原因。

为了让上述表达式更简洁，我们定义$\bar{\alpha_t}=\prod\limits_{i=1}^t \alpha_i$，也就是\alpha_i从1到t的连乘，这样我们就不用一步步的采样，而可以直接给出x_t的分布：
$$
q(x_t|x_0)=\mathcal{N}(x_t;\sqrt{\bar{\alpha_t}}x_0,(1-\bar{\alpha_t})I)	\\
x_t = \sqrt{\bar{\alpha_t}}x_0 +\sqrt{1-\bar{\alpha_t}} \cdot \epsilon
$$
当t趋于无穷大时，因为$\bar{\alpha_t}$就等于无穷多个小于1的数连乘（$\beta_t \in [0.0001,0.02]，所以\alpha_t \in [0.98,0.9999]$），就趋于0，所以x_t的均值就趋于0，方差趋于1。这样就达到了我们的目的，让经过t次的正向加噪过程，每个像素都最终成为从均值为0、方差为1的标准正态分布里采样的噪声。

最后，我们再会过头来完整的看一下正向加噪过程的公式表达，首先定义一组\beta值，它们随着时间步推移，越来越大，然后定义\alpha_t = 1-\beta_t，定义\bar{\alpha_t}=\prod\limits_{i=1}^t \alpha_i，然后我们定义了从t-1步到t步的加噪过程的递推公式：
$$
q(x_t|x_{t-1})=\sqrt{\alpha_t}x_{t-1} + \sqrt{1-\alpha_t}\cdot \epsilon
$$
同样，我们通过推导得到了不用直接一步步加噪，而是直接从原始x_0直接得到经过t步加噪后的x_t的表达式：
$$
q(x_t|x_{t-1})=\sqrt{\bar{\alpha_t}}x_{t-1} + \sqrt{1-\bar{\alpha_t}} \cdot \epsilon
$$




















































