## 高斯混合聚类
### 一、为什么需要它？
在 9.4.1 节的 $k$ 均值算法（$k$-means）中，存在两个明显的几何痛点：
1. **只能画“正圆球”**：$k$ 均值只看欧氏距离，隐含假设每个簇在各个方向上的方差都相同且无相关性；遇到拉长的斜椭球簇、或者大小悬殊的两个簇时，按欧氏距离一刀切很容易切歪
2. **“非黑即白”的硬分配（Hard Assignment）**：处于两个簇交界处的样本，强行 100% 划给其中一边会丢失不确定性信息

**核心直觉**：GMM 把每个簇升级成一团“带方向、可拉伸、有大有小的概率云（多元高斯分布）”——均值向量 $\boldsymbol{\mu}_i$ 决定云团中心，协方差矩阵 $\mathbf{\Sigma}_i$ 决定云团的胖瘦和倾斜角度，混合系数 $\alpha_i$ 决定这朵云占总样本的比例。样本不再靠“离谁近”站队，而是算“由哪朵云生成的后验概率最高”
### 二、严谨数学与维度追踪（严格对齐西瓜书符号）

先统一符号体系与维度（假设样本集 $D = \{\boldsymbol{x}_1, \boldsymbol{x}_2, \dots, \boldsymbol{x}_m\}$ 包含 $m$ 个样本，特征维度为 $n$，预设混合成分/簇个数为 $k$）：

| 符号 | 含义 | 数学属性 / 张量维度 (Shape) |
| --- | --- | --- |
| $\boldsymbol{x}_j$ | 第 $j$ 个训练样本（$1 \le j \le m$） | $n$ 维列向量，`(n, 1)` |
| $\boldsymbol{\mu}_i$ | 第 $i$ 个高斯混合成分的均值向量（$1 \le i \le k$） | $n$ 维列向量，`(n, 1)` |
| $\mathbf{\Sigma}_i$ | 第 $i$ 个高斯混合成分的协方差矩阵 | $n \times n$ 对称正定矩阵，`(n, n)` |
| $\alpha_i$ | 第 $i$ 个高斯混合成分的**混合系数**（Mixture Coefficient） | 标量，满足 $\alpha_i > 0$ 且 $\sum_{i=1}^k \alpha_i = 1$ |
| $z_j$ | **隐变量**（Latent Variable），表示生成样本 $\boldsymbol{x}_j$ 的成分编号 | 离散随机变量，$z_j \in \{1, 2, \dots, k\}$ |
| $\gamma_{ji}$ | 样本 $\boldsymbol{x}_j$ 由第 $i$ 个成分生成的后验概率 $p_{\mathcal{M}}(z_j = i \mid \boldsymbol{x}_j)$ | 标量，全体构成后验概率矩阵 $\mathbf{\Gamma}$，`(m, k)` |
| $\lambda_j$ | 样本 $\boldsymbol{x}_j$ 最终划分到的簇标记 | 标量，$\lambda_j \in \{1, 2, \dots, k\}$ |

#### 1. 概率生成模型定义（式 9.28 ~ 9.31）

* **多元高斯分布密度函数（式 9.28）**：
$$p(\boldsymbol{x} \mid \boldsymbol{\mu}, \mathbf{\Sigma}) = \frac{1}{(2\pi)^{\frac{n}{2}} \vert{}\mathbf{\Sigma}\vert{}^{\frac{1}{2}}} \exp\left( -\frac{1}{2} (\boldsymbol{x} - \boldsymbol{\mu})^{\mathrm{T}} \mathbf{\Sigma}^{-1} (\boldsymbol{x} - \boldsymbol{\mu}) \right)$$
*维度追踪*：$(\boldsymbol{x} - \boldsymbol{\mu})^{\mathrm{T}}$ 为 `(1, n)`，$\mathbf{\Sigma}^{-1}$ 为 `(n, n)`，$(\boldsymbol{x} - \boldsymbol{\mu})$ 为 `(n, 1)`，相乘得到 `(1, 1)` 标量（即**马氏距离的平方**）；$\vert{}\mathbf{\Sigma}\vert{}$ 是协方差矩阵的行列式（标量），作为归一化常数保证密度积分为 1
* **高斯混合分布（式 9.29）**：由 $k$ 个高斯成分加权叠加而成：
$$p_{\mathcal{M}}(\boldsymbol{x}) = \sum_{i=1}^{k} \alpha_i \cdot p(\boldsymbol{x} \mid \boldsymbol{\mu}_i, \mathbf{\Sigma}_i)$$
样本生成视角：先按先验概率 $P(z_j = i) = \alpha_i$ 抽一个高斯成分 $i$，再从该成分 $p(\boldsymbol{x} \mid \boldsymbol{\mu}_i, \mathbf{\Sigma}_i)$ 中采样得到 $\boldsymbol{x}_j$
* **后验概率计算（式 9.30，对应 EM 的 E 步）**：已知样本 $\boldsymbol{x}_j$，用贝叶斯定理反推它来自第 $i$ 个成分的概率：
$$\gamma_{ji} = p_{\mathcal{M}}(z_j = i \mid \boldsymbol{x}_j) = \frac{P(z_j = i) \cdot p_{\mathcal{M}}(\boldsymbol{x}_j \mid z_j = i)}{p_{\mathcal{M}}(\boldsymbol{x}_j)} = \frac{\alpha_i \cdot p(\boldsymbol{x}_j \mid \boldsymbol{\mu}_i, \mathbf{\Sigma}_i)}{\sum_{l=1}^{k} \alpha_l \cdot p(\boldsymbol{x}_j \mid \boldsymbol{\mu}_l, \mathbf{\Sigma}_l)}$$
* **最终簇划分规则（式 9.31）**：取后验概率矩阵 $\mathbf{\Gamma}$ 第 $j$ 行中最大元素对应的列号作为簇标记：
$$\lambda_j = \arg\max_{i \in \{1, 2, \dots, k\}} \gamma_{ji}$$

#### 2. 极大似然目标与三大参数完整无跳步推导（式 9.32 ~ 9.38）
给定训练集 $D$，欲估计全部未知参数 $\{(\alpha_i, \boldsymbol{\mu}_i, \mathbf{\Sigma}_i) \mid 1 \le i \le k\}$，写出对数似然函数（式 9.32）：
$$LL(D) = \ln \left( \prod_{j=1}^{m} p_{\mathcal{M}}(\boldsymbol{x}_j) \right) = \sum_{j=1}^{m} \ln \left( \sum_{i=1}^{k} \alpha_i \cdot p(\boldsymbol{x}_j \mid \boldsymbol{\mu}_i, \mathbf{\Sigma}_i) \right)$$
**痛点**：$\ln$ 里面套着 $\sum$，直接求偏导令其为 0 时，$\gamma_{ji}$ 本身又依赖于待求参数，无法一步解出闭式解；因此固定当前参数算出 $\gamma_{ji}$（E 步），再把 $\gamma_{ji}$ 当已知权重求参数闭式解（M 步）迭代求解下面逐一推导 M 步的三个更新公式：
##### （1）均值向量 $\boldsymbol{\mu}_i$ 的推导（式 9.33 → 式 9.34）

为避免求和下标冲突，将内层求和指标记为 $l$。对 $LL(D)$ 关于 $\boldsymbol{\mu}_i$ 求偏导（外层链式法则 $\frac{\mathrm{d}\ln u}{\mathrm{d}x} = \frac{1}{u}\frac{\mathrm{d}u}{\mathrm{d}x}$）：
$$\frac{\partial LL(D)}{\partial \boldsymbol{\mu}_i} = \sum_{j=1}^{m} \frac{1}{\sum_{l=1}^{k} \alpha_l \cdot p(\boldsymbol{x}_j \mid \boldsymbol{\mu}_l, \mathbf{\Sigma}_l)} \cdot \alpha_i \frac{\partial p(\boldsymbol{x}_j \mid \boldsymbol{\mu}_i, \mathbf{\Sigma}_i)}{\partial \boldsymbol{\mu}_i}$$
先求高斯密度对 $\boldsymbol{\mu}_i$ 的偏导；由于 $\mathbf{\Sigma}_i$ 对称，其逆矩阵 $\mathbf{\Sigma}_i^{-1}$ 也对称，利用二次型求导公式 $\frac{\partial (\boldsymbol{x}_j - \boldsymbol{\mu}_i)^{\mathrm{T}} \mathbf{\Sigma}_i^{-1} (\boldsymbol{x}_j - \boldsymbol{\mu}_i)}{\partial \boldsymbol{\mu}_i} = -2\mathbf{\Sigma}_i^{-1}(\boldsymbol{x}_j - \boldsymbol{\mu}_i)$：
$$\begin{aligned} \frac{\partial p(\boldsymbol{x}_j \mid \boldsymbol{\mu}_i, \mathbf{\Sigma}_i)}{\partial \boldsymbol{\mu}_i} &= p(\boldsymbol{x}_j \mid \boldsymbol{\mu}_i, \mathbf{\Sigma}_i) \cdot \frac{\partial}{\partial \boldsymbol{\mu}_i}\left[ -\frac{1}{2}(\boldsymbol{x}_j - \boldsymbol{\mu}_i)^{\mathrm{T}} \mathbf{\Sigma}_i^{-1} (\boldsymbol{x}_j - \boldsymbol{\mu}_i) \right] \\ &= p(\boldsymbol{x}_j \mid \boldsymbol{\mu}_i, \mathbf{\Sigma}_i) \cdot \mathbf{\Sigma}_i^{-1}(\boldsymbol{x}_j - \boldsymbol{\mu}_i) \end{aligned}$$
代回并令偏导等于零向量 $\boldsymbol{0}$：
$$\sum_{j=1}^{m} \frac{\alpha_i \cdot p(\boldsymbol{x}_j \mid \boldsymbol{\mu}_i, \mathbf{\Sigma}_i)}{\sum_{l=1}^{k} \alpha_l \cdot p(\boldsymbol{x}_j \mid \boldsymbol{\mu}_l, \mathbf{\Sigma}_l)} \cdot \mathbf{\Sigma}_i^{-1}(\boldsymbol{x}_j - \boldsymbol{\mu}_i) = \boldsymbol{0}$$
因为 $\mathbf{\Sigma}_i^{-1}$ 与求和下标 $j$ 无关且可逆，两边同时左乘 $\mathbf{\Sigma}_i$ 消去 $\mathbf{\Sigma}_i^{-1}$，得到教材**式 (9.33)**：
$$\sum_{j=1}^{m} \frac{\alpha_i \cdot p(\boldsymbol{x}_j \mid \boldsymbol{\mu}_i, \mathbf{\Sigma}_i)}{\sum_{l=1}^{k} \alpha_l \cdot p(\boldsymbol{x}_j \mid \boldsymbol{\mu}_l, \mathbf{\Sigma}_l)} (\boldsymbol{x}_j - \boldsymbol{\mu}_i) = \boldsymbol{0}$$
注意到分式正是后验概率 $\gamma_{ji}$，代入得 $\sum_{j=1}^{m} \gamma_{ji}(\boldsymbol{x}_j - \boldsymbol{\mu}_i) = \boldsymbol{0}$，展开移项即得**式 (9.34)**：
$$\boldsymbol{\mu}_i = \frac{\sum_{j=1}^{m} \gamma_{ji} \boldsymbol{x}_j}{\sum_{j=1}^{m} \gamma_{ji}}$$
*直观意义*：新均值就是所有样本以“属于该簇的后验概率 $\gamma_{ji}$”为权重的**加权平均**
##### （2）协方差矩阵 $\mathbf{\Sigma}_i$ 的推导（式 9.35）

对 $LL(D)$ 关于矩阵 $\mathbf{\Sigma}_i$ 求偏导：
$$\frac{\partial LL(D)}{\partial \mathbf{\Sigma}_i} = \sum_{j=1}^{m} \frac{\alpha_i}{\sum_{l=1}^{k} \alpha_l \cdot p(\boldsymbol{x}_j \mid \boldsymbol{\mu}_l, \mathbf{\Sigma}_l)} \cdot \frac{\partial p(\boldsymbol{x}_j \mid \boldsymbol{\mu}_i, \mathbf{\Sigma}_i)}{\partial \mathbf{\Sigma}_i}$$
利用对数求导恒等式 $\frac{\partial p}{\partial \mathbf{\Sigma}_i} = p \cdot \frac{\partial \ln p}{\partial \mathbf{\Sigma}_i}$，先写出对数密度：
$$\ln p(\boldsymbol{x}_j \mid \boldsymbol{\mu}_i, \mathbf{\Sigma}_i) = -\frac{n}{2}\ln(2\pi) - \frac{1}{2}\ln \vert{}\mathbf{\Sigma}_i\vert{} - \frac{1}{2}(\boldsymbol{x}_j - \boldsymbol{\mu}_i)^{\mathrm{T}} \mathbf{\Sigma}_i^{-1} (\boldsymbol{x}_j - \boldsymbol{\mu}_i)$$
引用两条矩阵微分公式（其中 $\mathbf{\Sigma}_i$ 对称，故 $(\mathbf{\Sigma}_i^{-1})^{\mathrm{T}} = \mathbf{\Sigma}_i^{-1}$）：
* $\frac{\partial \ln \vert{}\mathbf{X}\vert{}}{\partial \mathbf{X}} = (\mathbf{X}^{-1})^{\mathrm{T}} \implies \frac{\partial \ln \vert{}\mathbf{\Sigma}_i\vert{}}{\partial \mathbf{\Sigma}_i} = \mathbf{\Sigma}_i^{-1}$
* $\frac{\partial (\boldsymbol{a}^{\mathrm{T}} \mathbf{X}^{-1} \boldsymbol{b})}{\partial \mathbf{X}} = -\mathbf{X}^{-\mathrm{T}} \boldsymbol{a}\boldsymbol{b}^{\mathrm{T}} \mathbf{X}^{-\mathrm{T}} \implies \frac{\partial (\boldsymbol{x}_j - \boldsymbol{\mu}_i)^{\mathrm{T}} \mathbf{\Sigma}_i^{-1} (\boldsymbol{x}_j - \boldsymbol{\mu}_i)}{\partial \mathbf{\Sigma}_i} = -\mathbf{\Sigma}_i^{-1}(\boldsymbol{x}_j - \boldsymbol{\mu}_i)(\boldsymbol{x}_j - \boldsymbol{\mu}_i)^{\mathrm{T}}\mathbf{\Sigma}_i^{-1}$
两项合并得到：
$$\frac{\partial p(\boldsymbol{x}_j \mid \boldsymbol{\mu}_i, \mathbf{\Sigma}_i)}{\partial \mathbf{\Sigma}_i} = p(\boldsymbol{x}_j \mid \boldsymbol{\mu}_i, \mathbf{\Sigma}_i) \cdot \left[ -\frac{1}{2}\mathbf{\Sigma}_i^{-1} + \frac{1}{2}\mathbf{\Sigma}_i^{-1}(\boldsymbol{x}_j - \boldsymbol{\mu}_i)(\boldsymbol{x}_j - \boldsymbol{\mu}_i)^{\mathrm{T}}\mathbf{\Sigma}_i^{-1} \right]$$
代回 $\frac{\partial LL(D)}{\partial \mathbf{\Sigma}_i} = \mathbf{0}$，并把分式替换为 $\gamma_{ji}$：
$$\sum_{j=1}^{m} \gamma_{ji} \left[ -\frac{1}{2}\mathbf{\Sigma}_i^{-1} + \frac{1}{2}\mathbf{\Sigma}_i^{-1}(\boldsymbol{x}_j - \boldsymbol{\mu}_i)(\boldsymbol{x}_j - \boldsymbol{\mu}_i)^{\mathrm{T}}\mathbf{\Sigma}_i^{-1} \right] = \mathbf{0}$$
等式两边同乘 $2$，同时左乘 $\mathbf{\Sigma}_i$ 且右乘 $\mathbf{\Sigma}_i$（因为 $\mathbf{\Sigma}_i \mathbf{\Sigma}_i^{-1} = \mathbf{I}$）：
$$\sum_{j=1}^{m} \gamma_{ji} \left[ -\mathbf{\Sigma}_i + (\boldsymbol{x}_j - \boldsymbol{\mu}_i)(\boldsymbol{x}_j - \boldsymbol{\mu}_i)^{\mathrm{T}} \right] = \mathbf{0}$$
移项整理，即得**式 (9.35)**：
$$\mathbf{\Sigma}_i = \frac{\sum_{j=1}^{m} \gamma_{ji} (\boldsymbol{x}_j - \boldsymbol{\mu}_i)(\boldsymbol{x}_j - \boldsymbol{\mu}_i)^{\mathrm{T}}}{\sum_{j=1}^{m} \gamma_{ji}}$$
*维度追踪*：$(\boldsymbol{x}_j - \boldsymbol{\mu}_i)$ 为 `(n, 1)`，$(\boldsymbol{x}_j - \boldsymbol{\mu}_i)^{\mathrm{T}}$ 为 `(1, n)`，外积得到 `(n, n)` 矩阵，按标量 $\gamma_{ji}$ 加权平均后仍为 `(n, n)` 对称半正定矩阵
##### （3）混合系数 $\alpha_i$ 的推导（式 9.36 → 式 9.38）
最大化 $LL(D)$ 时，混合系数受等式约束 $\sum_{i=1}^{k} \alpha_i = 1$（以及 $\alpha_i \ge 0$），构造拉格朗日函数（**式 9.36**，其中 $\lambda$ 为拉格朗日乘子）：
$$L(D, \lambda) = LL(D) + \lambda \left( \sum_{i=1}^{k} \alpha_i - 1 \right)$$
对 $\alpha_i$ 求偏导并令其为 $0$，得**式 (9.37)**：
$$\frac{\partial L}{\partial \alpha_i} = \sum_{j=1}^{m} \frac{p(\boldsymbol{x}_j \mid \boldsymbol{\mu}_i, \mathbf{\Sigma}_i)}{\sum_{l=1}^{k} \alpha_l \cdot p(\boldsymbol{x}_j \mid \boldsymbol{\mu}_l, \mathbf{\Sigma}_l)} + \lambda = 0$$
两边同时乘以 $\alpha_i$，左侧分式再次凑出 $\gamma_{ji}$：
$$\sum_{j=1}^{m} \gamma_{ji} + \lambda \alpha_i = 0$$
对**所有 $k$ 个混合成分** $i = 1, 2, \dots, k$ 求和：
$$\sum_{i=1}^{k} \sum_{j=1}^{m} \gamma_{ji} + \lambda \sum_{i=1}^{k} \alpha_i = 0$$
交换求和顺序，利用“每个样本属于所有成分的后验概率之和必为 1”（$\sum_{i=1}^{k} \gamma_{ji} = 1$）以及 $\sum_{i=1}^{k} \alpha_i = 1$：
$$\sum_{j=1}^{m} \underbrace{\left(\sum_{i=1}^{k} \gamma_{ji}\right)}_{=1} + \lambda \cdot 1 = 0 \implies m + \lambda = 0 \implies \lambda = -m$$
将 $\lambda = -m$ 代回 $\sum_{j=1}^{m} \gamma_{ji} + \lambda \alpha_i = 0$，即得**式 (9.38)**：
$$\alpha_i = \frac{1}{m} \sum_{j=1}^{m} \gamma_{ji}$$
*直观意义*：每个成分的混合系数，就是所有样本属于该成分的**平均后验概率**
#### 3. 算法完整流程与西瓜数据集 4.0 实例（图 9.6）
对照教材图 9.6，GMM 聚类的运行骨架如下：
1. **初始化**（第 1 行）：初始化模型参数 $\{(\alpha_i, \boldsymbol{\mu}_i, \mathbf{\Sigma}_i) \mid 1 \le i \le k\}$。在西瓜数据集 4.0（$k=3$）的例子中，教材取 $\alpha_1 = \alpha_2 = \alpha_3 = \frac{1}{3}$，随机选 3 个样本 $\boldsymbol{x}_6, \boldsymbol{x}_{22}, \boldsymbol{x}_{27}$ 作为初始均值向量，协方差矩阵均初始化为对角阵 $\begin{pmatrix} 0.1 & 0.0 \\ 0.0 & 0.1 \end{pmatrix}$
2. **E 步**（第 3~5 行）：对每个样本 $j = 1, \dots, m$，用式 (9.30) 计算它由各成分生成的后验概率 $\gamma_{ji}$。例如第一轮对 $\boldsymbol{x}_1$ 算出 $\gamma_{11}=0.219, \gamma_{12}=0.404, \gamma_{13}=0.377$。
3. **M 步**（第 6~11 行）：对每个成分 $i = 1, \dots, k$，依次按式 (9.34)、(9.35)、(9.38) 计算新参数 $\boldsymbol{\mu}_i', \mathbf{\Sigma}_i', \alpha_i'$ 并覆盖旧参数
4. **循环与输出**（第 12~17 行）：重复 E 步和 M 步直至满足停止条件（如达到最大迭代轮数，或对数似然 $LL(D)$ 增长极小），最后按式 (9.31) 把每个样本划入后验概率最大的簇 $C_{\lambda_j}$

### 四、高频误区与工程/考试踩坑点
1. **协方差矩阵更新时要用“新均值 $\boldsymbol{\mu}_i'$”还是“旧均值 $\boldsymbol{\mu}_i$”？**
观察图 9.6 第 8 行，计算新协方差矩阵 $\mathbf{\Sigma}_i'$ 时使用的是第 7 行刚刚算出的新均值 $\boldsymbol{\mu}_i'$，而不是上一轮的旧均值 $\boldsymbol{\mu}_i$；这不是笔误——在 M 步中 $\mathbf{\Sigma}_i'$ 是与 $\boldsymbol{\mu}_i'$ 对应的同一轮极大似然估计量
2. **教材早期印刷勘误（考试推导必注意）**
在推导式 (9.38) 求 $\lambda = -m$ 时，西瓜书早期印刷写的是“两边同乘以 $\alpha_i$，对所有**样本**求和可知 $\lambda = -m$”，实际上式 (9.37) 已经对样本 $j$ 求过和了，这里是对所有**混合成分** $i=1,\dots,k$ 求和
3. **局部最优与协方差坍缩（Singularity）**
* EM 算法只能保证对数似然单调不减并收敛到**局部最优**，对初始均值极其敏感，工程中常先跑一遍 $k$-means 用其质心初始化 GMM 的 $\boldsymbol{\mu}_i$
* 若某个高斯成分恰好只“抓”到了 1 个样本点，该成分的协方差矩阵会趋近于零矩阵导致行列式 $\vert{}\mathbf{\Sigma}_i\vert{} \to 0$、密度冲向 $+\infty$（方差坍缩），因此在代码中必须在对角线上加微小正则项 $\epsilon \mathbf{I}$（如上面的 `1e-6 * np.eye(n)`）防止矩阵奇异
4. **$k$-means 与 GMM 的血缘关系，以及共同的“凸形簇”局限**
当强行规定所有高斯成分的协方差矩阵相等（$\mathbf{\Sigma}_i = \sigma^2 \mathbf{I}$）且把 E 步的软概率 $\gamma_{ji}$ 改成 0/1 硬分配时，GMM 就严格退化为 $k$-means；此外，虽然 GMM 能拟合任意角度的椭球簇，但它本质上仍只能产生**凸形簇（Convex Cluster）**，遇到月牙形、同心圆等非凸分布仍需交给 9.5 节的密度聚类（DBSCAN）

---

## 关于EM算法

**先解惑再拆局限**：第 7 章（贝叶斯）和第 9 章（高斯混合聚类）都出现 EM 算法，是因为 **EM 不是某个具体模型，而是一套专门对付“含隐变量 $Z$ 的极大似然估计”的通用优化框架**——第 7 章里隐变量是“缺失的属性”（比如脱落的西瓜根蒂），第 9 章里隐变量是“样本到底属于哪个簇”，本质完全一样；而它“左脚踩右脚”的交替爬坡机制虽然巧妙，却天生带有 **5 个核心局限性**
### 一、局限 1：极易陷入“局部最优”或“鞍点”，对初始值极其敏感（考试最爱考！）

* **为什么会这样？**
你在笔记里学过，EM 算法通过琴生不等式保证：**每走完一轮 E+M，对数似然 $LL(\Theta \mid X)$ 绝对不会下降（单调不降）**，这听起来是好事，但反过来想就是——**它是个“只准上山、绝不下山”的盲人爬山者**

目标函数 $LL(\Theta \mid X)$ 在参数空间里通常不是一座平滑的独峰，而是连绵起伏、布满小土坡的山脉；你一开始把 EM 扔在哪个山脚（初始值 $\Theta^{(0)}$），它就只能闷头爬上离自己最近的那座小山头，哪怕隔壁就是珠穆朗玛峰，因为中间隔着山谷（需要先下降再上升），它也绝对跨不过去

* **最极端的翻车现场（对称陷阱）**：
就像你笔记里写过的例子：如果猜男女身高时把初始均值设成一样（$\mu_{\text{女}}^{(0)} = 168, \mu_{\text{男}}^{(0)} = 168$），或者病毒例子里设 $p_A^{(0)} = 0.5, p_B^{(0)} = 0.5$，那么 E 步算出来两边永远是 50% vs 50%，M 步算出来的平均值永远相等，算法直接**原地卡死**，彻底分不开
* **工程解法**：打破对称、换多组不同的随机初始值多跑几次，最后挑对数似然 $LL$ 最大的那次结果；在 GMM 中常先用 $k$-means 跑出中心点当作 EM 的初值 `[资料外补充]`

### 二、局限 2：遇到复杂模型时，E 步根本“算不出来”（直接催生了第 14 章的变分推断）

* **为什么会这样？**
EM 算法能“左脚踩右脚”的前提是：**E 步必须能精确算出隐变量的后验分布 $P(Z \mid X, \Theta^{(t)})$**
在简单的 GMM 或抛硬币/病毒例子里，隐变量 $Z$ 只有寥寥几个离散取值（比如 A/B 两种病毒，或 $k=3$ 个簇），用贝叶斯公式把分母加起来轻而易举
但正如西瓜书第 14.5.2 节指出的：**在现实的复杂概率图模型中，隐变量 $Z$ 往往有很多个且互相纠缠**，分母 $\sum_Z P(X, Z \mid \Theta)$ 的求和项数会随着隐变量个数**指数级爆炸**（连续变量更是变成算不出来的高维积分），导致 E 步直接瘫痪
* **后续演进**：当 E 步算不动时，就需要请出第 14 章的近似推断方法——用变分推断（Variational Inference）找一个简单分布 $q(Z)$ 去逼近真实的后验分布，或者用 **MCMC / 吉布斯采样**去抽样近似
### 三、局限 3：收敛速度可能很慢（“锯齿形”挪步）`[资料外补充]`

* **为什么会这样？**
西瓜书 7.6 节边注点出了一个非常深刻的几何本质：**EM 算法可以看作“坐标上升/下降法（Coordinate Descent/Ascent）”**——也就是每次只固定一个方向、沿着另一个坐标轴走一步（固定参数算隐变量，再固定隐变量算参数）
当**数据缺失比例很高**，或者**不同簇之间严重重叠**时，左右脚互相牵制得非常厉害：E 步不敢把概率分得太极端，导致 M 步参数只能挪动一小步；M 步挪得少，下一轮 E 步变化也极小；于是算法会在山脊附近走成细密的“之字形”，迭代几百轮才能勉强收敛（数学上属于一阶线性收敛，远不如牛顿法等二阶方法快）

### 四、局限 4：继承了“极大似然估计（MLE）”的两大老毛病

EM 本质上还是在做极大似然估计，所以 7.2 节里 MLE 的软肋，EM 一个不落地全继承了：

1. **高度依赖“先验分布形状”猜得对不对**：
你在 7.2 节笔记里总结得很精准——MLE 准不准，全看你假设的概率分布对不对；如果真实数据根本不是高斯分布（比如月牙形、双峰偏态分布），哪怕 EM 完美收敛到了全局最优，拟合出来的模型也是严重失真的
2. **容易过拟合与“方差坍缩（Singularity）”** `[资料外补充]`：
以 GMM 为例，因为纯 MLE 只追求让训练集的似然值越大越好、不加任何惩罚约束，万一某个高斯成分刚好把中心 $\boldsymbol{\mu}_i$ 死死套在某 1 个样本点上，然后把方差 $\mathbf{\Sigma}_i$ 无限缩小趋近于 $0$，这个点处的概率密度就会冲向 $+\infty$，导致整个对数似然直接飙到 $+\infty$、模型彻底崩坏
* **解法**：给协方差矩阵加微小正则项（防止变成 0），或者引入先验分布，把极大似然升级为最大后验估计（MAP）或全贝叶斯推断

### 五、局限 5：无法自动确定模型结构（如簇个数 $k$）`[资料外补充]`

* **为什么会这样？**
EM 只能在你**提前定好框架**（比如告诉它“有 2 种病毒”或“分 $k=3$ 个簇”）的前提下，去拟合里面的参数 $\Theta$；如果你试图直接用 EM 算出来的对数似然 $LL$ 去挑 $k$ 值，会发现 **$k$ 越大、对数似然永远越高**（极端情况是每个样本自己占一个高斯分布，似然最大但毫无意义）
* **解法**：必须借助外部模型选择准则，比如你第 7.5 节笔记里提到的 **AIC / BIC 评分准则**（在似然后面减去模型复杂度惩罚项）来决定 $k$ 的大小

### 一张表收尾（期末简答/辨析直接背）

| EM 算法的局限性 | 一句话本质原因（为什么） | 常见补救方案 |
| --- | --- | --- |
| **易陷局部最优 / 对初值敏感** | 只能单调爬坡（$LL$ 不降），无法跨过山谷；对称初值会卡死 | 随机多初值重跑取最大 $LL$；用 $k$-means 预初始化 |
| **复杂模型下 E 步算不动** | 隐变量维度高/依赖复杂时，精确后验分布引发指数级求和或难解积分 | 改用近似推断（变分推断、MCMC 采样） |
| **收敛速度慢** | 本质是坐标交替优化，数据重叠/缺失多时步子迈得极小 | 结合梯度/拟牛顿法加速，或设置合理的早停阈值 |
| **依赖分布假设 & 方差坍缩** | 本质仍是极大似然估计（MLE），假设错则全歪，无约束易过拟合到单点 | 协方差加正则项，或引入先验改用 MAP / 贝叶斯学习 |
| **不能自动确定隐状态数 $k$** | 只优化参数 $\Theta$，$k$ 越大似然单调越高 | 结合 AIC / BIC 准则或交叉验证选择 $k$ |

---



### 一、为什么需要密度聚类？（痛点与直觉）
在 9.4 节学过的原型聚类（$k$ 均值、LVQ、高斯混合聚类）依赖“样本离哪个中心原型更近/概率更高”，存在三个绕不开的局限：

1. **只能产生“凸聚类（Convex Clustering）”**：面对月牙形、环形等非凸结构时会被强行切歪
2. **大小悬殊的簇容易切错**：哪怕每个簇本身都是凸簇（如南瓜书图 9-1 左图），只要中间某个簇太大、它的外围样本离旁边小簇的中心更近，$k$ 均值就会把大簇边缘硬生生划给邻居
3. **必须预设簇数 $k$，且缺乏噪声过滤机制**：离群点也会被强行塞进某个簇，甚至把中心点拉偏 `[资料外补充]`

**核心直觉** `[资料外补充]`：把数据点想象成地图上的居民。我们规定“半径 $\epsilon$ 范围内至少住着 $MinPts$ 个人，就算热闹街区”；只要你能从一处热闹街区出发，一步步（每步距离 $\le \epsilon$）跳到另一处热闹街区，这片连起来的区域就属于同一座城市（同一个簇）；至于荒漠里零星几间连不到街区的小木屋，直接打上噪声（noise）标签，不勉强分入任何城市


### 二、严谨定义与符号体系（对齐西瓜书 9.5 节）
设数据集 $D = \{\boldsymbol{x}_1, \boldsymbol{x}_2, \dots, \boldsymbol{x}_m\}$ 包含 $m$ 个样本，每个样本 $\boldsymbol{x}_j$ 为特征向量；本节距离函数 $\text{dist}(\cdot, \cdot)$ 默认取欧氏距离（Euclidean Distance），并给定一组**邻域（neighborhood）参数** $(\epsilon, MinPts)$，其中 $\epsilon > 0$ 为半径阈值（标量），$MinPts$ 为最小样本数阈值（正整数）

#### 1. 五个递进的核心概念
* **$\epsilon$-邻域（$\epsilon$-neighborhood）**：对样本 $\boldsymbol{x}_j \in D$，其 $\epsilon$-邻域定义为到它的距离**不大于** $\epsilon$ 的样本集合：
$$N_{\epsilon}(\boldsymbol{x}_j) = \{\boldsymbol{x}_i \in D \mid \text{dist}(\boldsymbol{x}_i, \boldsymbol{x}_j) \le \epsilon\}$$
其中 $\vert{} \cdot \vert{}$ 在下文中表示集合的元素个数。注意：因为 $\text{dist}(\boldsymbol{x}_j, \boldsymbol{x}_j) = 0 \le \epsilon$，所以 $N_{\epsilon}(\boldsymbol{x}_j)$ **一定包含 $\boldsymbol{x}_j$ 自身**
* **核心对象（core object）**：若 $\boldsymbol{x}_j$ 的 $\epsilon$-邻域至少包含 $MinPts$ 个样本，即：
$$\vert{}N_{\epsilon}(\boldsymbol{x}_j)\vert{} \ge MinPts$$

则称 $\boldsymbol{x}_j$ 是一个核心对象

* **密度直达（directly density-reachable）**：若 $\boldsymbol{x}_j \in N_{\epsilon}(\boldsymbol{x}_i)$（即 $\boldsymbol{x}_j$ 位于 $\boldsymbol{x}_i$ 的 $\epsilon$-邻域中），**且** $\boldsymbol{x}_i$ 是核心对象，则称 $\boldsymbol{x}_j$ 由 $\boldsymbol{x}_i$ **密度直达**
* **密度可达（density-reachable）**：对 $\boldsymbol{x}_i$ 与 $\boldsymbol{x}_j$，若存在样本序列 $\boldsymbol{p}_1, \boldsymbol{p}_2, \dots, \boldsymbol{p}_n$，其中 $\boldsymbol{p}_1 = \boldsymbol{x}_i$、$\boldsymbol{p}_n = \boldsymbol{x}_j$，且对于所有 $1 \le l \le n - 1$ 都有 $\boldsymbol{p}_{l+1}$ 由 $\boldsymbol{p}_l$ 密度直达，则称 $\boldsymbol{x}_j$ 由 $\boldsymbol{x}_i$ **密度可达**（注：教材中写作 $\boldsymbol{p}_{i+1}$ 由 $\boldsymbol{p}_i$ 密度直达，这里改用下标 $l$ 以避免与样本下标 $i$ 视觉混淆）
* **密度相连（density-connected）**：对 $\boldsymbol{x}_i$ 与 $\boldsymbol{x}_j$，若存在样本 $\boldsymbol{x}_k \in D$，使得 $\boldsymbol{x}_i$ 与 $\boldsymbol{x}_j$ **均由 $\boldsymbol{x}_k$ 密度可达**，则称 $\boldsymbol{x}_i$ 与 $\boldsymbol{x}_j$ **密度相连**

对照教材图 9.8（$MinPts = 3$）的关系示意图：

```text
     [ x1 ]  ──(半径 ε 内 ≥ 3 点，核心对象)──>  [ x2 ]
   (核心对象)         密度直达                  (核心对象)
                                                   │
                                                   ▼  密度直达
   [ x3 ]  <──(由核心对象出发的链式密度直达)──  [ ... ]  ──>  [ x4 ]
  (非核心)                                                   (非核心)
   └────────────── x3 与 x4 均由共同核心对象密度可达 ──────────────┘
                        ⟹  x3 与 x4 密度相连

```

(注：若 $MinPts = 3$，当 $\boldsymbol{x}_3$ 仅位于某核心对象边缘、自己邻域内不足 3 个点时，它是非核心/边界样本，但它依然可以由核心对象密度直达或密度可达；若另一个非核心点 $\boldsymbol{x}_4$ 也由同一个核心对象密度可达，则 $\boldsymbol{x}_3$ 与 $\boldsymbol{x}_4$ 密度相连)

#### 2. 三种密度关系的性质对比（高频选择题考点）
| 关系名称 | 对端点是否为核心对象的要求 | 对称性（$A$ 对 $B \iff B$ 对 $A$） | 直递性 / 传递性（$A\to B, B\to C \implies A\to C$） |
| --- | --- | --- | --- |
| **密度直达** | 起点**必须**是核心对象；终点不一定 | 通常**不对称**（仅当两端均为核心对象时才对称） | 不满足 `[资料外补充]` |
| **密度可达** | 起点与所有中间点**必须**是核心对象；终点不一定 | 通常**不对称**（仅当两端均为核心对象时才对称） | **满足**直递性 |
| **密度相连** | 两端均**不要求**是核心对象 | **满足**对称性 | 一般不满足 `[资料外补充]` |

> 关键点拆解：为什么密度直达和密度可达一般不对称？因为 $\epsilon$-邻域本身虽然对称（$\boldsymbol{x}_j \in N_\epsilon(\boldsymbol{x}_i) \iff \boldsymbol{x}_i \in N_\epsilon(\boldsymbol{x}_j)$），但定义额外卡死了“出发点必须是核心对象”；一旦终点 $\boldsymbol{x}_j$ 不是核心对象，就无法反过来直达或可达出发点；但若两端都是核心对象，关系就恢复对称

#### 3. “簇”与“噪声”的形式化定义
DBSCAN 将**簇（cluster）**定义为：由密度可达关系导出的**最大的密度相连样本集合**

给定 $(\epsilon, MinPts)$，簇 $C \subseteq D$ 是满足以下两条性质的非空样本子集：

* **连接性（connectivity）**：
$$\boldsymbol{x}_i \in C,\; \boldsymbol{x}_j \in C \implies \boldsymbol{x}_i \text{ 与 } \boldsymbol{x}_j \text{ 密度相连} \qquad (9.39)$$
* **最大性（maximality）**：
$$\boldsymbol{x}_i \in C,\; \boldsymbol{x}_j \text{ 由 } \boldsymbol{x}_i \text{ 密度可达} \implies \boldsymbol{x}_j \in C \qquad (9.40)$$
不在任何簇中的样本，被认定为**噪声（noise）或异常（anomaly）样本**，教材接着给出一个非常关键的构造性结论：**只要 $\boldsymbol{x}$ 是核心对象，由 $\boldsymbol{x}$ 密度可达的所有样本构成的集合 $X = \{\boldsymbol{x}' \in D \mid \boldsymbol{x}' \text{ 由 } \boldsymbol{x} \text{ 密度可达}\}$，就一定同时满足连接性与最大性**（这也是教材课后习题 9.5 要证明的结论）

#### 4. DBSCAN 算法流程逐行解析（对照图 9.9 与南瓜书 9.5.2）
算法符号说明：$\Omega$ 为核心对象集合，$\Gamma$ 为尚未访问的样本集合，$\Gamma_{old}$ 为生成当前簇之前 $\Gamma$ 的快照，$Q$ 为先进先出（FIFO）队列，$\boldsymbol{o}$ 为本轮随机抽取的种子核心对象，$\boldsymbol{q}$ 为队首出队样本，$\Delta$ 为 $\boldsymbol{q}$ 的邻域中尚未访问的样本集合，符号“$\setminus$”表示集合求差（例如 $\{a,b,c,d,e,f\} \setminus \{a,d,f,g,h\} = \{b,c,e\}$，即从左集合中删掉右集合也有的元素）

整个算法本质上就是“先找所有核心对象，再循环做广度优先搜索（BFS）”：

1. **第 1~7 行（筛选核心对象）**：遍历 $j = 1, 2, \dots, m$，算出 $N_\epsilon(\boldsymbol{x}_j)$；只要 $\vert{}N_\epsilon(\boldsymbol{x}_j)\vert{} \ge MinPts$，就把 $\boldsymbol{x}_j$ 加入核心对象集合 $\Omega$。
2. **第 8~9 行（初始化）**：簇计数器 $k = 0$，未访问样本集合 $\Gamma = D$
3. **第 10~24 行（逐簇生长，直到 $\Omega = \emptyset$）**：
* **第 11~13 行**：备份 $\Gamma_{old} = \Gamma$；从 $\Omega$ 中任选一个核心对象 $\boldsymbol{o}$ 作为“种子”（seed），初始化队列 $Q = \langle \boldsymbol{o} \rangle$，并把 $\boldsymbol{o}$ 从 $\Gamma$ 中移除（$\Gamma = \Gamma \setminus \{\boldsymbol{o}\}$）
* **第 14~21 行（BFS 内层循环）**：只要 $Q \neq \emptyset$，取出队首样本 $\boldsymbol{q}$；检查第 16 行 $\vert{}N_\epsilon(\boldsymbol{q})\vert{} \ge MinPts$——
* 第一次循环时 $\boldsymbol{q} = \boldsymbol{o}$ 必为核心对象，因此条件**一定为真**，会将其所有未访问邻域样本 $\Delta = N_\epsilon(\boldsymbol{q}) \cap \Gamma$ 加入队列 $Q$，并立刻从 $\Gamma$ 中划走（$\Gamma = \Gamma \setminus \Delta$）
* 后续出队的样本若仍是核心对象，就继续向外“滚雪球”；若是非核心对象（边界点），则只留在当前簇里，不再向外扩展
* **第 22~23 行（结账成簇）**：$Q$ 为空说明本簇已扩无可扩。令 $k = k + 1$，前后两次未访问集合之差就是新生成的簇 $C_k = \Gamma_{old} \setminus \Gamma$，再把该簇里的核心对象从待访问核心集合剔除（$\Omega = \Omega \setminus C_k$）
4. **输出**：簇划分 $\mathcal{C} = \{C_1, C_2, \dots, C_k\}$

**教材算例（表 9.1 西瓜数据集 4.0）**：取 $\epsilon = 0.11, MinPts = 5$ 时，DBSCAN 在 30 个二维样本上找出的核心对象集合为：
$$\Omega = \{\boldsymbol{x}_3, \boldsymbol{x}_5, \boldsymbol{x}_6, \boldsymbol{x}_8, \boldsymbol{x}_9, \boldsymbol{x}_{13}, \boldsymbol{x}_{14}, \boldsymbol{x}_{18}, \boldsymbol{x}_{19}, \boldsymbol{x}_{24}, \boldsymbol{x}_{25}, \boldsymbol{x}_{28}, \boldsymbol{x}_{29}\}$$
接着从 $\Omega$ 中任选种子（如 $\boldsymbol{x}_8$）开始执行上述 BFS 流程即可依次切分出各个聚类簇

### 四、高频误区与考试踩坑点（Gotchas）
1. **算 $\vert{}N_\epsilon(\boldsymbol{x}_j)\vert{}$ 时漏掉样本自身**：根据定义 $N_\epsilon(\boldsymbol{x}_j) = \{\boldsymbol{x}_i \in D \mid \text{dist}(\boldsymbol{x}_i, \boldsymbol{x}_j) \le \epsilon\}$，自己到自己的距离为 $0 \le \epsilon$，一定算在内。所以若题目设 $MinPts = 5$，手算时是指“除它自己外，半径 $\epsilon$ 内至少还有 4 个别的样本”（且恰好距离等于 $\epsilon$ 也算在邻域内）
2. **混淆“非对称”的边界条件**：本科考试极爱考判断/选择——“若 $\boldsymbol{x}_j$ 由 $\boldsymbol{x}_i$ 密度直达，则 $\boldsymbol{x}_i$ 也由 $\boldsymbol{x}_j$ 密度直达”（错！除非题目明确给出 $\boldsymbol{x}_j$ 也是核心对象）；“密度相连满足对称性”（**对！**）
3. **边界点归属不唯一 & 对密度不均敏感** `[资料外补充]`：
* 虽然核心对象所在的簇骨架很稳定，但如果某个非核心点（边界点）同时落在两个不同簇核心对象的 $\epsilon$-邻域内，按图 9.9 算法会“先到先得”，结果可能受核心对象抽取顺序影响
* DBSCAN 虽无需指定簇数 $k$，但需要人为设置全局统一的 $(\epsilon, MinPts)$；如果数据集中同时存在“非常密集的簇”和“比较稀疏的簇”，同一组阈值很难兼顾（$\epsilon$ 设小了稀疏簇会被误判为噪声，设大了密集簇又容易粘连成一团）

## 层级聚类
### 一、先看具象画面：层次聚类到底在干嘛？
想象班上有 30 位同学，你想把大家分成小组，但一时拿不准到底分 4 组、5 组还是 7 组更好

层次聚类提供了两种画“组织架构树”的思路：

* **自底向上（聚合策略）**，代表算法 **AGNES**（AGglomerative NESting）：一开始 30 个人各算 1 个单人小队；每次找出关系最铁（距离最近）的两个小队合并成一个大队，接着继续两两合并，直到全班融成 1 个大集体（或者合到你指定的 $k$ 个队停手）
* **自顶向下（分拆策略）**，代表算法 **DIANA**（9.7 节提及）：反过来，先把全班当 1 个大团，再一步步把内部差异最大的团往外拆

**最爽的地方在于“一刀两断”**：只要 AGNES 从头合到尾（$k = 1$），就会留下一张完整的合并记录树（**树状图**）你事后想分 7 组就在树腰靠下横切一刀，想分 4 组就把刀往上挪一挪再切一刀，不用重跑算法

### 二、核心数学与算法拆解（对齐西瓜书 9.6 节）

#### 1. 怎么量“两个小队”之间的距离？（式 9.41 ~ 9.43）
以前 9.3 节算的是**点到点**的距离 $\text{dist}(\boldsymbol{x}, \boldsymbol{z})$；而 AGNES 合并到一半时，面对的是**两个样本集合（簇）** $C_i$ 和 $C_j$，因此需要定义**集合与集合之间的距离**（注：数学上衡量两个集合的距离也常使用**豪斯多夫距离 Hausdorff distance**，见教材边注与习题 9.2）

教材给出三种最常用的定义，不妨用“两个旅行团之间有多近”来直观记忆：

| 距离名称 | 数学公式（对齐教材编号） | 对应的 AGNES 算法名 | 具象画面（旅行团类比） `[资料外补充]` |
| --- | --- | --- | --- |
| **最小距离** | $d_{\min}(C_i, C_j) = \min\limits_{\boldsymbol{x} \in C_i,\, \boldsymbol{z} \in C_j} \text{dist}(\boldsymbol{x}, \boldsymbol{z}) \quad (9.41)$ | **单链接**（single-linkage） | **“看最亲的俩人”**：两团里各自站得**最近**的那一对团员有多远，就算两团有多远。 |
| **最大距离** | $d_{\max}(C_i, C_j) = \max\limits_{\boldsymbol{x} \in C_i,\, \boldsymbol{z} \in C_j} \text{dist}(\boldsymbol{x}, \boldsymbol{z}) \quad (9.42)$ | **全链接**（complete-linkage） | **“看最疏的俩人”**：两团里各自站得**最远**的那一对团员有多远，才算两团有多远。 |
| **平均距离** | $d_{\text{avg}}(C_i, C_j) = \dfrac{1}{\vert{}C_i\vert{}\vert{}C_j\vert{}} \sum\limits_{\boldsymbol{x} \in C_i} \sum\limits_{\boldsymbol{z} \in C_j} \text{dist}(\boldsymbol{x}, \boldsymbol{z}) \quad (9.43)$ | **均链接**（average-linkage） | **“全员握手算均值”**：把两团所有人两两配对量距离，再除以总配对数 $\vert{}C_i\vert{}\vert{}C_j\vert{}$ 取平均。

符号说明：$\boldsymbol{x} \in C_i$、$\boldsymbol{z} \in C_j$ 分别是簇 $C_i$ 与 $C_j$ 中的样本向量；$\vert{}C_i\vert{}$、$\vert{}C_j\vert{}$ 分别是两个簇包含的样本个数；$\text{dist}(\boldsymbol{x}, \boldsymbol{z})$ 为两点间的距离（默认欧氏距离）

#### 2. AGNES 算法流程（图 9.11 逐行拆解）
假设数据集 $D = \{\boldsymbol{x}_1, \boldsymbol{x}_2, \dots, \boldsymbol{x}_m\}$，目标簇数为 $k$，维护一个对称的簇间距离矩阵 $M$（第 $i$ 行第 $j$ 列元素 $M(i, j)$ 表示簇 $C_i$ 与 $C_j$ 的距离）：

1. **自立门户（第 1~3 行）**：把每个样本单独设为 1 个初始簇，$C_j = \{\boldsymbol{x}_j\}\;(j=1,\dots,m)$
2. **填初始距离表（第 4~9 行）**：算出每对初始簇之间的距离 $M(i, j) = d(C_i, C_j)$，利用对称性令 $M(j, i) = M(i, j)$。设当前簇数 $q = m$（第 10 行）
3. **循环合并，直到 $q = k$（第 11~23 行）**：
* **找最近的一对（第 12 行）**：在距离矩阵 $M$ 中找出距离最小的两个不同簇 $C_{i^*}$ 和 $C_{j^*}$（约定编号 $i^* < j^*$）
* **吞并合体（第 13 行）**：把 $C_{j^*}$ 并入 $C_{i^*}$，即 $C_{i^*} = C_{i^*} \cup C_{j^*}$
* **删号重排（第 14~17 行）**：$C_{j^*}$ 已经没了，把排在它后面的簇 $C_{j^*+1}, \dots, C_q$ 依次往前挪一位重编号，并直接删掉距离矩阵 $M$ 的第 $j^*$ 行和第 $j^*$ 列（矩阵尺寸从 $q \times q$ 缩成 $(q-1)\times(q-1)$）
* **局部更新距离表（第 18~21 行）**：其他没参与合并的簇之间距离根本没变，只需重新计算新合体的 $C_{i^*}$ 到其他每个簇 $C_j$ 的距离，更新 $M$ 的第 $i^*$ 行和第 $i^*$ 列即可
* **计数减一（第 22 行）**：$q = q - 1$

4. **输出结果**：当 $q = k$ 时退出循环，输出最终簇划分 $\mathcal{C} = \{C_1, C_2, \dots, C_k\}$

#### 3. 看懂树状图（图 9.12 与图 9.13）

```text
簇间距离 (纵轴)
  0.7 ┤          ┌──────────────────┴──────────────────┐
      │          │                                     │
  0.4 ┤   ┌──────┴──────┐                       ┌──────┴──────┐   <-- 水平切一刀：切成 2 簇
      │   │             │                       │             │
  0.2 ┤ ┌─┴─┐       ┌───┴───┐               ┌───┴───┐       ┌─┴─┐ <-- 往下切一刀：切成 4 簇
      │ │   │       │       │               │       │       │   │
  0.0 ┴─┴───┴───────┴───────┴───────────────┴───────┴───────┴───┴──> 样本编号 (横轴)

```
* **横轴**：所有单个样本的编号；**纵轴**：合并时两个簇之间的距离（门框画得越高，说明这两个簇原本离得越远，是到了后期才勉强合在一起的）
* **切法**：在西瓜数据集 4.0 上采用最大距离 $d_{\max}$ 跑完树状图后，拿一条水平虚线**自下往上**逐步抬高切割位置，就可以依次得到 $k = 7, 6, 5, 4$ 等不同粒度的簇划分
### 四、高频考试考点与踩坑点（Gotchas）
1. **单链接（$d_{\min}$）vs 全链接（$d_{\max}$）的区别（对应课后习题 9.6，必考简答题）** `[资料外补充]`：
* **单链接（$d_{\min}$）**：容易出现“链式效应（chaining effect）”——只要两个大簇之间夹着一两个充当“桥梁”的噪声点，单链接就会顺着桥梁把两个本该分开的簇拉成一条长蛇；但好处是它能识别出某些细长/非凸形状的簇
* **全链接（$d_{\max}$）**：要求两簇里最远的点都得够近才肯合并，所以切出来的簇往往非常紧凑、接近球形（凸形），能避免链式效应；但缺点是对**离群异常点敏感**，一个偏远的噪声点会极大拉高 $d_{\max}$，导致本来该合并的簇迟迟合不起来
* **均链接（$d_{\text{avg}}$）**：折中方案，综合所有点，抗噪性和稳定性相对平衡
2. **“落子无悔”——不可回溯**：教材 9.7 节特别指出，AGNES 和 DIANA 一旦完成合并或分拆，就**不能回溯调整**（前期哪怕错合并了一步，后面也改不回来）；后续经典的改进算法如 **BIRCH**、**ROCK** 才解决了这个问题
3. **计算开销大** `[资料外补充]`：朴素 AGNES 需要维护 $m \times m$ 的距离矩阵，空间复杂度 $O(m^2)$，每合并一次查找最小元素，朴素实现时间复杂度高达 $O(m^3)$（用优先队列/堆优化可降到 $O(m^2 \log m)$），因此**不适合超大规模数据集**

                    