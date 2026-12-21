# 聚类
**无监督学习：训练数据的标签信息未知，通过对无标记数据的学习发现数据性质和规律**
## 聚类任务
在无监督学习中，最常使用的学习方法是聚类

聚类将数据集中的样本划分为若干个通常是不相交的子集，每个子集称为一个“簇”(cluster).

其中每个簇隐含潜在类别：类别对算法是事先未知的，通常类别语义由使用者定义

聚类既能作为一个单独过程，寻找数据的分布结构，也可作为分类等其他学习任务的前驱过程

## 性能度量
聚类的性能度量称为聚类的“有效性指标”：我们需要某种标准评估聚类结果好坏，同时以此作为优化目标

直观上理解好的聚类结果是：“簇内相似度高”和“簇间相似度低”
1. 外部指标：将聚类结果与参考模型比较
2. 内部指标：直接考察聚类结果而不利用任何外部模型


### 1. 需要这些公式的原因

1. **不能通过外部指标直接算准确率**
在监督分类里预测值和真实值直接比相等就行；在聚类里簇编号只是随便起的代号：即使算法输出的“1号簇、2号簇”和专家参考模型的“2号簇、1号簇”完全对应上了，逐个比编号准确率也是 0%；聚类簇数 $k$ 和参考模型的簇数 $s$ 通常还不相等
    * **破局直觉**：既然不能比“单个样本叫几号”，那就把样本**两两配对**，这就叫“达成共识”

2. **如何量化物以类聚**
我们只有样本的坐标和它们之间的距离 $\text{dist}(\cdot, \cdot)$（距离越大，相似度越低）
    * **破局直觉**：用**距离**来翻译“簇内紧、簇间疏”——同一簇里的点彼此距离越小越好，不同簇之间的距离越大越好，把“簇内距离”和“簇间距离”写成分数的分子和分母，就能用一个数值衡量聚类好坏

#### 板块 1：外部指标（External Index）—— 式 (9.1) ~ (9.7)
**1. 基础符号定义**

* $D = \{\boldsymbol{x}_1, \boldsymbol{x}_2, \dots, \boldsymbol{x}_m\}$：包含 $m$ 个样本的数据集，每个样本 $\boldsymbol{x}_i \in \mathbb{R}^n$ 是 $n$ 维特征向量

* $\mathcal{C} = \{C_1, C_2, \dots, C_k\}$：我们的聚类算法给出的 $k$ 个簇划分；$\boldsymbol{\lambda} = (\lambda_1, \lambda_2, \dots, \lambda_m)$ 是对应的簇标记向量（$\lambda_i \in \{1, \dots, k\}$ 表示样本 $\boldsymbol{x}_i$ 属于第几个簇）

* $\mathcal{C}^* = \{C_1^*, C_2^*, \dots, C_s^*\}$：参考模型（例如领域专家）给出的 $s$ 个簇划分（通常 $k \neq s$）；$\boldsymbol{\lambda}^* = (\lambda_1^*, \lambda_2^*, \dots, \lambda_m^*)$ 是其对应的簇标记向量

**2. 样本两两配对的四种情况：式 (9.1) ~ (9.4)**
我们从 $m$ 个样本里任取两个不同的样本组成无序对 $(\boldsymbol{x}_i, \boldsymbol{x}_j)$（用条件 $i < j$ 保证既不跟自己配对，也不把 $(\boldsymbol{x}_1, \boldsymbol{x}_2)$ 和 $(\boldsymbol{x}_2, \boldsymbol{x}_1)$ 重复算两次）集合命名中 **$S$ 代表 Same（同簇），$D$ 代表 Different（不同簇）**，第一个字母看聚类结果 $\mathcal{C}$，第二个字母看参考模型 $\mathcal{C}^*$：

$$a = \vert{}SS\vert{}, \quad SS = \{(\boldsymbol{x}_i, \boldsymbol{x}_j) \mid \lambda_i = \lambda_j, \; \lambda_i^* = \lambda_j^*, \; i < j\} \qquad (9.1)$$
$$b = \vert{}SD\vert{}, \quad SD = \{(\boldsymbol{x}_i, \boldsymbol{x}_j) \mid \lambda_i = \lambda_j, \; \lambda_i^* \neq \lambda_j^*, \; i < j\} \qquad (9.2)$$
$$c = \vert{}DS\vert{}, \quad DS = \{(\boldsymbol{x}_i, \boldsymbol{x}_j) \mid \lambda_i \neq \lambda_j, \; \lambda_i^* = \lambda_j^*, \; i < j\} \qquad (9.3)$$
$$d = \vert{}DD\vert{}, \quad DD = \{(\boldsymbol{x}_i, \boldsymbol{x}_j) \mid \lambda_i \neq \lambda_j, \; \lambda_i^* \neq \lambda_j^*, \; i < j\} \qquad (9.4)$$

其中 $\vert{} \cdot \vert{}$ 表示集合中元素的个数（基数）

* **为什么 $a + b + c + d = \frac{m(m-1)}{2}$？**
因为任意一个满足 $i < j$ 的样本对，必然且仅能落入上述四个互斥集合之一。遍历所有满足 $1 \le i < j \le m$ 的组合：

* 当 $i = 1$ 时，$j$ 可取 $2, 3, \dots, m$，共 $m - 1$ 个；
* 当 $i = 2$ 时，$j$ 可取 $3, 4, \dots, m$，共 $m - 2$ 个；
* ……
* 当 $i = m - 1$ 时，$j$ 只能取 $m$，共 $1$ 个
根据等差数列求和公式（或组合数 $\binom{m}{2}$）：
$$a + b + c + d = (m-1) + (m-2) + \dots + 1 = \frac{m(m-1)}{2}$$


**3. 三个常用外部指标的推导与直觉：式 (9.5) ~ (9.7)**
1. **Jaccard 系数（Jaccard Coefficient，简称 JC）—— 式 (9.5)**
$$\text{JC} = \frac{a}{a + b + c} \qquad (9.5)$$
**推导**：对于任意两个集合 $A$ 和 $B$，Jaccard 系数定义为交集大小除以并集大小，即 $\frac{\vert{}A \cap B\vert{}}{\vert{}A \cup B\vert{}}$
令 $A$ 为“在聚类结果 $\mathcal{C}$ 中同簇的样本对”，则 $A = SS \cup SD$；令 $B$ 为“在参考模型 $\mathcal{C}^*$ 中同簇的样本对”，则 $B = SS \cup DS$。因为 $SS, SD, DS$ 两两互不相交，所以：
$$A \cap B = SS, \qquad A \cup B = SS \cup SD \cup DS$$
直接代入即得：
$$\text{JC} = \frac{\vert{}A \cap B\vert{}}{\vert{}A \cup B\vert{}} = \frac{\vert{}SS\vert{}}{\vert{}SS\vert{} + \vert{}SD\vert{} + \vert{}DS\vert{}} = \frac{a}{a + b + c}$$
它衡量“聚类认为同簇”与“参考模型认为同簇”这两个集合的**重合度**（完全忽略 $d$）

2. **FM 指数（Fowlkes and Mallows Index，简称 FMI）—— 式 (9.6)**
$$\text{FMI} = \sqrt{\frac{a}{a + b} \cdot \frac{a}{a + c}} \qquad (9.6)$$
* $\frac{a}{a+b}$：在“聚类判定为同簇”的样本对（共 $a+b$ 对）中，参考模型也认可它们同簇的比例；类比监督学习里的**查准率（Precision）**
* $\frac{a}{a+c}$：在“参考模型判定为同簇”的样本对（共 $a+c$ 对）中，被聚类成功找出来的比例；类比监督学习里的**查全率（Recall）**

3. **Rand 指数（Rand Index，简称 RI）—— 式 (9.7)**
$$\text{RI} = \frac{2(a + d)}{m(m - 1)} \qquad (9.7)$$
**推导**：$a$ 是“双方都认为同簇”，$d$ 是“双方都认为不同簇”，所以 $a + d$ 就是**算法和参考模型达成一致的样本对总数**，除以总样本对数 $a + b + c + d = \frac{m(m-1)}{2}$：
$$\text{RI} = \frac{a + d}{a + b + c + d} = \frac{a + d}{\frac{m(m-1)}{2}} = \frac{2(a + d)}{m(m - 1)}$$
直觉上，它就是“样本对层面的一致率（准确率）”

> **外部指标共性**：$\text{JC}, \text{FMI}, \text{RI}$ 的取值范围全都在 $[0, 1]$ 区间，**值越大越好**（等于 1 时表示与参考模型划分完全一致）

#### 板块 2：内部指标（Internal Index）—— 式 (9.8) ~ (9.13)

**1. 四个基础距离积木：式 (9.8) ~ (9.11)**

聚类结果 $\mathcal{C} = \{C_1, C_2, \dots, C_k\}$

1. 设 $\text{dist}(\boldsymbol{x}_i, \boldsymbol{x}_j)$ 是两个样本间的距离
2. 簇 $C$ 的中心点（质心）定义为簇内所有样本特征向量的算术平均：
$$\boldsymbol{\mu} = \frac{1}{\vert{}C\vert{}} \sum_{1 \le i \le \vert{}C\vert{}} \boldsymbol{x}_i \in \mathbb{R}^n$$
（注：$\vert{}C\vert{}$ 是簇 $C$ 中的样本数量）基于此定义 4 个量：

* **簇内平均距离**（衡量簇的整体紧凑度）：
$$\text{avg}(C) = \frac{2}{\vert{}C\vert{}(\vert{}C\vert{}-1)} \sum_{1 \le i < j \le \vert{}C\vert{}} \text{dist}(\boldsymbol{x}_i, \boldsymbol{x}_j) \qquad (9.8)$$
**细节解释**：簇 $C$ 内共有 $\vert{}C\vert{}$ 个样本，两两无序配对共有 $\frac{\vert{}C\vert{}(\vert{}C\vert{}-1)}{2}$ 对；把所有样本对的距离加起来，再乘以配对总数的倒数 $\frac{2}{\vert{}C\vert{}(\vert{}C\vert{}-1)}$，就得到了平均距离

* **簇内最远距离 / 直径**（衡量簇的“最宽跨度”）：
$$\text{diam}(C) = \max_{1 \le i < j \le \vert{}C\vert{}} \text{dist}(\boldsymbol{x}_i, \boldsymbol{x}_j) \qquad (9.9)$$
取簇 $C$ 里相距最远的那两个样本的距离

* **簇间最近样本距离**（衡量两簇边界靠得有多近）：
$$d_{\min}(C_i, C_j) = \min_{\boldsymbol{x}_i \in C_i, \; \boldsymbol{x}_j \in C_j} \text{dist}(\boldsymbol{x}_i, \boldsymbol{x}_j) \qquad (9.10)$$
从簇 $C_i$ 挑一个点、从簇 $C_j$ 挑一个点，找距离最近的那一对

* **簇间中心点距离**（衡量两簇质心离得有多远）：
$$d_{\text{cen}}(C_i, C_j) = \text{dist}(\boldsymbol{\mu}_i, \boldsymbol{\mu}_j) \qquad (9.11)$$
直接算簇 $C_i$ 中心点 $\boldsymbol{\mu}_i$ 与簇 $C_j$ 中心点 $\boldsymbol{\mu}_j$ 之间的距离

**2. 两个常用内部指标拆解：式 (9.12) ~ (9.13)**

1. **DB 指数（Davies-Bouldin Index，简称 DBI）—— 式 (9.12)**
$$\text{DBI} = \frac{1}{k} \sum_{i=1}^{k} \max_{j \neq i} \left( \frac{\text{avg}(C_i) + \text{avg}(C_j)}{d_{\text{cen}}(C_i, C_j)} \right) \qquad (9.12)$$
**从里到外剥洋葱**：
1. **括号里的分数**：分子是簇 $C_i$ 和 $C_j$ 各自的簇内平均距离之和（越散越大），分母是两簇中心距（越近越小）；所以这个分数**衡量的是簇 $C_i$ 和 $C_j$ 混在一起的糟糕程度**（分数越大越糟）
2. **$\max_{j \neq i}$**：固定当前簇 $C_i$，遍历其他所有簇 $C_j$，找出跟 $C_i$ **最相似/最容易混淆的那个“最坏邻居”**，把它的糟糕分记在 $C_i$ 头上
3. **$\frac{1}{k} \sum_{i=1}^k$**：把所有 $k$ 个簇各自的“最坏情况”求平均

* **结论**：我们希望分子 $\text{avg}$ 越小越好、分母 $d_{\text{cen}}$ 越大越好，因此 **DBI 的值越小越好**

2. **Dunn 指数（Dunn Index，简称 DI）—— 式 (9.13)**
$$\text{DI} = \min_{1 \le i \le k} \left\{ \min_{j \neq i} \left( \frac{d_{\min}(C_i, C_j)}{\max_{1 \le l \le k} \text{diam}(C_l)} \right) \right\} \qquad (9.13)$$
**从里到外剥洋葱**：
1. **分母 $\max_{1 \le l \le k} \text{diam}(C_l)$**：先扫描全局 $k$ 个簇，找出直径最大的那个“最松散的簇”的直径（注意它是个全局常量，和外层的 $i, j$ 无关）
2. **分子 $d_{\min}(C_i, C_j)$**：任意两个不同簇 $C_i, C_j$ 之间的最近边界距离
3. **外层两重 $\min$**：遍历所有不同的簇对 $(C_i, C_j)$，找出**离得最近（最挤）的那一对簇**
4. 合起来看，其实等价于：
$$\text{DI} = \frac{\min_{i \neq j} d_{\min}(C_i, C_j)}{\max_{1 \le l \le k} \text{diam}(C_l)} = \frac{\text{全局最短的簇间距离}}{\text{全局最大的簇内直径}}$$
* **结论**：这是一套极其严格的“木桶短板”标准——连最挤的两簇之间都离得远、连最散的那个簇都很紧凑分数才高；因此 **DI 的值越大越好**

#### 9.2 节五大指标速查对比表

| 指标名称 | 类型 | 核心公式 | 取值范围与优劣方向 | 一句话物理意义 |
| --- | --- | --- | --- | --- |
| **JC** (Jaccard 系数) | 外部 | $\frac{a}{a+b+c}$ | $[0, 1]$，**越大越好** | 同簇样本对的交并比（不看 $d$） |
| **FMI** (FM 指数) | 外部 | $\sqrt{\frac{a}{a+b} \cdot \frac{a}{a+c}}$ | $[0, 1]$，**越大越好** | 两个非对称同簇概率的几何平均 |
| **RI** (Rand 指数) | 外部 | $\frac{2(a+d)}{m(m-1)}$ | $[0, 1]$，**越大越好** | 样本对层面的总体一致率 |
| **DBI** (DB 指数) | 内部 | $\frac{1}{k}\sum_{i=1}^k \max_{j \neq i}\frac{\text{avg}(C_i)+\text{avg}(C_j)}{d_{\text{cen}}(C_i, C_j)}$ | $[0, +\infty)$，**越小越好** | 各簇“最坏邻居”簇内/簇间比的均值 |
| **DI** (Dunn 指数) | 内部 | $\min_{i}\min_{j \neq i}\frac{d_{\min}(C_i, C_j)}{\max_l \text{diam}(C_l)}$ | $[0, +\infty)$，**越大越好** | 全局最短簇间距离 / 全局最大簇内直径 |

**带 $\max / \min$ 的极值型指标对离群点极度敏感，而带 $\text{avg}$ 的均值型指标具有稀释缓冲作用**

### 四、高频误区与考试踩坑点（Gotchas）

1. **把 $a, b, c, d$ 当成“样本个数”**
$a, b, c, d$ 统计的永远是**样本对的个数**，计算后第一件事务必验算 $a + b + c + d \stackrel{?}{=} \frac{m(m-1)}{2}$
2. **DBI 和 DI 的优劣方向记反**
死背容易混，直接看**分子是谁**：
* DBI 分子是簇内距离 $\text{avg}$，簇内距离越小越好 $\Rightarrow$ **DBI 越小越好**；
* DI 分子是簇间距离 $d_{\min}$，簇间距离越大越好 $\Rightarrow$ **DI 越大越好**
3. **为什么有了 RI 还要搞出 JC 和 FMI？**
当数据集被分成很多簇（比如 $k = 50$）时，任意挑两个样本，它们大概率本来就不在同一个簇里，这会导致 $d$（DD 的数量）极其庞大；此时哪怕聚类效果很烂，RI 也会因为分子分母都有巨大的 $d$ 而显得“虚高”（比如 0.95）;而 JC 和 FMI 干脆剔除了 $d$，对“到底有没有把同类聚到一起”更敏感
4. **单样本簇的边界坑**
观察式 (9.8) $\text{avg}(C) = \frac{2}{\vert{}C\vert{}(\vert{}C\vert{}-1)}\sum \text{dist}(\boldsymbol{x}_i, \boldsymbol{x}_j)$：如果某个簇里只有 1 个样本（$\vert{}C\vert{}=1$），分母会出现 $0$；工程实现中通常将其簇内平均距离和直径直接定义为 $0$

## 距离计算
### 一、为什么需要这一节？
1. **怎么才算一把“合格的尺子”？** 随便写个公式算出来的数，能当距离用吗？必须先定好数学规矩（四条基本性质）
2. **文字属性没法直接相减！** 密度 $0.697$ 和 $0.774$ 可以直接相减，但根蒂“蜷缩”和“稍蜷”、交通工具“飞机”和“火车”怎么相减？强行编成 $1, 2, 3$ 会凭空捏造出“火车离飞机比轮船近”的虚假大小关系
3. **几何距离有时违背人类直觉！** 在图像或语义检索里，“人”和“人马”很像，“马”和“人马”很像，但“人”和“马”根本不像——这直接打破了中学学过的“三角形两边之和大于第三边”

### 二、严谨数学推导与符号全解
设样本空间为 $n$ 维，两个样本分别为特征向量 $\boldsymbol{x}_i = (x_{i1}; x_{i2}; \dots; x_{in})$ 与 $\boldsymbol{x}_j = (x_{j1}; x_{j2}; \dots; x_{jn})$（分号表示列向量，$x_{iu}$ 表示样本 $\boldsymbol{x}_i$ 在第 $u$ 个属性上的取值）

#### 1. 距离度量（Distance Measure）的四条基本性质：式 (9.14) ~ (9.17)
一个函数 $\text{dist}(\cdot, \cdot)$ 要配得上“距离度量”这个称号，必须同时满足四条公理：

* **非负性**：$\text{dist}(\boldsymbol{x}_i, \boldsymbol{x}_j) \ge 0$ — 式 (9.14)（距离不能是负数）
* **同一性**：$\text{dist}(\boldsymbol{x}_i, \boldsymbol{x}_j) = 0$ 当且仅当 $\boldsymbol{x}_i = \boldsymbol{x}_j$ — 式 (9.15)（自己到自己距离为 0，不同点距离必大于 0）
* **对称性**：$\text{dist}(\boldsymbol{x}_i, \boldsymbol{x}_j) = \text{dist}(\boldsymbol{x}_j, \boldsymbol{x}_i)$ — 式 (9.16)（A 到 B 和 B 到 A 一样远）
* **直递性（三角不等式）**：$\text{dist}(\boldsymbol{x}_i, \boldsymbol{x}_j) \le \text{dist}(\boldsymbol{x}_i, \boldsymbol{x}_k) + \text{dist}(\boldsymbol{x}_k, \boldsymbol{x}_j)$ — 式 (9.17)（两点之间直线最短，绕道第三个点 $\boldsymbol{x}_k$ 不会更近）

#### 2. 闵可夫斯基距离（Minkowski Distance）家族：式 (9.18) ~ (9.20)

对于有序属性，最通用的距离公式是**闵可夫斯基距离**，它其实就是差向量 $\boldsymbol{x}_i - \boldsymbol{x}_j$ 的 **$L_p$ 范数（$L_p$ Norm）** $\Vert{}\boldsymbol{x}_i - \boldsymbol{x}_j\Vert{}_p$：
$$\text{dist}_{\text{mk}}(\boldsymbol{x}_i, \boldsymbol{x}_j) = \left( \sum_{u=1}^{n} \vert{}x_{iu} - x_{ju}\vert{}^p \right)^{\frac{1}{p}} \qquad (9.18)$$
其中 $p \ge 1$ 是控制距离形态的超参数，当 $p \ge 1$ 时式 (9.18) 严格满足上面四条距离性质

调动不同的 $p$ 值，就能衍生出机器学习里最常见的三种距离：

| $p$ 取值 | 距离名称 | 数学表达式 | 几何直觉 |
| --- | --- | --- | --- |
| $p = 1$ | **曼哈顿距离**| $$\text{dist}_{\text{man}}(\boldsymbol{x}_i, \boldsymbol{x}_j) = \Vert{}\boldsymbol{x}_i - \boldsymbol{x}_j\Vert{}_1 = \sum{u=1}^{n}$$ | $x_{iu} - x_{ju}$ |
| $p = 2$ | **欧氏距离**| $\text{dist}_{\text{ed}}(\boldsymbol{x}_i, \boldsymbol{x}_j) = \Vert{}\boldsymbol{x}_i - \boldsymbol{x}_j\Vert{}_2 = \sqrt{\sum_{u=1}^{n} \vert{}x_{iu} - x_{ju}\vert{}^2}$ (9.19) | 中学几何里两点之间的直线段长度 |
| $p \to +\infty$ | **切比雪夫距离**| $\text{dist}_{\text{che}}(\boldsymbol{x}_i, \boldsymbol{x}_j) = \max_{1 \le u \le n} \vert{}x_{iu} - x_{ju}\vert{}$ | 国际象棋里“国王”走一步能横、竖、斜走，只需看差得最大的那个维度

**严谨推导：为什么 $p \to +\infty$ 时闵可夫斯基距离会变成切比雪夫距离？**（对应课后习题 9.1）

1. 令 $M = \max_{1 \le u \le n} \vert{}x_{iu} - x_{ju}\vert{}$。若 $M = 0$，所有分量差都为 $0$，等式显然成立
2. 若 $M > 0$，把最大项 $M^p$ 从求和号里提取出来：
$$\left( \sum_{u=1}^{n} \vert{}x_{iu} - x_{ju}\vert{}^p \right)^{\frac{1}{p}} = \left( M^p \sum_{u=1}^{n} \left( \frac{\vert{}x_{iu} - x_{ju}\vert{}}{M} \right)^p \right)^{\frac{1}{p}} = M \cdot \left( \sum_{u=1}^{n} \left( \frac{\vert{}x_{iu} - x_{ju}\vert{}}{M} \right)^p \right)^{\frac{1}{p}}$$
3. 观察括号内的每一项 $\frac{\vert{}x_{iu} - x_{ju}\vert{}}{M}$：由于 $M$ 是最大值，所以**至少有一项等于 $1$**，其余所有项都落在 $[0, 1]$ 之间。因此整个求和项满足不等式：
$$1 \le \sum_{u=1}^{n} \left( \frac{\vert{}x_{iu} - x_{ju}\vert{}}{M} \right)^p \le n$$
4. 两边同时取 $\frac{1}{p}$ 次方（$p > 0$ 保持不等号方向不变）：
$$1^{\frac{1}{p}} \le \left( \sum_{u=1}^{n} \left( \frac{\vert{}x_{iu} - x_{ju}\vert{}}{M} \right)^p \right)^{\frac{1}{p}} \le n^{\frac{1}{p}}$$
5. 当 $p \to +\infty$ 时，左边恒为 $1$，右边 $\lim_{p \to +\infty} n^{\frac{1}{p}} = n^0 = 1$。由微积分**夹逼准则**，中间的极限必为 $1$，从而原式极限等于 $M \cdot 1 = \max_u \vert{}x_{iu} - x_{ju}\vert{}$

#### 3. 属性的正确分类 & 无序属性 VDM：式 (9.21)
写距离公式时，传统的“连续属性（continuous / numerical attribute） vs 离散属性（categorical / nominal attribute）”分法不够用，真正决定能不能用闵可夫斯基距离的是**属性上有没有定义“序”关系**：

* **有序属性（ordinal attribute）**：属性值之间有自然的大小远近（如连续数值，或者离散的 $\{1, 2, 3\}$，“1”离“2”比离“3”近）$\Rightarrow$ **直接用闵可夫斯基距离**。
* **无序属性（non-ordinal attribute）**：属性值之间纯属并列名称（如 $\{\text{飞机}, \text{火车}, \text{轮船}\}$），不能直接相减 $\Rightarrow$ **使用 VDM（Value Difference Metric）**

**VDM 的核心**：既然“蜷缩”和“稍蜷”本身不能相减，那就**看它们在各个类别/簇里的条件概率分布像不像**！如果“蜷缩”和“稍蜷”对应的好瓜比例、坏瓜比例几乎一样，那它俩在当前任务下就是“距离很近”的

* $u$：某个无序属性；$a, b$：属性 $u$ 上的两个具体离散取值；
* $k$：样本簇数（当样本类别已知时，$k$ 通常设为类别数）；
* $m_{u,a}$：整个数据集中，在属性 $u$ 上取值为 $a$ 的样本总数；
* $m_{u,a,i}$：在第 $i$ 个样本簇（或第 $i$ 类）中，在属性 $u$ 上取值为 $a$ 的样本数；
* $\frac{m_{u,a,i}}{m_{u,a}}$：直观上就是条件概率估计 $P(\text{属于第 } i \text{ 簇} \mid \text{属性 } u = a)$

属性 $u$ 上两个离散值 $a$ 与 $b$ 之间的 VDM 距离定义为：
$$\text{VDM}_p(a, b) = \sum_{i=1}^{k} \left\vert{} \frac{m_{u,a,i}}{m_{u,a}} - \frac{m_{u,b,i}}{m_{u,b}} \right\vert{}^p \qquad (9.21)$$

**手算实战（西瓜数据集 2.0 实算）**：
计算属性 $u = \text{“根蒂”}$ 上，$a = \text{“蜷缩”}$ 与 $b = \text{“稍蜷”}$ 的 VDM 距离（类别已知为好瓜 $i=1$、坏瓜 $i=2$，故 $k=2$）：
1. 统计总数：根蒂为“蜷缩”共 8 个（$m_{u,a} = 8$），其中好瓜 5 个（$m_{u,a,1} = 5$）、坏瓜 3 个（$m_{u,a,2} = 3$）；
2. 统计总数：根蒂为“稍蜷”共 7 个（$m_{u,b} = 7$），其中好瓜 3 个（$m_{u,b,1} = 3$）、坏瓜 4 个（$m_{u,b,2} = 4$）；
3. 代入式 (9.21)：
$$\text{VDM}_p(\text{蜷缩}, \text{稍蜷}) = \left\vert{} \frac{5}{8} - \frac{3}{7} \right\vert{}^p + \left\vert{} \frac{3}{8} - \frac{4}{7} \right\vert{}^p = \left\vert{} \frac{11}{56} \right\vert{}^p + \left\vert{} -\frac{11}{56} \right\vert{}^p = 2 \cdot \left( \frac{11}{56} \right)^p$$

#### 4. 混合属性（MinkovDM）与加权距离：式 (9.22) ~ (9.23)

* **混合属性距离（MinkovDM）**：假设样本有 $n_c$ 个有序属性（排在前面 $1 \sim n_c$）和 $n - n_c$ 个无序属性（排在后面 $n_c + 1 \sim n$），把闵可夫斯基和 VDM 拼在同一个括号里再统一开 $\frac{1}{p}$ 次方：
$$\text{MinkovDM}_p(\boldsymbol{x}_i, \boldsymbol{x}_j) = \left( \sum_{u=1}^{n_c} \vert{}x_{iu} - x_{ju}\vert{}^p + \sum_{u=n_c+1}^{n} \text{VDM}_p(x_{iu}, x_{ju}) \right)^{\frac{1}{p}} \qquad (9.22)$$
*(注意：因为式 (9.21) 的 $\text{VDM}_p$ 里面已经做过 $p$ 次方且没有开根号，所以式 (9.22) 直接相加即可，不要画蛇添足再加一次 $p$ 次方！)*

* **加权距离（Weighted Distance）**：当不同属性的重要性不同（或量纲需要调节）时，给每个属性分配非负权重 $w_u \ge 0$（通常满足 $\sum_{u=1}^{n} w_u = 1$），以加权闵可夫斯基距离为例：
$$\text{dist}_{\text{wmk}}(\boldsymbol{x}_i, \boldsymbol{x}_j) = \left( w_1 \cdot \vert{}x_{i1} - x_{j1}\vert{}^p + \dots + w_n \cdot \vert{}x_{in} - x_{jn}\vert{}^p \right)^{\frac{1}{p}} \qquad (9.23)$$

#### 5. 非度量距离（Non-metric Distance）与度量学习

聚类中常通过距离定义**相似度度量（similarity measure）**，但**用于衡量相似度的距离未必一定要满足全部 4 条公理，尤其是直递性（三角不等式）**

* **经典反例（图 9.1）**：在图像/语义检索中，“人”与“人马”上半身一样（距离 $d_1$ 很小），“马”与“人马”下半身一样（距离 $d_2$ 很小），但“人”与“马”语义上相差极远（距离 $d_3$ 极大），于是出现 $d_1 + d_2 < d_3$，违反直递性。这种距离称为**非度量距离**
* **延伸伏笔**：本节所有公式都是人工预先写死的；而在很多复杂任务中，需要直接从数据样本里自动学出最合适的距离函数（如马氏距离里的度量矩阵 $\mathbf{M}$），这就是第 10.6 节的**距离度量学习（distance metric learning）**

### 四、高频误区与考试踩坑点（Gotchas）
1. **误把 $0 < p < 1$ 的式 (9.18) 当成“距离度量”**
式 (9.18) 只有在 $p \ge 1$ 时才满足四条性质；当 $0 \le p < 1$ 时，它满足非负性、同一性、对称性，但**不满足直递性（三角不等式）**，这是期末证明/判断题的经典考点（即习题 9.1）
2. **用 `One-Hot` 还是 `VDM` 处理无序属性？**
`{飞机, 火车, 轮船}` 转成 One-Hot 编码 `[1,0,0], [0,1,0], [0,0,1]` 再算欧氏距离，但这样任意两个不同取值之间的距离恒为 $\sqrt{2}$，丢失了语义远近；而 VDM 借用样本在各簇/类别中的分布差异，能算出“火车离轮船比离飞机更近”的细粒度距离,但代价是：**VDM 需要已知样本的簇划分或类别标记**，纯无监督初始化阶段无法直接算出
3. **特征量纲不统一导致欧氏距离“失效”**
如果属性 1 是“年薪（100,000 ~ 500,000）”，属性 2 是“年龄（20 ~ 60）”，直接套欧氏距离时，年薪的平方差会彻底淹没年龄的差异；工程实践中计算闵可夫斯基距离前，**必须先做归一化/标准化**（或者用加权距离式 (9.23) 调节权重）
4. **式 (9.21) 的 VDM 没开根号，式 (9.22) 才统一开根号**
手算混合属性 MinkovDM 时，千万别在算完 $\text{VDM}_2$ 后先开一次根号，代入式 (9.22) 时又平方回去或忘掉平方

## 原型聚类
### 什么是原型聚类

所有原型聚类底层都在执行“初始化原型 → 样本站队/反馈 → 更新原型 → 循环至收敛”的迭代骨架：

```text
                       9.4 原型聚类 (Prototype-based Clustering)
                                          │
          ┌───────────────────────────────┼───────────────────────────────┐
          ▼                               ▼                               ▼
   9.4.1 k 均值算法                 9.4.2 学习向量量化               9.4.3 高斯混合聚类
     (k-means)                          (LVQ)                           (GMM)
  ┌──────────────────┐            ┌──────────────────┐            ┌──────────────────┐
  │ 原型: 均值向量 μ │            │原型: 带标签向量 p│            │原型: 高斯分布    │
  │                  │            │                  │            │   (α, μ, Σ)      │
  │ 玩法: 纯无监督   │            │玩法: 监督辅助聚类│            │玩法: 概率生成模型│
  │      硬分配(0/1) │            │      同类拉近    │            │     软分配(概率) │
  │      贪心交替迭代│            │      异类推远    │            │     EM 算法求解  │
  └──────────────────┘            └──────────────────┘            └──────────────────┘
          │                               │                                     │
          └───────────── 几何共性：只能切出“凸形簇” (如多边形/椭球) ────────────┘

```

* **几何本质（埋下 9.5 节伏笔）**：因为样本都是根据“离哪个原型更近/概率更高”来划分的，这类算法切出来的簇天然呈现**凸形簇结构**（形似多边形或椭球，即凸聚类）；面对环形、月牙形等非凸结构时效果会大幅下降，这也是后面 9.5 节引入密度聚类（DBSCAN）的根本原因

### 二、三大算法横向对比矩阵

| 对比维度 | 9.4.1 $k$ 均值 ($k$-means) | 9.4.2 学习向量量化 (LVQ) | 9.4.3 高斯混合聚类 (GMM) |
| --- | --- | --- | --- |
| **“原型”是什么** | $k$ 个均值向量 $\{\boldsymbol{\mu}_1, \dots, \boldsymbol{\mu}_k\}$ | $q$ 个带预设类别标记 $t_i$ 的原型向量 $\{\boldsymbol{p}_1, \dots, \boldsymbol{p}_q\}$ | $k$ 个多元高斯分布成分 $\{(\alpha_i, \boldsymbol{\mu}_i, \mathbf{\Sigma}_i)\}$ |
| **是否使用样本标签** | 否（纯无监督） | **是**（利用类别标记 $y_j$ 辅助形成“子类”结构） | 否（纯无监督） |
| **样本归属方式** | **硬分配**：离谁最近就 100% 归谁 | **硬分配**：归入最近原型，形成 **Voronoi 剖分** | **软分配**：按后验概率 $\gamma_{ji}$ 分配权重，最后取最大者定簇 |
| **核心更新引擎** | 贪心交替迭代（先定簇，再重算质心均值） | 竞争学习“胜者为王”（仅更新最近原型：同类拉近、异类推远） | 极大似然估计 + **EM 算法**（E 步算 $\gamma_{ji}$，M 步更新参数） |
| **学习难度与核心考点** | 🟢 上手快；重点在目标函数 $E$、收敛性与初始值敏感 | 🟡 概念新颖；重点在更新公式几何证明（式 9.25~9.26）与 Voronoi 剖分 | 🔴 **全章数学最硬核**；重点在多元高斯密度、条件期望与矩阵求导推导 EM |

### 三、打通任督二脉：三个算法之间的隐秘血缘

把这三节连成一张网，只需要记住两条主线：

1. **$k$-means 其实是 GMM 的“简化特例”**
在 GMM 中，每个簇是一个带均值 $\boldsymbol{\mu}_i$ 和协方差矩阵 $\mathbf{\Sigma}_i$ 的高斯椭球，EM 算法在 E 步算出每个样本属于各簇的概率（比如 87% 归簇 A、13% 归簇 B），M 步按概率加权更新参数；如果我们强行规定：**所有高斯分布的方差/协方差都相等（变成正圆球），且 E 步不按概率分股份而是“非黑即白”一刀切（谁近 100% 归谁）**，那么 GMM 的 EM 算法就会严丝合缝地退化成 **$k$-means 算法**

2. **LVQ 是把“聚类”做成“子类刻画与有损压缩”**
普通聚类看不到标签，但 LVQ 假设数据带有类别标记（比如“好瓜/坏瓜”），并允许一个大类内部包含多个原型（比如好瓜拆成 3 个簇、坏瓜拆成 2 个簇）它本质上是无监督自组织映射网络（SOM）在引入监督信息后的扩展，同时用少量原型向量代表整个区域样本的做法，也直接对应了数据压缩领域的“向量量化（Vector Quantization）”

### 1.K均值算法
### 一、为什么需要它？
假设你手里有一堆没有标签的西瓜（只知道它们的“密度”和“含糖率”），想把它们自然分成 $k = 3$ 堆，使得每一堆里的瓜尽量紧凑

此时你会瞬间遇到一个经典的“鸡生蛋、蛋生鸡”死循环：

* 如果我知道每个簇的**中心点**在哪里，只要把每个瓜分给离它最近的那个中心点，分堆就完成了；
* 如果我知道每个瓜属于**哪一堆**，只要把每一堆里所有瓜的坐标取平均，就能算出中心点
* **痛点**：现在既不知道中心点，也不知道每个瓜属于哪一堆！

**破局直觉（交替迭代）**：既然两边都不知道，那就**先蒙一个**！

> 想象你在操场上随机插 3 面彩旗（初始中心点），吹哨让所有同学跑向离自己最近的那面旗（**样本站队**）；然后每组同学算出自己这群人的几何重心，把彩旗挪到重心位置（**更新中心**）；再吹哨重新站队、再挪旗……几个回合后，大家都不再换队、旗子也不再动了，分组就自然稳定下来

### 二、数学推导（Math + Tensor Shape）
#### 1. 目标函数：最小化平方误差 $E$ —— 式 (9.24)
给定样本集 $D = \{\boldsymbol{x}_1, \boldsymbol{x}_2, \dots, \boldsymbol{x}_m\}$，每个样本 $\boldsymbol{x}_j \in \mathbb{R}^n$ 是 $n$ 维列向量

针对聚类所得的 $k$ 个不相交簇划分 $\mathcal{C} = \{C_1, C_2, \dots, C_k\}$，$k$ 均值算法试图最小化的目标函数为**平方误差（Squared Error）**：
$$E = \sum_{i=1}^{k} \sum_{\boldsymbol{x} \in C_i} \Vert{}\boldsymbol{x} - \boldsymbol{\mu}_i\Vert{}_2^2 \qquad (9.24)$$

* $k$：预先给定的聚类簇数（超参数）；
* $C_i$：第 $i$ 个簇包含的样本集合，$\vert{}C_i\vert{}$ 表示该簇的样本个数；
* $\boldsymbol{\mu}_i = \frac{1}{\vert{}C_i\vert{}} \sum_{\boldsymbol{x} \in C_i} \boldsymbol{x} \in \mathbb{R}^n$：簇 $C_i$ 的**均值向量（质心 / 原型向量）**；
* $\Vert{}\boldsymbol{x} - \boldsymbol{\mu}_i\Vert{}_2^2$：样本 $\boldsymbol{x}$ 与其所属簇中心 $\boldsymbol{\mu}_i$ 之间欧氏距离的平方（标量）

* **物理意义**：$E$ 刻画了簇内样本围绕各自均值向量的紧密程度，$E$ 越小，说明簇内样本相似度越高

#### 2. 为什么簇中心一定要取“算术均值”
假设当前簇划分 $\mathcal{C}$ 已经固定，我们要为第 $i$ 个簇找一个最优的中心向量 $\boldsymbol{c}_i \in \mathbb{R}^n$，使该簇内部的平方误差 $E_i(\boldsymbol{c}_i)$ 最小：
$$E_i(\boldsymbol{c}_i) = \sum_{\boldsymbol{x} \in C_i} \Vert{}\boldsymbol{x} - \boldsymbol{c}_i\Vert{}_2^2 = \sum_{\boldsymbol{x} \in C_i} (\boldsymbol{x} - \boldsymbol{c}_i)^{\mathrm{T}} (\boldsymbol{x} - \boldsymbol{c}_i)$$
展开二次项（注意 $\boldsymbol{x}^{\mathrm{T}}\boldsymbol{c}_i = \boldsymbol{c}_i^{\mathrm{T}}\boldsymbol{x}$ 均为标量）：
$$E_i(\boldsymbol{c}_i) = \sum_{\boldsymbol{x} \in C_i} \left( \boldsymbol{x}^{\mathrm{T}}\boldsymbol{x} - 2 \boldsymbol{x}^{\mathrm{T}}\boldsymbol{c}_i + \boldsymbol{c}_i^{\mathrm{T}}\boldsymbol{c}_i \right)$$
对列向量 $\boldsymbol{c}_i$ 求梯度（利用矩阵求导基本公式 $\frac{\partial (\boldsymbol{a}^{\mathrm{T}}\boldsymbol{z})}{\partial \boldsymbol{z}} = \boldsymbol{a}$ 和 $\frac{\partial (\boldsymbol{z}^{\mathrm{T}}\boldsymbol{z})}{\partial \boldsymbol{z}} = 2\boldsymbol{z}$）：
$$\nabla_{\boldsymbol{c}_i} E_i(\boldsymbol{c}_i) = \sum_{\boldsymbol{x} \in C_i} \left( \boldsymbol{0} - 2\boldsymbol{x} + 2\boldsymbol{c}_i \right) = 2 \vert{}C_i\vert{} \boldsymbol{c}_i - 2 \sum_{\boldsymbol{x} \in C_i} \boldsymbol{x}$$
令梯度等于零向量 $\boldsymbol{0} \in \mathbb{R}^n$：
$$2 \vert{}C_i\vert{} \boldsymbol{c}_i - 2 \sum_{\boldsymbol{x} \in C_i} \boldsymbol{x} = \boldsymbol{0} \implies \boldsymbol{c}_i^* = \frac{1}{\vert{}C_i\vert{}} \sum_{\boldsymbol{x} \in C_i} \boldsymbol{x} = \boldsymbol{\mu}_i$$
又因为二阶海森矩阵 $\nabla^2_{\boldsymbol{c}_i} E_i = 2\vert{}C_i\vert{}\mathbf{I}_n$ 为正定矩阵（$\vert{}C_i\vert{} \ge 1$），所以 $\boldsymbol{\mu}_i$ 是唯一的**全局极小值点**。这就是算法叫“$k$ **均值**”的数学根源！

#### 3. 算法流程与张量维度追踪（对照图 9.2）
直接枚举所有可能的簇划分来求式 (9.24) 的全局最优是一个 **NP 难问题**，因此图 9.2 采用贪心策略迭代优化：

1. **初始化**：从 $D$（矩阵形式 $\mathbf{X}$ 形状为 `[m, n]`）中随机选 $k$ 个样本作为初始均值向量 $\mathbf{M} = [\boldsymbol{\mu}_1, \dots, \boldsymbol{\mu}_k]^{\mathrm{T}}$，形状为 `[k, n]`
2. **重复以下两步（Repeat）**：
* **分配步（对应 EM 的 E 步，固定 $\boldsymbol{\mu}$，优化 $\mathcal{C}$）**：
计算每个样本 $\boldsymbol{x}_j$ 到所有 $k$ 个质心 $\boldsymbol{\mu}_i$ 的欧氏距离 $d_{ji} = \Vert{}\boldsymbol{x}_j - \boldsymbol{\mu}_i\Vert{}_2$（得到距离矩阵 $\mathbf{D}$，形状 `[m, k]`），将 $\boldsymbol{x}_j$ 划入距离最近的簇：
$$\lambda_j = \arg\min_{i \in \{1, 2, \dots, k\}} d_{ji}, \qquad C_{\lambda_j} = C_{\lambda_j} \cup \{\boldsymbol{x}_j\}$$
* **更新步（对应 EM 的 M 步，固定 $\mathcal{C}$，优化 $\boldsymbol{\mu}$）**：
对每个簇 $C_i$ 重新计算新均值向量 $\boldsymbol{\mu}_i' = \frac{1}{\vert{}C_i\vert{}} \sum_{\boldsymbol{x} \in C_i} \boldsymbol{x}$，若 $\boldsymbol{\mu}_i' \neq \boldsymbol{\mu}_i$ 则更新
3. **停止条件（Until）**：当前所有均值向量均未更新（工程上常附加最大迭代轮数或最小调整幅度阈值，避免运行时间过长）

#### 4. 收敛性思考：它一定会停下来吗？能找到全局最优吗？
* **必定在有限步内收敛**：
1. 在**分配步**，每个样本都改投离自己最近的均值向量，单个样本的 $\Vert{}\boldsymbol{x}_j - \boldsymbol{\mu}_{\lambda_j}\Vert{}_2^2$ 只会减小或不变，因此总平方误差 $E$ **单调不增**；
2. 在**更新步**，刚刚已经求导证明了 $\boldsymbol{\mu}_i'$ 是当前簇 $C_i$ 下使平方误差最小的唯一解，因此 $E$ 同样**单调不增**；
3. 而 $m$ 个样本划分到 $k$ 个簇的组合总数是有限的（最多 $k^m$ 种），且 $E \ge 0$ 有下界，因此算法不可能无限震荡，必然在有限步内停止

* **但不能保证找到全局最优**：因为每步都是基于当前状态的局部贪心，目标函数 $E$ 是非凸的，算法极易卡在局部极小值（Local Minimum）上

#### 5. 西瓜数据集 4.0 第一轮迭代手算演示（p.203）
取 $k = 3$，随机选 3 个二维样本 $\boldsymbol{x}_6, \boldsymbol{x}_{12}, \boldsymbol{x}_{27}$ 作为初始均值向量：
$$\boldsymbol{\mu}_1 = (0.403; 0.237), \quad \boldsymbol{\mu}_2 = (0.343; 0.099), \quad \boldsymbol{\mu}_3 = (0.532; 0.472)$$
以 1 号样本 $\boldsymbol{x}_1 = (0.697; 0.460)$ 为例，算它到三个中心的欧氏距离：
* $d_{11} = \sqrt{(0.697 - 0.403)^2 + (0.460 - 0.237)^2} = \sqrt{0.294^2 + 0.223^2} \approx 0.369$
* $d_{12} = \sqrt{(0.697 - 0.343)^2 + (0.460 - 0.099)^2} \approx 0.506$
* $d_{13} = \sqrt{(0.697 - 0.532)^2 + (0.460 - 0.472)^2} \approx 0.166$

最小的是 $d_{13} = 0.166$，故 $\boldsymbol{x}_1$ 归入 $C_3$；把全部 30 个样本如此分配完后，再对 $C_1, C_2, C_3$ 各自求坐标平均，得到第一轮更新后的新均值向量：
$$\boldsymbol{\mu}_1' = (0.473; 0.214), \quad \boldsymbol{\mu}_2' = (0.394; 0.066), \quad \boldsymbol{\mu}_3' = (0.623; 0.388)$$
重复此过程，到第 5 轮时划分与第 4 轮完全一致，算法自动收敛停止

### 四、高频误区与工程/考试踩坑点（Gotchas）
1. **对初始均值向量极度敏感（对应习题 9.3 / 9.4）**
如果运气不好，随机选的 $k$ 个初始点都挤在同一个真实簇里，算法就会陷入很差的局部最优解
* `[资料外补充]` **工程标准解法**：① **多次随机重启**（如 `scikit-learn` 默认 `n_init=10`），每次跑完算式 (9.24) 的平方误差 $E$，取 $E$ 最小的那次结果；② 使用 **$k$-means++ 初始化**——选定第一个中心后，后面每个新中心按“离已有中心距离平方越大、被选中概率越高”的策略采样，让初始中心天然散开
2. **簇数 $k$ 必须预先指定，且不能直接用 $E$ 选 $k$**
思考一下：如果把 $k$ 越设越大，式 (9.24) 的 $E$ 会怎么变？$E$ 会**单调递减**，当 $k = m$（每个样本自成一簇）时 $E = 0$！所以直接找最小 $E$ 选 $k$ 是错的。书中指出常用做法是尝试多个 $k$ 值并结合性能度量选最佳（`[资料外补充]` 工程中常用**肘部法则 Elbow Method** 找 $E$ 下降突然变缓的拐点，或配合轮廓系数/DBI 选择）
3. **对离群点/噪声极度敏感**
因为更新步用的是**算术平均**，只要一个簇里混进 1 个极远的异常点，就会把整个均值向量大幅拉偏
* **书中延伸变体**：**$k$-medoids（$k$ 中心点算法）** 强制原型向量必须是真实训练样本（中位数思想），大幅提升抗噪性；**$k$-modes** 解决离散属性无法求均值的问题；**FCM（Fuzzy C-means）** 允许样本按隶属度属于多个簇
4. **几何局限：只能切出“凸形簇”且偏爱等大球形（对应习题 9.7）**
因为每个样本只看“离哪个均值向量直线距离最近”，任意两个质心之间的分界线都是它们的**垂直平分超平面**，围出来的区域一定是**凸多面体**（如图 9.3 的红色虚线多边形）面对“同心圆环”或“双月牙”这类非凸数据，$k$-means 会直接拦腰斩断（需要靠**核 $k$-means** 或 9.5 节的 **DBSCAN** 解决）

### 学习向量量化
### 一、为什么需要它？（问题与直觉）
k算法存在以下问题：
1. **对“已知类别信息”视而不见**：很多场景下，训练数据其实已经带着类别标签（比如哪些是“好瓜”，哪些是“坏瓜”），但同一个大类内部往往不止一团分布（比如好瓜可能分成“高密高糖”“中密中糖”“偏脆爽口”三个小群体）纯无监督的 $k$ 均值完全浪费了这些标签信息，很可能把好瓜和坏瓜硬揉进同一个簇里
2. **用少量原型概括全局（向量量化）**：如果我们能学出 $q$ 个极具代表性的原型向量，以后整个区域里的样本都可以近似用对应的原型向量来代表，这就顺便实现了数据的“有损压缩（lossy compression）”——这正是“向量量化（vector quantization）”名字的由来

> 把每个原型向量 $\boldsymbol{p}_i$ 想象成插在地图上的“带队旗手”，每面旗子上事先写好了自己代表哪个阵营（比如 3 面写着“好瓜”，2 面写着“坏瓜”）。训练时，系统每次随机叫出一个同学 $\boldsymbol{x}_j$，让离他最近的那个旗手站出来（**胜者为王**）：
> * 如果这位旗手和同学**同阵营**，旗手就朝同学**走近一小步**（巩固势力范围）；
> * 如果**不同阵营**，旗手就往反方向**退开一小步**（避免抢错地盘）

### 二、严谨数学推导与维度追踪（Math + Tensor Shape）
#### 1. 符号体系全解
* $D = \{(\boldsymbol{x}_1, y_1), (\boldsymbol{x}_2, y_2), \dots, (\boldsymbol{x}_m, y_m)\}$：包含 $m$ 个**有标记**训练样本的数据集
* $\boldsymbol{x}_j = (x_{j1}; x_{j2}; \dots; x_{jn}) \in \mathbb{R}^n$：第 $j$ 个样本的 $n$ 维特征列向量（整个特征矩阵 $\mathbf{X}$ 形状为 `[m, n]`）
* $y_j \in \mathcal{Y}$：样本 $\boldsymbol{x}_j$ 的真实类别标记（$\mathcal{Y}$ 为类别集合）
* $q$：预设的原型向量个数（即最终的聚类簇数；注意与样本数 $m$、类别数 $\vert{}\mathcal{Y}\vert{}$ 区分，通常 $q \ge \vert{}\mathcal{Y}\vert{}$）
* $\{\boldsymbol{p}_1, \boldsymbol{p}_2, \dots, \boldsymbol{p}_q\}$：待学习的 $q$ 个 $n$ 维原型向量（拼成原型矩阵 $\mathbf{P}$ 形状为 `[q, n]`），每个 $\boldsymbol{p}_i$ 代表一个聚类簇
* $\{t_1, t_2, \dots, t_q\}$：各原型向量**预先设定**的类别标记（$t_i \in \mathcal{Y}$），例如 5 个原型设定为 $\{c_1, c_2, c_2, c_1, c_1\}$，表示想给 $c_1$ 类找 3 个簇、给 $c_2$ 类找 2 个簇
* $\eta \in (0, 1)$：学习率（Learning Rate，标量），控制每次移动原型向量的步长比例

#### 2. 算法流程拆解（对照图 9.4）
1. **初始化**：为每个原型向量 $\boldsymbol{p}_i$ 赋初值；常见做法是从类别标记恰好等于 $t_i$ 的样本中随机挑选一个作为初始 $\boldsymbol{p}_i$
2. **迭代优化（Repeat）**：
* **随机采样**：从 $D$ 中随机抽取 1 个有标记样本 $(\boldsymbol{x}_j, y_j)$（形状：`[n,]` 和标量）
* **计算距离**：算它到全部 $q$ 个原型的欧氏距离 $d_{ji} = \Vert{}\boldsymbol{x}_j - \boldsymbol{p}_i\Vert{}_2$（$1 \le i \le q$，得到距离向量形状 `[q,]`）
* **胜者为王（竞争学习）**：找出距离最近的“获胜”原型下标 $i^* = \arg\min_{i \in \{1, 2, \dots, q\}} d_{ji}$
* **条件更新（仅改 $\boldsymbol{p}_{i^*}$，其余 $q-1$ 个不动）**：
* 若 $y_j = t_{i^*}$（同类）：$\boldsymbol{p}' = \boldsymbol{p}_{i^*} + \eta \cdot (\boldsymbol{x}_j - \boldsymbol{p}_{i^*})$
* 若 $y_j \neq t_{i^*}$（异类）：$\boldsymbol{p}' = \boldsymbol{p}_{i^*} - \eta \cdot (\boldsymbol{x}_j - \boldsymbol{p}_{i^*})$
* 用 $\boldsymbol{p}'$ 替换原来的 $\boldsymbol{p}_{i^*}$
3. **停止条件（Until）**：达到最大迭代轮数，或原型向量更新幅度很小甚至不再更新，输出学得的原型向量集合 $\{\boldsymbol{p}_1, \boldsymbol{p}_2, \dots, \boldsymbol{p}_q\}$

#### 3. 更新公式的严格证明：式 (9.25) ~ (9.26)
为什么加上或减去 $\eta \cdot (\boldsymbol{x}_j - \boldsymbol{p}_{i^*})$ 就能精准控制远近？我们一步不跳地推一遍：

**情况 A：类别标记相同（$y_j = t_{i^*}$）—— 同类拉近**
更新公式为（式 9.25）：
$$\boldsymbol{p}' = \boldsymbol{p}_{i^*} + \eta \cdot (\boldsymbol{x}_j - \boldsymbol{p}_{i^*}) \qquad (9.25)$$
重写一下看它的几何位置：
$$\boldsymbol{p}' = (1 - \eta)\boldsymbol{p}_{i^*} + \eta \boldsymbol{x}_j$$
因为 $\eta \in (0, 1)$，这是 $\boldsymbol{p}_{i^*}$ 与 $\boldsymbol{x}_j$ 的一个**凸组合**——$\boldsymbol{p}'$ 严格落在连接 $\boldsymbol{p}_{i^*}$ 和 $\boldsymbol{x}_j$ 的线段上，朝 $\boldsymbol{x}_j$ 方向挪动了总距离的 $\eta$ 倍

再算新原型 $\boldsymbol{p}'$ 到样本 $\boldsymbol{x}_j$ 的距离（式 9.26）：
$$\begin{aligned} \Vert{}\boldsymbol{p}' - \boldsymbol{x}_j\Vert{}_2 &= \Vert{}\boldsymbol{p}_{i^*} + \eta \cdot (\boldsymbol{x}_j - \boldsymbol{p}_{i^*}) - \boldsymbol{x}_j\Vert{}_2 \\ &= \Vert{}(\boldsymbol{p}_{i^*} - \boldsymbol{x}_j) - \eta \cdot (\boldsymbol{p}_{i^*} - \boldsymbol{x}_j)\Vert{}_2 \\ &= \Vert{}(1 - \eta)(\boldsymbol{p}_{i^*} - \boldsymbol{x}_j)\Vert{}_2 \\ &= \vert{}1 - \eta\vert{} \cdot \Vert{}\boldsymbol{p}_{i^*} - \boldsymbol{x}_j\Vert{}_2 \end{aligned}$$
（第二步利用了向量反号关系 $\boldsymbol{x}_j - \boldsymbol{p}_{i^*} = -(\boldsymbol{p}_{i^*} - \boldsymbol{x}_j)$，第四步利用了范数的齐次性 $\Vert{}\alpha \boldsymbol{v}\Vert{}_2 = \vert{}\alpha\vert{} \Vert{}\boldsymbol{v}\Vert{}_2$）
因为 $\eta \in (0, 1)$，所以 $1 - \eta \in (0, 1)$，去掉绝对值符号得：
$$\Vert{}\boldsymbol{p}' - \boldsymbol{x}_j\Vert{}_2 = (1 - \eta) \cdot \Vert{}\boldsymbol{p}_{i^*} - \boldsymbol{x}_j\Vert{}_2 < \Vert{}\boldsymbol{p}_{i^*} - \boldsymbol{x}_j\Vert{}_2 \qquad (9.26)$$
距离严格缩短了 $\eta$ 倍

**情况 B：类别标记不同（$y_j \neq t_{i^*}$）—— 异类推远**
更新公式为 $\boldsymbol{p}' = \boldsymbol{p}_{i^*} - \eta \cdot (\boldsymbol{x}_j - \boldsymbol{p}_{i^*})$，同理逐行展开：
$$\begin{aligned} \Vert{}\boldsymbol{p}' - \boldsymbol{x}_j\Vert{}_2 &= \Vert{}\boldsymbol{p}_{i^*} - \eta \cdot (\boldsymbol{x}_j - \boldsymbol{p}_{i^*}) - \boldsymbol{x}_j\Vert{}_2 \\ &= \Vert{}(\boldsymbol{p}_{i^*} - \boldsymbol{x}_j) + \eta \cdot (\boldsymbol{p}_{i^*} - \boldsymbol{x}_j)\Vert{}_2 \\ &= \vert{}1 + \eta\vert{} \cdot \Vert{}\boldsymbol{p}_{i^*} - \boldsymbol{x}_j\Vert{}_2 \end{aligned}$$
由于 $\eta \in (0, 1)$，有 $1 + \eta > 1$，因此：
$$\Vert{}\boldsymbol{p}' - \boldsymbol{x}_j\Vert{}_2 = (1 + \eta) \cdot \Vert{}\boldsymbol{p}_{i^*} - \boldsymbol{x}_j\Vert{}_2 > \Vert{}\boldsymbol{p}_{i^*} - \boldsymbol{x}_j\Vert{}_2$$
几何上，$\boldsymbol{p}' = \boldsymbol{p}_{i^*} + \eta(\boldsymbol{p}_{i^*} - \boldsymbol{x}_j)$ 严格沿着从 $\boldsymbol{x}_j$ 指向 $\boldsymbol{p}_{i^*}$ 的射线向外远离，距离拉大了 $\eta$ 倍

#### 4. Voronoi 剖分：式 (9.27) 与“凸聚类”的几何证明
学完原型 $\{\boldsymbol{p}_1, \dots, \boldsymbol{p}_q\}$ 后，对样本空间 $\mathcal{X}$ 里的任意样本 $\boldsymbol{x}$，仍按“离谁最近归谁”划分区域。第 $i$ 个原型对应的区域 $R_i$ 定义为（式 9.27）：
$$R_i = \{\boldsymbol{x} \in \mathcal{X} \mid \Vert{}\boldsymbol{x} - \boldsymbol{p}_i\Vert{}_2 \le \Vert{}\boldsymbol{x} - \boldsymbol{p}_{i'}\Vert{}_2, \; i' \neq i\} \qquad (9.27)$$
由此形成的簇划分 $\{R_1, R_2, \dots, R_q\}$ 称为 **Voronoi 剖分（Voronoi tessellation）**

**Voronoi 剖分的每个簇一定是凸多面体**

#### 6. 西瓜数据集 4.0 第一轮迭代手算演示（教材 p.206）
设定 9–21 号样本类别标记为 $c_2$，其余样本（1–8 号及 22–30 号）类别标记为 $c_1$；取 $q = 5$，预设原型类别标记 $\{t_1, t_2, t_3, t_4, t_5\} = \{c_1, c_2, c_2, c_1, c_1\}$，并初始化为样本 $\boldsymbol{x}_5, \boldsymbol{x}_{12}, \boldsymbol{x}_{18}, \boldsymbol{x}_{23}, \boldsymbol{x}_{29}$，设学习率 $\eta = 0.1$

第一轮随机抽取样本 $\boldsymbol{x}_1 = (0.697; 0.460)$（实际类别为 $c_1$）：
1. 算 $\boldsymbol{x}_1$ 到 5 个原型的欧氏距离，依次得到 $0.283, \; 0.506, \; 0.434, \; 0.260, \; 0.032$；
2. 距离最近的是 $\boldsymbol{p}_5 = \boldsymbol{x}_{29} = (0.725; 0.445)$（最小距离 $0.032$），且两者标记一致（**同为 $c_1$**）；
3. 代入式 (9.25) 拉近 $\boldsymbol{p}_5$：
$$\boldsymbol{p}' = (0.725; 0.445) + 0.1 \cdot \bigl((0.697; 0.460) - (0.725; 0.445)\bigr) = (0.725; 0.445) + (-0.0028; 0.0015) = (0.7222; 0.4465)$$

### 四、高频误区与考试踩坑点（Gotchas）
1. **误把 LVQ 当成“纯无监督聚类”**
部分配套笔记（如《南瓜书》9.4 节开头）顺口把 LVQ 归类为“无监督聚类”，但严格对照西瓜书 9.4.2 节，LVQ 训练时**明确需要样本的真实类别标记 $y_j$** 来判断是拉近还是推远原型，属于**利用监督信息辅助聚类**的原型聚类算法
2. **学习率 $\eta$ 固定不变导致原型震荡**
`[资料外补充]` 只要训练数据中存在两类边界交叠的区域，固定一个不算小的 $\eta$，每次抽到边界点都会把原型来回拽来推去，因此 LVQ 通常不像 $k$ 均值那样保证绝对静止收敛。实践中一般配合**最大迭代轮数**或**逐步衰减的学习率**（例如从 $0.1$ 线性/指数衰减到接近 $0$）；另外，教材第 9.7 节也提到，基础 LVQ 每轮只更新 1 个原型收敛偏慢，**LVQ2、LVQ3** 通过同时更新多个原型显著提升了收敛速度
3. **预设原型数量与分布失配**
`[资料外补充]` 各个类别分配多少个原型标记 $t_i$ 需要人工提前指定。如果某一类数据实际上分成了 3 团（例如“环形分布”或三个散落子群），你却只给了它 1 个原型，分类边界就很难贴合真实分布
4. **看西瓜书 p.206 算例时警惕两处印刷笔误**
正如上面手算核验过的，p.206 原文误将 $\boldsymbol{x}_1$ 和 $\boldsymbol{p}_5$ 的共同类别印成 $c_2$（实际由“9–21 号为 $c_2$，其余为 $c_1$”可知两者同为 $c_1$），并将 $(0.7222; 0.4465)$ 印成 $(0.722; 0.442)$


### 高斯混合聚类
### 一、核心思想
与 $k$-means 用“单个中心点”代表一个簇不同，高斯混合聚类（Mixture-of-Gaussian Clustering）**用**概率分布（多元高斯分布）来刻画每个簇

它假设所有数据是由 $k$ 个不同大小、形状、方向的“概率云（椭球）”按比例混合生成的，每个样本不再靠“离谁近”一刀切，而是算“由哪朵云生成的概率最大”

### 二、核心符号
把每个簇想象成一群人的身高分布

| 符号 | 专业名称 | 翻译 | 补充要求 |
| --- | --- | --- | --- |
| $\boldsymbol{\mu}_i$ | 均值向量 | 第 $i$ 个簇的**中心位置** | 类似平均身高 |
| $\mathbf{\Sigma}_i$ | 协方差矩阵 | 第 $i$ 个簇的**胖瘦和倾斜方向** | 控制椭球形状 |
| $\alpha_i$ | 混合系数 | 第 $i$ 个簇占总体的**比例** | $\alpha_i > 0$ 且 $\sum_{i=1}^k \alpha_i = 1$ |
| $\gamma_{ji}$ | 后验概率 | 第 $j$ 个样本属于第 $i$ 个簇的**概率（端水比例）** | 介于 $0 \sim 1$，同一行加起来为 1 |
| $\lambda_j$ | 簇标记 | 第 $j$ 个样本最终被分进**哪一个簇** | 挑 $\gamma_{ji}$ 最大的那个簇

### 三、算法流程（EM 算法“左脚踩右脚”）
因为既不知道每组的参数 $(\alpha_i, \boldsymbol{\mu}_i, \mathbf{\Sigma}_i)$，也不知道每个样本属于哪组（隐变量），GMM 采用 **EM 算法**交替迭代求解：
1. **初始化**：随便猜一组初始参数 $\{(\alpha_i, \boldsymbol{\mu}_i, \mathbf{\Sigma}_i) \mid 1 \le i \le k\}$（注意不能把各组猜成完全一样，否则会对称卡死）
2. **E 步（算概率 / 软站队）**：固定当前参数，用贝叶斯公式算出每个样本属于各簇的后验概率 $\gamma_{ji}$：
$$\gamma_{ji} = \frac{\alpha_i \cdot p(\boldsymbol{x}_j \mid \boldsymbol{\mu}_i, \mathbf{\Sigma}_i)}{\sum_{l=1}^k \alpha_l \cdot p(\boldsymbol{x}_j \mid \boldsymbol{\mu}_l, \mathbf{\Sigma}_l)}$$
*(直觉：第 $i$ 组的得分 $\div$ 所有组的总得分)*

3. **M 步（按概率加权更新三参）**：把刚才算出的 $\gamma_{ji}$ 当权重，重新计算每个簇的新参数：
* **新中心**：$\boldsymbol{\mu}_i' = \frac{\sum_{j=1}^m \gamma_{ji} \boldsymbol{x}_j}{\sum_{j=1}^m \gamma_{ji}}$（样本的加权平均）
* **新胖瘦**：$\mathbf{\Sigma}_i' = \frac{\sum_{j=1}^m \gamma_{ji} (\boldsymbol{x}_j - \boldsymbol{\mu}_i')(\boldsymbol{x}_j - \boldsymbol{\mu}_i')^{\mathrm{T}}}{\sum_{j=1}^m \gamma_{ji}}$（注意用刚刚算出的新均值 $\boldsymbol{\mu}_i'$）
* **新占比**：$\alpha_i' = \frac{1}{m}\sum_{j=1}^m \gamma_{ji}$（所有样本属于第 $i$ 组的平均概率）
4. **循环与划分**：重复 E 步和 M 步直到收敛（对数似然几乎不再增长或达到最大轮数），最后按最大后验概率定簇：$\lambda_j = \arg\max_i \gamma_{ji}$
### 四、期末高频对比：GMM vs $k$-means

| 对比维度 | $k$-means（9.4.1） | 高斯混合聚类 GMM（9.4.3） |
| --- | --- | --- |
| **簇的原型** | 均值向量 $\boldsymbol{\mu}_i$（几何中心点） | 多元高斯分布 $(\alpha_i, \boldsymbol{\mu}_i, \mathbf{\Sigma}_i)$ |
| **分配方式** | **硬分配**（非黑即白，离谁近 100% 归谁） | **软分配**（按后验概率 $\gamma_{ji}$ 分配权重） |
| **适合的簇形状** | 大小相近的“正圆球” | 大小、倾斜方向不同的“椭球” |
| **两者关系** | **$k$-means 是 GMM 的特例**（当各成分方差相等、且采用硬分配时，GMM 退化为 $k$-means） 

### 五、核心局限性与避坑点（判断/简答常考）
* **只能切出“凸形簇”**：虽然比 $k$-means 多了拟合椭球的能力，但遇到月牙形、同心圆等**非凸结构**依然会失效（需用 9.5 节 DBSCAN）
* **对初始值敏感，易陷局部最优**：EM 算法每步只能单调爬坡，容易困在小山头；如果初值完全对称会原地卡死；工程上需**多换几组随机初值重跑**，取对数似然最大的结果
* **需要提前指定簇数 $k$**：算法无法自己决定分几类
* **依赖分布假设与单点过拟合**：如果数据本身不服从高斯分布，效果会变差；若某个成分只圈住极少数点，可能出现方差趋近于 0 的异常（工程上需加微小正则项防奇异）

> **原型换概率，E 步贝叶斯算 $\gamma$，M 步加权更三参（$\mu, \Sigma, \alpha$），最大后验定归属；方差相等硬分配，GMM 退化 $k$-means；只切凸簇怕初值，局部最优多跑几次**

## 密度聚类
### 1. 一句话看懂 DBSCAN 在干嘛
以前的 $k$ 均值算法像是“插旗站队”：在操场插 $k$ 面旗，谁离哪面旗直线距离近就归哪队；一旦人群排成弯弯的月牙形，或者一大团旁边挨着一小团，按直线距离站队就会把队伍硬生生切歪

**DBSCAN 换了个玩法，叫“社牛拉大群”**：不画中心、不猜分几组，只看**哪里人挤得密**，顺着人堆“手拉手、人传人”一路拉进同一个群；至于角落里落单的，直接标成“噪声”不管
### 2. 给每个人贴标签：两个门槛 + 三种人
开始拉群前，先定两条规矩，这就是教材里的两个参数 $(\epsilon, MinPts)$：

* **$\epsilon$（邻域半径）** = **“喊一嗓子能听见的距离”**（比如半径 2 米以内）
* **$MinPts$（最少人数）** = **“算不算社牛的门槛”**（比如算上自己，2 米内至少有 3 个人）

按这两条规矩，操场上所有样本点会被分成三种人：
* **核心对象 = “社牛”**：2 米内至少围着 3 个人（含自己），人气够旺，**有资格拉别人进群**
* **非核心对象（边界点）= “社恐”**：自己 2 米内凑不够 3 个人，**没资格拉别人**；但刚好站在某个社牛 2 米内，能被社牛顺手拉进群
* **噪声 / 异常样本 = “孤狼”**：自己 2 米内人不够，周围也没任何社牛够得着他，最后哪个群都进不去

### 3. 三个最绕嘴的概念，其实就三句话
教材里最容易把人看晕的“直达、可达、相连”，放到拉群里瞬间就秒懂了：

* **密度直达**（$\boldsymbol{x}_j$ 由 $\boldsymbol{x}_i$ 密度直达）= **“社牛 $\boldsymbol{x}_i$ 直接把 2 米内的 $\boldsymbol{x}_j$ 拉进群”**
* **为什么通常不对称？** 社牛能直接拉社恐，但社恐没资格反过来拉社牛！（只有两人**都是社牛**时，才能互拉，这时才对称）
* **密度可达**（$\boldsymbol{x}_j$ 由 $\boldsymbol{x}_i$ 密度可达）= **“社牛 $\boldsymbol{x}_i$ 拉社牛 A，社牛 A 拉社牛 B……一路接力最后拉到了 $\boldsymbol{x}_j$”**
* **为什么通常也不对称？** 接力链条上前面的人必须全是社牛，只有最后一个 $\boldsymbol{x}_j$ 可以是社恐，所以社恐同样没法反向接力拉回 $\boldsymbol{x}_i$；但它满足**传递性**（你接力拉到他，他接力拉到我，那你就能接力拉到我）
* **密度相连**（$\boldsymbol{x}_i$ 与 $\boldsymbol{x}_j$ 密度相连）= **“两个社恐虽谁也拉不动谁，但只要有同一个社牛老大 $\boldsymbol{x}_k$，左边接力拉了 $\boldsymbol{x}_i$、右边接力拉了 $\boldsymbol{x}_j$，俩人就在同一个群里！”**
* **为什么对称？** “我和你是群友”反过来就是“你和我是群友”，根本不要求你俩谁是社牛

用一句话对应教材里的“簇”定义：**一个群（簇）里，任意两个人都是群友（连接性），而且只要能被群里社牛接力拉到的，一个都不能漏（最大性）**
### 4. 算法到底怎么一步步跑的？
1. **列社牛名单（第 1~7 行）**：全操场扫一遍，把所有 2 米内 $\ge MinPts$ 人的社牛挑出来，写进名单 $\Omega$
2. **建群发种子（第 11~13 行）**：从名单里随便抓一个社牛，让他建 1 号群，把他放进“待扩员队列” $Q$
3. **社牛接力滚雪球（第 14~21 行）**：每次从队列 $Q$ 队头叫出一个人：
* 如果他是**社牛**，就把他 2 米内还没进群的人全拉进 1 号群，并排到队尾继续检查；
* 如果他是**社恐**，就让他老实待在群里，**不准他再往外拉人**（这就是第 16 行 `if` 判断的作用，防止两个本来隔着空地的群通过社恐粘在一起）
4. **封群 & 下一轮（第 22~24 行）**：队列空了，说明 1 号群扩到头了！把 1 号群里的社牛从名单 $\Omega$ 里划掉；如果名单里还有别的社牛，再随便抓一个建 2 号群，重复滚雪球，直到名单清空。最后没进任何群的，自动成为噪声
### 5. 为什么这样就能搞定“月牙形 / S 形”数据？
想象操场上有一群人排成一条弯弯曲曲的长龙（比如 S 形，这就是**非凸形状**）因为长龙里大家挨得近，社牛就会**顺着长龙的弯道一个拉一个**，弯到哪儿就拉到哪儿，绝不会跨过旁边的空地乱拉别人


## 层次聚类
### 1. 一句话看懂 AGNES 在干嘛
以前的 $k$ 均值要你一开始就拍板分几组；**层次聚类（AGNES）不逼你做决定，它的玩法叫“每次挑离得最近的两拨人合体，一直合到最后，顺便画张族谱”**
### 2. 具体怎么合体？（就 3 步）
假设操场上站着 30 个人：

1. **先单干**：一开始谁也不认识谁，每个人自己算 1 支“单人小队”（共 30 队）
2. **找最近的合体**：全场扫一遍，哪两支队离得最近，就把他俩合并成 1 支队（现在剩 29 队）
3. **重复合体**：接着再找剩下的队伍里离得最近的俩合体（剩 28 队、27 队……），一直合到你满意的队数就停；或者干脆一路合到全操场变成 1 个大队

(顺便一提：这种“从小往大合”叫 **AGNES**；反过来一开始全班 1 个大队、每次把最不合群的拆成两半的，叫 **DIANA**。)
### 3. 队伍人变多后，怎么量“两支队离得近不近”？
两个人好量距离，拿尺子一量就行；但两支 5 人小队站一块儿，怎么算他俩的距离？教材给了**三种脾气的裁判**（单链接、全链接、均链接）：

* **最小距离（单链接）= “热心媒婆”**：只看两队里**挨得最近**的那一对人。只要他俩靠得够近，整两队立刻合并
* *人话槽点*：太容易被“带偏”。哪怕两拨人本来离得挺远，只要中间不小心站了一两个路人当桥梁，它就能顺着桥梁把两拨人硬扯成一条大长蛇
* **最大距离（全链接）= “严格教官”**：专盯两队里**离得最远**的那一对人。哪怕两队前排都快贴脸了，只要各自队尾那俩人离得远，就不算近、不准合并
* *人话槽点*：合出来的队伍特别紧实、抱成一团；但只要队里混进一个站得老远的“显眼包”（异常点），整个队就被拖后腿
* **平均距离（均链接）= “端水和事佬”**：两队所有人两两量一遍距离，最后算个平均数。最折中，不容易走极端

### 4. 课本里那个像门框一样的“树状图”是干嘛的？
如果你让 AGNES 从 30 个人一路合到只剩 1 个大队，它顺手画出来的那张图（**树状图**），其实就是一份“合体录像 / 家族族谱”：

* 越靠**底下**连起来的，说明这俩人原本离得贼近，最早就抱团了；
* 越靠**顶上**才连起来的，说明他俩本来离得远，是最后实在没得合了才勉强凑一块儿

**这张图最爽的地方**：录完这一遍，你想把这 30 个人分成 7 组，就拿把剪刀在树状图靠下的位置**横着剪一刀**；突然改主意想分 4 组，把剪刀**往上挪一挪再剪一刀**就行——完全不用重新算！
### 5. 它的两大硬伤
* **泼出去的水收不回来**：前期一旦把俩人合进一个队，后面就锁死了，哪怕后来发现分错了也**不能反悔拆开**（专业叫法叫“不可回溯”）
* **人一多就累死**：每次合体前都要把所有队伍两两比一遍距离，30 个人还行，要是来 10 万人，电脑直接算到天荒地老