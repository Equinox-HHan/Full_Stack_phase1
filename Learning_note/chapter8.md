# 集成学习
## 个体与集成
### 集成学习的基本概念
集成学习通过构建并结合多个学习器来完成学习任务

基本思想：先产生一组个体学习器后，按照某种策略将它们结合起来

1. 同质集成：个体学习器称为基学习器，学习算法称为基学习算法
2. 异质集成：个体学习器称为组件学习器
### 如何集成获得最佳性能
集成学习如何获得比最好单一学习器更优秀的性能呢

**个体学习器应该好而不同：个体学习器既要有一定的准确性，同时个体学习器之间要有多样性**

考虑二分类问题 $y \in \{-1, +1\}$ 和真实函数 $f$，假定基分类器的错误率为 $\epsilon$，即对每个基分类器 $h_i$ 有
$$P\left(h_i(\boldsymbol{x}) \neq f(\boldsymbol{x})\right) = \epsilon  \tag{8.1}$$
假设集成通过简单投票法结合 $T$ 个基分类器，若有超过半数的基分类器正确，则集成分类就正确：
$$H(\boldsymbol{x}) = \mathrm{sign}\left(\sum_{i=1}^T h_i(\boldsymbol{x})\right) \\tag{8.2}$$
假设基分类器的错误率相互独立，则由 Hoeffding 不等式可知集成的错误率为
$$
\begin{aligned}
P\left(H(\boldsymbol{x}) \neq f(\boldsymbol{x})\right) &= \sum_{k=0}^{\lfloor T/2 \rfloor} \binom{T}{k} (1-\epsilon)^k \epsilon^{T-k} \\
&\leqslant \exp\left(-\frac{1}{2} T (1 - 2\epsilon)^2\right) \
\end{aligned} \tag{8.3}
$$
随着集成中个体分类器数目 $T$ 增大，集成的错误率将指数级下降最终趋向于零

上面的分析假设：基学习器误差互相独立，在现实任务中这通常难以实现（所有基学习器都是为解决同一问题训练出来的）准确性和多样性本身就存在冲突，如何产生并结合好而不同的学习器是集成学习的核心研究

## Boosting
**个体学习器存在强依赖关系，必须串行生成的序列化方法**

**Boosting主要关注降低偏差**

Boosting算法工作机制：
1. 先按照初始训练集训练出一个基学习器
2. 对训练集样本分布进行调整：使得先前基学习器做错的训练样本后续受到更多关注
3. 基于调整后的训练样本训练下一个基学习器
4. 重复上述步骤直到基学习器数目达到指定`T`：对这`T`个基学习器加权结合
### 严谨数学推导
**统计视角（Statistical View）**：将 AdaBoost 推导为通过加性模型（Additive Model）**迭代最小化**指数损失函数（Exponential Loss Function）的过程

#### 1. 加性模型与指数损失函数（式 8.4 – 8.8）
训练集 $D = \{(\boldsymbol{x}_1, y_1), \dots, (\boldsymbol{x}_m, y_m)\}$，标签 $y_i \in \{-1, +1\}$，真实函数为 $f(\boldsymbol{x})$

AdaBoost 的加性模型将 $T$ 个基学习器做线性组合（式 8.4）：
$$H(\boldsymbol{x}) = \sum_{t=1}^{T} \alpha_t h_t(\boldsymbol{x})$$
最终分类输出为 $\text{sign}(H(\boldsymbol{x}))$，优化目标是指数损失函数（式 8.5）：
$$\ell_{\exp}(H \mid \mathcal{D}) = \mathbb{E}_{\boldsymbol{x} \sim \mathcal{D}} \left[ e^{-f(\boldsymbol{x}) H(\boldsymbol{x})} \right]$$

* **直观含义**：若 $H(\boldsymbol{x})$ 与 $f(\boldsymbol{x})$ 同号（分类正确），则 $f(\boldsymbol{x})H(\boldsymbol{x}) \gt 0$，且 $\vert{}H(\boldsymbol{x})\vert{}$（预测置信度）越大，损失 $e^{-\vert{}H(\boldsymbol{x})\vert{}}$ 越趋近于 0；反之若分类错误，损失呈指数级暴增

* **为什么能用它替代 0/1 损失？（一致性证明）**：
将期望按条件概率展开并对 $H(\boldsymbol{x})$ 求偏导（式 8.6）：
$$\frac{\partial \ell_{\exp}(H \mid \mathcal{D})}{\partial H(\boldsymbol{x})} = -e^{-H(\boldsymbol{x})} P(f(\boldsymbol{x})=1 \mid \boldsymbol{x}) + e^{H(\boldsymbol{x})} P(f(\boldsymbol{x})=-1 \mid \boldsymbol{x})$$
令偏导为 0，解得（式 8.7）：
$$H(\boldsymbol{x}) = \frac{1}{2} \ln \frac{P(f(\boldsymbol{x})=1 \mid \boldsymbol{x})}{P(f(\boldsymbol{x})=-1 \mid \boldsymbol{x})}$$
两边取符号函数（式 8.8）：
$$\text{sign}(H(\boldsymbol{x})) = \arg\max_{y \in \{-1, 1\}} P(f(\boldsymbol{x}) = y \mid \boldsymbol{x})$$
这恰好达到了**贝叶斯最优错误率**！说明最小化指数损失与最小化分类 0/1 损失是一致的（Consistent），且指数损失连续可微，数学性质极佳

#### 2. 基分类器权重 $\alpha_t$ 的推导（式 8.9 – 8.11）
AdaBoost 采用前向分步（Forward Stagewise）策略：每轮只求当前的 $h_t$ 和 $\alpha_t$

当第 $t$ 轮基分类器 $h_t$ 基于分布 $\mathcal{D}_t$ 训练出来后，其权重 $\alpha_t$ 应使 $\alpha_t h_t$ 最小化分布 $\mathcal{D}_t$ 上的指数损失（式 8.9）：
$$\begin{aligned} \ell_{\exp}(\alpha_t h_t \mid \mathcal{D}_t) &= \mathbb{E}_{\boldsymbol{x} \sim \mathcal{D}_t} \left[ e^{-f(\boldsymbol{x}) \alpha_t h_t(\boldsymbol{x})} \right] \\ &= \mathbb{E}_{\boldsymbol{x} \sim \mathcal{D}_t} \left[ e^{-\alpha_t} \mathbb{I}(f(\boldsymbol{x}) = h_t(\boldsymbol{x})) + e^{\alpha_t} \mathbb{I}(f(\boldsymbol{x}) \neq h_t(\boldsymbol{x})) \right] \\ &= e^{-\alpha_t}(1 - \epsilon_t) + e^{\alpha_t} \epsilon_t \end{aligned}$$
其中 $\epsilon_t = P_{\boldsymbol{x} \sim \mathcal{D}_t}(h_t(\boldsymbol{x}) \neq f(\boldsymbol{x}))$ 为 $h_t$ 在当前分布下的加权分类误差率

对 $\alpha_t$ 求导并令其为 0（式 8.10 – 8.11）：
$$\frac{\partial \ell_{\exp}(\alpha_t h_t \mid \mathcal{D}_t)}{\partial \alpha_t} = -e^{-\alpha_t}(1 - \epsilon_t) + e^{\alpha_t} \epsilon_t = 0 \implies \alpha_t = \frac{1}{2} \ln \left( \frac{1 - \epsilon_t}{\epsilon_t} \right)$$

* **物理意义**：当 $\epsilon_t \lt 0.5$（比随机猜好）时，$\alpha_t \gt 0$，且误差率 $\epsilon_t$ 越小，分类器权重 $\alpha_t$ 越大

#### 3. 样本分布 $\mathcal{D}_{t+1}$ 的推导（式 8.12 – 8.19）
获得前 $t-1$ 轮集成 $H_{t-1}$ 后，理想的下一轮基学习器 $h_t$ 应最小化 $H_{t-1} + h_t$ 的指数损失（式 8.12）：
$$\ell_{\exp}(H_{t-1} + h_t \mid \mathcal{D}) = \mathbb{E}_{\boldsymbol{x} \sim \mathcal{D}} \left[ e^{-f(\boldsymbol{x}) H_{t-1}(\boldsymbol{x})} e^{-f(\boldsymbol{x}) h_t(\boldsymbol{x})} \right]$$
利用二分类性质 $f^2(\boldsymbol{x}) = h_t^2(\boldsymbol{x}) = 1$，对 $e^{-f(\boldsymbol{x}) h_t(\boldsymbol{x})}$ 做二阶泰勒展开近似（式 8.13）：
$$\ell_{\exp}(H_{t-1} + h_t \mid \mathcal{D}) \simeq \mathbb{E}_{\boldsymbol{x} \sim \mathcal{D}} \left[ e^{-f(\boldsymbol{x}) H_{t-1}(\boldsymbol{x})} \left( 1 - f(\boldsymbol{x}) h_t(\boldsymbol{x}) + \frac{1}{2} \right) \right]$$
去掉与 $h$ 无关的常数项和正因子 $\mathbb{E}_{\boldsymbol{x} \sim \mathcal{D}}[e^{-f(\boldsymbol{x}) H_{t-1}(\boldsymbol{x})}]$，最小化上式等价于最大化（式 8.14 – 8.16）：
$$h_t(\boldsymbol{x}) = \arg\max_h \mathbb{E}_{\boldsymbol{x} \sim \mathcal{D}_t} [f(\boldsymbol{x}) h(\boldsymbol{x})]$$
这里顺理成章地定义出了第 $t$ 轮的样本分布（式 8.15）：
$$\mathcal{D}_t(\boldsymbol{x}) = \frac{\mathcal{D}(\boldsymbol{x}) e^{-f(\boldsymbol{x}) H_{t-1}(\boldsymbol{x})}}{\mathbb{E}_{\boldsymbol{x} \sim \mathcal{D}}[e^{-f(\boldsymbol{x}) H_{t-1}(\boldsymbol{x})}]}$$
又因为 $f(\boldsymbol{x}) h(\boldsymbol{x}) = 1 - 2\mathbb{I}(f(\boldsymbol{x}) \neq h(\boldsymbol{x}))$，最大化期望等价于**在分布 $\mathcal{D}_t$ 下最小化分类误差**（式 8.18）：
$$h_t(\boldsymbol{x}) = \arg\min_h \mathbb{E}_{\boldsymbol{x} \sim \mathcal{D}_t} \left[ \mathbb{I}(f(\boldsymbol{x}) \neq h(\boldsymbol{x})) \right]$$
最后，将 $H_t(\boldsymbol{x}) = H_{t-1}(\boldsymbol{x}) + \alpha_t h_t(\boldsymbol{x})$ 代入式 (8.15) 写递推关系，就得到了样本分布更新公式（式 8.19）：
$$\mathcal{D}_{t+1}(\boldsymbol{x}) = \mathcal{D}_t(\boldsymbol{x}) \cdot e^{-f(\boldsymbol{x}) \alpha_t h_t(\boldsymbol{x})} \cdot \frac{\mathbb{E}_{\boldsymbol{x} \sim \mathcal{D}}[e^{-f(\boldsymbol{x}) H_{t-1}(\boldsymbol{x})}]}{\mathbb{E}_{\boldsymbol{x} \sim \mathcal{D}}[e^{-f(\boldsymbol{x}) H_t(\boldsymbol{x})}]} = \frac{\mathcal{D}_t(\boldsymbol{x}) \exp(-\alpha_t f(\boldsymbol{x}) h_t(\boldsymbol{x}))}{Z_t}$$
其中 $Z_t$ 为规范化因子，保证 $\sum_i \mathcal{D}_{t+1}(\boldsymbol{x}_i) = 1$。分对时乘以 $e^{-\alpha_t}$（权重减小），分错时乘以 $e^{\alpha_t}$（权重增大）

### 算法核心符号
| 符号 / 步骤 | 数学表达式 | 含义与作用 |
| --- | --- | --- |
| **初始化分布** | $\mathcal{D}_1(\boldsymbol{x}_i) = \frac{1}{m}$ | 初始所有 $m$ 个样本权重均等 |
| **训练基分类器** | $h_t = \mathfrak{L}(D, \mathcal{D}_t)$ | 在当前样本分布 $\mathcal{D}_t$ 下最小化带权误差 |
| **计算误差率** | $\epsilon_t = \sum_{i=1}^m \mathcal{D}_t(\boldsymbol{x}_i) \mathbb{I}(h_t(\boldsymbol{x}_i) \neq y_i)$ | 错分样本的权重之和；若 $\epsilon_t \gt 0.5$ 则中止 |
| **分类器权重** | $\alpha_t = \frac{1}{2} \ln\left(\frac{1-\epsilon_t}{\epsilon_t}\right)$ | 误差越低，投票权重越高 |
| **更新样本分布** | $\mathcal{D}_{t+1}(\boldsymbol{x}_i) = \frac{\mathcal{D}_t(\boldsymbol{x}_i) \exp(-\alpha_t y_i h_t(\boldsymbol{x}_i))}{Z_t}$ | 错分样本权重放大，对分样本权重缩小 |
| **最终强分类器** | $H(\boldsymbol{x}) = \text{sign}\left(\sum_{t=1}^T \alpha_t h_t(\boldsymbol{x})\right)$ | 对 $T$ 个基学习器加权投票输出 |

### 手算实例：5 个样本走完 3 轮 AdaBoost
假设我们有 5 个样本，只有 1 个特征 $x$，真实标签 $y \in \{-1, +1\}$：

| 样本编号 $i$ | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| **特征 $x_i$** | $1$ | $2$ | $3$ | $4$ | $5$ |
| **真实标签 $y_i$** | $+1$ | $+1$ | $-1$ | $-1$ | $+1$ |

#### 初始化
5个样本初始权重均等：
$$\mathcal{D}_1 = [0.2,\; 0.2,\; 0.2,\; 0.2,\; 0.2]$$

##### 第 1 轮（$t=1$）
1. **找最优弱分类器 $h_1$**：在 $x = 2.5$ 处切一刀，规定 **$x \lt 2.5$ 判为 $+1$，否则判为 $-1$**
* $h_1$ 的预测：$[+1,\; +1,\; -1,\; -1,\; \mathbf{-1}]$
* 对比真实标签：$[+1,\; +1,\; -1,\; -1,\; \mathbf{+1}]$ $\implies$ 只有**样本 5 错了**！
2. **算加权误差率 $\epsilon_1$**：错分样本的权重之和 $\epsilon_1 = 0.2$
3. **算分类器权重 $\alpha_1$**：
$$\alpha_1 = \frac{1}{2}\ln\left(\frac{1 - 0.2}{0.2}\right) = \frac{1}{2}\ln 4 = \ln 2 \approx \mathbf{0.693}$$
4. **更新样本权重 $\mathcal{D}_2$**（此时 $e^{-\alpha_1} = e^{-\ln 2} = 0.5$，$e^{\alpha_1} = e^{\ln 2} = 2$）：
* 对分样本（1, 2, 3, 4）：$0.2 \times 0.5 = 0.1$
* 错分样本（5）：$0.2 \times 2 = 0.4$
* 归一化因子 $Z_1 = 0.1 + 0.1 + 0.1 + 0.1 + 0.4 = 0.8$
* 全部除以 $0.8$，得到新分布：
$$\mathcal{D}_2 = [0.125,\; 0.125,\; 0.125,\; 0.125,\; \mathbf{0.5}]$$
* **直观感受**：样本 5 刚才错了，权重瞬间从 $0.2$ 暴涨到 $0.5$，成了下一轮的“重点盯防对象”！

##### 第 2 轮（$t=2$）
1. **找最优弱分类器 $h_2$**：因为样本 5 占了一半权重，新分类器必须优先把样本 5 分对；在 $x = 4.5$ 处切一刀，规定 **$x \gt 4.5$ 判为 $+1$，否则判为 $-1$**
* $h_2$ 的预测：$[\mathbf{-1},\; \mathbf{-1},\; -1,\; -1,\; +1]$
* 对比真实标签：$[\mathbf{+1},\; \mathbf{+1},\; -1,\; -1,\; +1]$ $\implies$ **样本 1、2 错了**，样本 5 对了！
2. **算加权误差率 $\epsilon_2$**：$\epsilon_2 = 0.125 + 0.125 = 0.25$
3. **算分类器权重 $\alpha_2$**：
$$\alpha_2 = \frac{1}{2}\ln\left(\frac{1 - 0.25}{0.25}\right) = \frac{1}{2}\ln 3 \approx \mathbf{0.549}$$
4. **更新样本权重 $\mathcal{D}_3$**（此时 $e^{-\alpha_2} = \frac{1}{\sqrt{3}}$，$e^{\alpha_2} = \sqrt{3}$）：
* 错分样本（1, 2）：$0.125 \times \sqrt{3}$
* 对分样本（3, 4）：$0.125 / \sqrt{3}$；对分样本（5）：$0.5 / \sqrt{3}$
* 求和 $Z_2 = 2(0.125\sqrt{3}) + 2(0.125/\sqrt{3}) + 0.5/\sqrt{3} = 0.25\sqrt{3} + 0.75/\sqrt{3} = 0.5\sqrt{3}$
* 全部除以 $0.5\sqrt{3}$，根号奇迹般地全约掉了！得到新分布：
$$\mathcal{D}_3 = \left[\mathbf{0.25},\; \mathbf{0.25},\; \frac{1}{12},\; \frac{1}{12},\; \frac{1}{3}\right] \approx [\mathbf{0.25},\; \mathbf{0.25},\; 0.083,\; 0.083,\; \mathbf{0.333}]$$
### 第 3 轮（$t=3$）
1. **找最优弱分类器 $h_3$**：现在样本 1, 2, 5（全是 $+1$）的权重加起来高达 $0.25 + 0.25 + 0.333 = 0.833$！于是 $h_3$ 干脆在 $x = 0.5$ 处切一刀，规定 **$x \gt 0.5$ 全部判为 $+1$**
* $h_3$ 的预测：$[+1,\; +1,\; \mathbf{+1},\; \mathbf{+1},\; +1]$ $\implies$ 只有**样本 3、4 错了**
2. **算加权误差率 $\epsilon_3$**：$\epsilon_3 = \frac{1}{12} + \frac{1}{12} = \frac{1}{6} \approx 0.167$
3. **算分类器权重 $\alpha_3$**：
$$\alpha_3 = \frac{1}{2}\ln\left(\frac{5/6}{1/6}\right) = \frac{1}{2}\ln 5 \approx \mathbf{0.805}$$
### 终极验算：把 3 个弱分类器加权合并！
现在的强分类器得分公式是：
$$H(x) = 0.693\,h_1(x) + 0.549\,h_2(x) + 0.805\,h_3(x)$$
我们把 5 个样本逐一代入，再套上 $\text{sign}(H(x))$ 看最终结果：

| 样本 $x_i$ | $h_1$ 预测 | $h_2$ 预测 | $h_3$ 预测 | 加权总分 $H(x_i)$ | $\text{sign}(H(x_i))$ | 真实标签 $y_i$ | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **$1$** | $+1$ | $-1$ | $+1$ | $+0.693 - 0.549 + 0.805 = \mathbf{+0.949}$ | **$+1$** | $+1$ | 正确 |
| **$2$** | $+1$ | $-1$ | $+1$ | $+0.693 - 0.549 + 0.805 = \mathbf{+0.949}$ | **$+1$** | $+1$ | 正确 |
| **$3$** | $-1$ | $-1$ | $+1$ | $-0.693 - 0.549 + 0.805 = \mathbf{-0.437}$ | **$-1$** | $-1$ | 正确 |
| **$4$** | $-1$ | $-1$ | $+1$ | $-0.693 - 0.549 + 0.805 = \mathbf{-0.437}$ | **$-1$** | $-1$ | 正确 |
| **$5$** | $-1$ | $+1$ | $+1$ | $-0.693 + 0.549 + 0.805 = \mathbf{+0.661}$ | **$+1$** | $+1$ | 正确 |

单看 $h_1, h_2, h_3$ 每一个都很蠢（各自都错了一两个样本）但经过权重调整和加权投票后，**3 个弱分类器硬生生把非线性的 5 个点全部分对了**！

### 高频误区与工程/考试踩坑点（Gotchas）
1. **为什么 AdaBoost 通常用“弱分类器”（如决策树桩），而不用不剪枝的强决策树？**
* 如果基分类器太强（例如不剪枝决策树），很容易在训练集上达到 $\epsilon_t = 0$，代入公式 $\alpha_t = \frac{1}{2}\ln\frac{1-\epsilon_t}{\epsilon_t}$ 会导致 $\alpha_t \to +\infty$，整个集成退化为由这一个过拟合的基分类器决定，彻底失去集成的意义
2. **基学习器无法接受样本权重怎么办？（重赋权 vs 重采样）**
* 支持样本权重的算法（如决策树、逻辑回归）直接用**重赋权法（Re-weighting）**
* 不支持样本权重的算法（如某些原生 KNN 或神经网络实现）可改用**重采样法（Re-sampling）**，即按 $\mathcal{D}_t$ 重新采样出训练集
* **隐藏考点**：若某轮出现 $\epsilon_t \gt 0.5$，重赋权法只能直接中止（导致集成规模太小）；而重采样法可以通过重新采样获得“重启动”机会，避免训练过早停止
3. **统计视角的局限：为什么 AdaBoost 训练误差降为 0 后，继续增加 $T$ 泛化性能还能提升？**
* 基于指数损失的统计视角其实**无法完美解释**这一经典现象；真正能直观解释的是**间隔理论（Margin Theory）**——即使训练误差已为 0，继续迭代仍能持续增大样本的分类间隔，从而进一步提升泛化能力（但无限训练下去最终仍可能过拟合）

## Bagging和随机森林
### Bagging：
**主要关注降低方差：在容易受到样本扰动的学习器上效果更明显**

基于自助采样法：从包含 $m$ 个样本的数据集有放回的随机抽取 $m$ 次得到采样集

以此类推得到`T`个自助采样集，基于每个采样集训练`T`个基学习器

- 对分类任务采用简单投票法（少数服从多数）
- 对回归任务采用简单平均法

**由于自主采样会保留大约`36%`的样本未被采样，可利用这部分样本作为验证集评估泛化性能**

### 随机森林：Bagging的扩展变体
随机森林在以决策树为基学习器构建Bagging集成的基础上，进一步在决策树的训练过程中引入了随机属性选择

- 传统决策树：选择划分属性时在当前节点的属性集合中选择最优属性
- 随机森林基决策树：先从该结点的属性集合中随机选择一个包含k个属性的子集，再从这个子集中选择一个最优属性
    * `k==d`：基决策树构建和传统决策树一致
    * `k==1`：随机选择单个属性用于划分
    * 一般情况：$k=log_2d$

**相较于Bagging：随机森林的基学习器多样性不仅来源于样本扰动，同时增加了属性扰动**

- 随机森林起始性能相对差：引入属性扰动后随机森林个体学习器性能往往会下降
- 随着学习器数目增加：随机森林会收敛到更低的泛化误差
- 随机森林训练效率通常由于Bagging

## 结合策略
### 1. 为什么需要结合策略
**把多个模型拼在一起，凭什么比单个模型更强**

* **统计的原因（Statistical）**：学习任务的假设空间往往非常庞大，训练数据有限时，可能有多个不同的假设在训练集上表现完全一样；只选其中一个很可能在测试集上泛化不佳，将它们结合（相当于取中心区域）能显著降低误选风险
* **计算的原因（Computational）**：很多算法（如神经网络、决策树贪心划分）在优化时容易陷入局部极小点（Local Minima），且不同局部极小点的泛化能力天差地别，从不同起点多次运行并结合结果，可以平摊掉陷入糟糕局部极小的风险
* **表示的原因（Representational）**：真实的目标函数 $f$ 可能压根就不在单个基学习器的假设空间内（例如单棵决策树只能画轴平行边界，无法表示斜线）此时单个学习器再怎么调参都无效；但多个学习器线性/非线性组合后，**扩大了有效假设空间**，从而能逼近真实函数 $f$

### 2. 严谨数学与维度追踪（Math + Tensor Shape）
统一沿用教材符号体系：设集成包含 $T$ 个基学习器 $\{h_1, h_2, \dots, h_T\}$，其中第 $i$ 个学习器 $h_i$ 在样本 $\boldsymbol{x}$ 上的输出为 $h_i(\boldsymbol{x})$
#### 2.1 平均法（Averaging）—— 适用于数值型输出 $h_i(\boldsymbol{x}) \in \mathbb{R}$
1. **简单平均法（Simple Averaging）**（式 8.22）：
$$H(\boldsymbol{x}) = \frac{1}{T} \sum_{i=1}^{T} h_i(\boldsymbol{x})$$
* **符号说明**：$H(\boldsymbol{x})$ 为集成的最终数值预测；每个基学习器享有完全相同的权重 $\frac{1}{T}$

2. **加权平均法（Weighted Averaging）**（式 8.23）：
$$H(\boldsymbol{x}) = \sum_{i=1}^{T} w_i h_i(\boldsymbol{x})$$
* **符号与约束**：$w_i$ 为个体学习器 $h_i$ 的权重，通常施加**非负且归一约束**：
$$w_i \ge 0, \quad \sum_{i=1}^{T} w_i = 1$$
* **为什么必须要求 $w_i \ge 0$？**，必须使用非负权重才能保证集成性能优于单一最佳个体学习器
* **核心选型原则**：简单平均法是加权平均法令 $w_i = 1/T$ 的特例，且加权平均法可视为集成学习研究的基本出发点，但权重通常需从训练数据中学习（例如令权重与估计误差成反比）；当集成规模 $T$ 较大、样本不足或有噪声时，待估权重过多极易**过拟合**

因此：
* **个体学习器性能相近** $\rightarrow$ 宜用**简单平均法**；
* **个体学习器性能相差较大** $\rightarrow$ 宜用**加权平均法**

#### 2.2 投票法（Voting）—— 适用于分类任务
设类别标记集合为 $\{c_1, c_2, \dots, c_N\}$（共 $N$ 个类），将基学习器 $h_i$ 在样本 $\boldsymbol{x}$ 上的预测输出表示为一个 $N$ 维向量 $(h_i^1(\boldsymbol{x}); h_i^2(\boldsymbol{x}); \dots; h_i^N(\boldsymbol{x}))$，其中 $h_i^j(\boldsymbol{x})$ 表示 $h_i$ 在类别 $c_j$ 上的输出值

1. 绝对多数投票法：
$$H(\boldsymbol{x}) = \begin{cases} c_j, & \text{if } \sum_{i=1}^{T} h_i^j(\boldsymbol{x}) \gt 0.5 \sum_{k=1}^{N} \sum_{i=1}^{T} h_i^k(\boldsymbol{x}) \\ \text{reject}, & \text{otherwise} \end{cases}$$
* 某类得票**严格超过总票数一半**才预测为该类，否则**拒绝预测（reject）**

2. 相对多数投票法
$$H(\boldsymbol{x}) = c_{\mathop{\arg\max}_{j} \sum_{i=1}^{T} h_i^j(\boldsymbol{x})}$$
* 预测为得票最多的类；若多个类并列最高票则随机选一个；若任务不允许拒绝预测，绝对多数投票退化为相对多数投票，统称“多数投票法” 

3. 加权投票法
$$H(\boldsymbol{x}) = c_{\mathop{\arg\max}_{j} \sum_{i=1}^{T} w_i h_i^j(\boldsymbol{x})}$$
* 与加权平均法类似，赋予不同分类器权重 $w_i \ge 0$ 且 $\sum_{i=1}^{T} w_i = 1$

**输出值类型的两种形式（硬投票 vs 软投票）**：

* **类标记 —— 硬投票（Hard Voting）**：$h_i^j(\boldsymbol{x}) \in \{0, 1\}$，若 $h_i$ 将 $\boldsymbol{x}$ 判为 $c_j$ 则取 $1$，否则为 $0$
* **类概率 —— 软投票（Soft Voting）**：$h_i^j(\boldsymbol{x}) \in [0, 1]$，相当于对后验概率 $P(c_j \mid \boldsymbol{x})$ 的估计
* **概率校准（Calibration）**：某些学习器输出的是未规范化的置信度（如 SVM 的分类间隔值），必须先经过 **Platt 缩放（Platt Scaling）** 或 **等分回归（Isotonic Regression）** 校准后，才能当作类概率参与软投票

#### 2.3 学习法（Learning）—— 典型代表：Stacking
* **简单平均 / 多数投票**：强行假设所有基学习器水平一样，话语权均等；
* **加权平均 / 加权投票**：虽然给不同模型分配了权重 $w_i$，但本质上仍然只是简单的线性加权，且很难刻画“模型 A 在哪类样本上更靠谱、模型 B 在哪类样本上容易胡说”这种复杂的互补关系

#### 2.1 基础符号体系与算法流程（对齐西瓜书图 8.9）
给定初始训练集 $D = \{(\boldsymbol{x}_1, y_1), (\boldsymbol{x}_2, y_2), \dots, (\boldsymbol{x}_m, y_m)\}$，包含 $m$ 个样本（设原始特征矩阵 $\boldsymbol{X}$ 维度为 `[m, d]`，标签 $\boldsymbol{y}$ 维度为 `[m]`）；另有 $T$ 个**初级学习算法（Primary Learning Algorithm）** $\mathfrak{L}_1, \mathfrak{L}_2, \dots, \mathfrak{L}_T$（通常异质，也可同质）和 $1$ 个**次级学习算法（Meta-learner）** $\mathfrak{L}$

Stacking 的标准两层结构如下：

1. **第一层（训练初级学习器）**：在初始数据上用 $\mathfrak{L}_1, \dots, \mathfrak{L}_T$ 训练出初级学习器 $h_1, \dots, h_T$
2. **特征转换（生成次级训练集 $D'$）**：将每个样本 $\boldsymbol{x}_i$ 送入初级学习器，得到 $T$ 个预测输出 $z_{it} = h_t(\boldsymbol{x}_i)$，把它们拼成新的特征向量 $\boldsymbol{z}_i = (z_{i1}; z_{i2}; \dots; z_{iT})$，同时保留原始真实标记 $y_i$，构成次级训练集 $D' = \{(\boldsymbol{z}_i, y_i)\}_{i=1}^{m}$
3. **第二层（训练次级学习器）**：在 $D'$ 上运行 $\mathfrak{L}$ 得到次级学习器 $h' = \mathfrak{L}(D')$
4. **最终预测函数**：对新样本 $\boldsymbol{x}$，集成输出为：
$$H(\boldsymbol{x}) = h'\big(h_1(\boldsymbol{x}), h_2(\boldsymbol{x}), \dots, h_T(\boldsymbol{x})\big)$$


#### 2.2 关键防坑机制：为什么必须用 $k$ 折交叉验证构造 $D'$？

* **原因**：假设初级学习器里有一棵不剪枝的决策树，它把训练集 $D$ 死记硬背下来（训练集准确率 100%），而逻辑回归在训练集上只有 85% 准确率，如果直接拿训练集预测生成 $D'$，次级学习器 $h'$ 就会误以为“决策树永远是对的”，于是把权重几乎全押给决策树——一旦遇到未见过的测试样本，决策树泛化崩盘，整个 Stacking 跟着崩盘
* **标准解法（$k$ 折交叉验证）**：将 $D$ 随机划分为 $k$ 个大小相似的互斥子集 $D_1, D_2, \dots, D_k$。令第 $j$ 折的测试集为 $D_j$，训练集为 $\bar{D}_j = D \setminus D_j$。第 $t$ 个初级学习器在 $\bar{D}_j$ 上训练得到 $h_t^{(j)} = \mathfrak{L}_t(\bar{D}_j)$，然后去预测它**从未见过**的 $D_j$ 中的样本 $\boldsymbol{x}_i$，得到折外预测值 $z_{it} = h_t^{(j)}(\boldsymbol{x}_i)$，$k$ 折跑完后，所有 $m$ 个样本都恰好被“没见过自己的模型”预测过一次，拼成干净的次级训练集 $D' = \{(\boldsymbol{z}_i, y_i)\}_{i=1}^{m}$

#### 2.3 手算级全流程实例：6 个西瓜的 Stacking 实战 

假设我们要做一个“判断是否为好瓜”的二分类任务（$y=1$ 表示好瓜，$y=0$ 表示坏瓜）：

* **初始数据集 $D$**：共 $m = 6$ 个西瓜，每个西瓜有 $d = 2$ 个原始特征（密度、含糖率），特征矩阵 $\boldsymbol{X}$ 维度为 `[6, 2]`
* **初级学习算法（$T = 3$，异质）**：
* $\mathfrak{L}_1$：对数几率回归（LR，输出“是好瓜的概率”）
* $\mathfrak{L}_2$：决策树（DT，输出“是好瓜的概率”）
* $\mathfrak{L}_3$：支持向量机（SVM，经概率校准后输出“是好瓜的概率”）

* **交叉验证设置**：采用 **$k = 3$ 折交叉验证**，将 6 个样本均分为 3 折：
* $D_1 = \{\boldsymbol{x}_1, \boldsymbol{x}_2\}$，$D_2 = \{\boldsymbol{x}_3, \boldsymbol{x}_4\}$，$D_3 = \{\boldsymbol{x}_5, \boldsymbol{x}_6\}$

##### 第一步：逐折训练初级学习器，生成折外预测（Out-of-Fold）
* **第 1 折（$j=1$）**：
* 用 $\bar{D}_1 = D_2 \cup D_3 = \{\boldsymbol{x}_3, \boldsymbol{x}_4, \boldsymbol{x}_5, \boldsymbol{x}_6\}$（`[4, 2]`）分别训练出 $h_1^{(1)}, h_2^{(1)}, h_3^{(1)}$
* 让这三个模型去预测它们**没见过**的 $D_1 = \{\boldsymbol{x}_1, \boldsymbol{x}_2\}$，得到：
* 对 $\boldsymbol{x}_1$（真实 $y_1=1$）：LR 预测 $0.85$，DT 预测 $0.90$，SVM 预测 $0.80$ $\Rightarrow \boldsymbol{z}_1 = (0.85, 0.90, 0.80)$
* 对 $\boldsymbol{x}_2$（真实 $y_2=0$）：LR 预测 $0.20$，DT 预测 $0.70$（判断失误），SVM 预测 $0.15$ $\Rightarrow \boldsymbol{z}_2 = (0.20, 0.70, 0.15)$

* **第 2 折（$j=2$）**：
* 用 $\bar{D}_2 = D_1 \cup D_3 = \{\boldsymbol{x}_1, \boldsymbol{x}_2, \boldsymbol{x}_5, \boldsymbol{x}_6\}$ 训练出 $h_1^{(2)}, h_2^{(2)}, h_3^{(2)}$，去预测 $D_2 = \{\boldsymbol{x}_3, \boldsymbol{x}_4\}$：
* 对 $\boldsymbol{x}_3$（真实 $y_3=1$）：$\boldsymbol{z}_3 = (0.75, 0.40, 0.82)$（DT 又错判了）
* 对 $\boldsymbol{x}_4$（真实 $y_4=0$）：$\boldsymbol{z}_4 = (0.10, 0.20, 0.25)$

* **第 3 折（$j=3$）**：
* 用 $\bar{D}_3 = D_1 \cup D_2 = \{\boldsymbol{x}_1, \boldsymbol{x}_2, \boldsymbol{x}_3, \boldsymbol{x}_4\}$ 训练出 $h_1^{(3)}, h_2^{(3)}, h_3^{(3)}$，去预测 $D_3 = \{\boldsymbol{x}_5, \boldsymbol{x}_6\}$：
* 对 $\boldsymbol{x}_5$（真实 $y_5=1$）：$\boldsymbol{z}_5 = (0.90, 0.85, 0.88)$
* 对 $\boldsymbol{x}_6$（真实 $y_6=0$）：$\boldsymbol{z}_6 = (0.30, 0.60, 0.20)$


##### 第二步：拼装次级训练集 $D'$（特征维度变化：`[6, 2] -> [6, 3]`）
把 3 折的折外预测按原样本顺序拼起来，原始特征（密度、含糖率）被**替换**成了 3 个初级模型的预测概率，标签 $y_i$ 保持不变：

| 样本编号 | 新特征 $z_{i1}$ (LR 预测) | 新特征 $z_{i2}$ (DT 预测) | 新特征 $z_{i3}$ (SVM 预测) | 原始标签 $y_i$ |
| --- | --- | --- | --- | --- |
| $\boldsymbol{x}_1$ | 0.85 | 0.90 | 0.80 | **1 (好瓜)** |
| $\boldsymbol{x}_2$ | 0.20 | 0.70 | 0.15 | **0 (坏瓜)** |
| $\boldsymbol{x}_3$ | 0.75 | 0.40 | 0.82 | **1 (好瓜)** |
| $\boldsymbol{x}_4$ | 0.10 | 0.20 | 0.25 | **0 (坏瓜)** |
| $\boldsymbol{x}_5$ | 0.90 | 0.85 | 0.88 | **1 (好瓜)** |
| $\boldsymbol{x}_6$ | 0.30 | 0.60 | 0.20 | **0 (坏瓜)** |

##### 第三步：训练次级学习器 $h'$
把上面这张 `[6, 3]` 的表格喂给次级学习算法 $\mathfrak{L}$（例如**线性回归 / MLR**）
* 次级学习器观察这张表后，立刻能发现规律：$z_{i1}$（LR）和 $z_{i3}$（SVM）与真实标签 $y_i$ 高度正相关，而 $z_{i2}$（DT）在样本 2、3、6 上都出现了明显误判噪声较大
* 于是最小二乘法自动学出类似下面的元模型权重（仅作示意）：
$$h'(\boldsymbol{z}) = 0.48 z_1 + 0.04 z_2 + 0.52 z_3 - 0.03$$
* 可以看到，Stacking **不需要人工调权重**，自己就识别出了“决策树不太靠谱，应该主要听 LR 和 SVM 的”！

##### 第四步：测试阶段预测一个全新的西瓜 $\boldsymbol{x}_{\text{new}}$
现在市场上来了一个新西瓜 $\boldsymbol{x}_{\text{new}}$（维度 `[1, 2]`）

1. **生成新样本的次级特征 $\boldsymbol{z}_{\text{new}}$（`[1, 2] -> [1, 3]`）**：工程上有两种主流做法 `[资料外补充]`：
* **做法 A（全量重训，贴合图 8.9 思路）**：用全部 6 个训练样本 $D$ 重新训练最终版的 $h_1, h_2, h_3$，分别预测 $\boldsymbol{x}_{\text{new}}$ 得到 $(z_{\text{new},1}, z_{\text{new},2}, z_{\text{new},3})$，
* **做法 B（$k$ 折平均，Kaggle 竞赛最常用）**：不用重训，直接把第 1 步存下来的 3 折模型 $h_t^{(1)}, h_t^{(2)}, h_t^{(3)}$ 对 $\boldsymbol{x}_{\text{new}}$ 的预测结果求平均，作为 $z_{\text{new}, t}$

2. **送入次级学习器输出最终结果**：假设算出 $\boldsymbol{z}_{\text{new}} = (0.70, 0.20, 0.75)$，代入 $h'$：
$$H(\boldsymbol{x}_{\text{new}}) = 0.48 \times 0.70 + 0.04 \times 0.20 + 0.52 \times 0.75 - 0.03 = 0.704 \gt 0.5 \implies \text{预测为好瓜！}$$
（注意：如果刚才 DT 给出了很低的 0.20，用简单平均会被拉低到 0.55 边缘，而 Stacking 因为降低了 DT 的权重，依然稳稳给出 0.704 的高置信度。）

#### 2.4 次级学习器选型与 Stacking vs BMA（教材高频考点）
1. **初级输出与次级算法的最佳搭配**：研究表明，将初级学习器的**输出类概率**作为次级输入属性，并用多响应线性回归（Multi-response Linear Regression, MLR）作为次级学习算法效果较好
* **什么是 MLR？** 它是基于线性回归的分类器：对 $N$ 个类别分别做一次线性回归，训练时属于该类的样本目标值置为 $1$，其余类置为 $0$；测试时将样本分给输出值最大的那个类
* 在 MLR 中对不同类别使用不同的属性集效果更佳（如 WEKA 中的 StackingC 算法）
2. **Stacking vs 贝叶斯模型平均（Bayes Model Averaging, BMA）**：
* BMA 基于后验概率为不同模型赋予权重，本质上属于加权平均法的特殊实现
* 理论上，若**真实数据生成模型恰好在当前候选模型集合中，且数据噪声很少**，BMA 不差于 Stacking；但现实任务中往往无法满足这一理想条件，且 **BMA 对模型近似误差非常敏感**，因此实际应用中 **Stacking 通常优于 BMA，鲁棒性更强**
3. **次级学习器越复杂越好？错！**：次级训练集的特征维度 $T$ 通常很小（一般就 3～10 个初级模型），且各列高度相关（大家都在预测同一个目标）如果次级模型用深度决策树或复杂神经网络，极易对初级模型的微小波动过拟合；因此教材和工程中通常首选 **MLR、带 L2 正则的线性/逻辑回归**等简单线性模型
4. **数据量很小时硬上 Stacking**：教材开篇第一句就点明了前提——**“当训练数据很多时”**，数据很少时，做 $k$ 折切分会导致初级学习器训练不充分，次级学习器也学不稳，此时老老实实用简单平均或投票法往往效果更好

### 高频误区与工程/考试踩坑点（Gotchas）
1. **误区一：“加权平均法一定比简单平均法好”**
* **真相**：大错特错（期末简答/判断高频考点）加权平均法的权重需要额外从训练集估计，当基学习器数量 $T$ 很大、样本量有限或存在噪声时，学出的权重很容易**过拟合**，反而拉低泛化性能，个体性能相近时，简单平均法往往更稳健
2. **误区二：“软投票永远可以直接把不同模型的概率输出加起来”**
* **真相**：仅当基学习器**同质**（或概率经过一致校准）时才可直接相加。如果是**异质集成**（例如把朴素贝叶斯、SVM 和决策树的输出混在一起），不同算法估计出的类概率尺度含义不同，**不能直接比较**，通常需先转为类标记（最大概率置 $1$，其余置 $0$）再进行硬投票，或者先做概率校准
3. **误区三：“软投票要求每个分类器的概率估计非常准才有效”**
* **真相**：虽然单个分类器估计出的类概率值一般都不太准确，但大量实验表明，在同质集成中**基于类概率的软投票往往比基于类标记的硬投票性能更好**（因为概率保留了置信度信息，避免“以 0.51 险胜”和“以 0.99 完胜”拥有同等话语权）
4. **误区四：“实现 Stacking 时，直接拿初级学习器在训练集上的 `predict` 结果去训练次级学习器”**
* **真相**：这是最致命的**数据泄露（Data Leakage）**。如果初级学习器里有一棵过拟合的深决策树（训练集准确率 100%），次级学习器会误以为这棵树“绝对正确”，从而把几乎所有权重都押在它身上，导致测试集崩盘，必须使用 $k$ 折交叉验证的折外预测（Out-of-Fold）构造 $D'$


## 多样性

### 数学与核心拆解
#### 2.1 误差-分歧分解（Error-Ambiguity Decomposition）
这一部分用严格的数学推导，证明了回归任务中“好而不同”为什么必然能降低集成误差
#### 符号定义表

| 符号 | 含义说明 |
| --- | --- |
| $h_i(\boldsymbol{x})$ | 第 $i$ 个个体学习器对输入样本 $\boldsymbol{x} \in \mathbb{R}^d$ 的回归预测输出（$i = 1, 2, \dots, T$） |
| $w_i$ | 第 $i$ 个个体学习器的结合权重，满足 $w_i \ge 0$ 且 $\sum_{i=1}^T w_i = 1$ |
| $H(\boldsymbol{x})$ | 加权平均法结合产生的集成输出，即 $H(\boldsymbol{x}) = \sum_{i=1}^T w_i h_i(\boldsymbol{x})$ |
| $f(\boldsymbol{x})$ | 样本 $\boldsymbol{x}$ 对应的真实目标函数值 |
| $A(h_i \mid \boldsymbol{x})$ | 个体学习器 $h_i$ 在样本 $\boldsymbol{x}$ 上的**分歧（Ambiguity）**：$A(h_i \mid \boldsymbol{x}) = (h_i(\boldsymbol{x}) - H(\boldsymbol{x}))^2$（式 8.27） |
| $\bar{A}(h \mid \boldsymbol{x})$ | 集成在样本 $\boldsymbol{x}$ 上的加权平均分歧：$\bar{A}(h \mid \boldsymbol{x}) = \sum_{i=1}^T w_i A(h_i \mid \boldsymbol{x}) = \sum_{i=1}^T w_i (h_i(\boldsymbol{x}) - H(\boldsymbol{x}))^2$（式 8.28） |
| $E(h_i \mid \boldsymbol{x}), E(H \mid \boldsymbol{x})$ | 个体学习器 $h_i$ 与集成 $H$ 在样本 $\boldsymbol{x}$ 上的平方误差：$E(h_i \mid \boldsymbol{x}) = (f(\boldsymbol{x}) - h_i(\boldsymbol{x}))^2$（式 8.29），$E(H \mid \boldsymbol{x}) = (f(\boldsymbol{x}) - H(\boldsymbol{x}))^2$（式 8.30） |
| $\bar{E}(h \mid \boldsymbol{x})$ | 个体学习器在样本 $\boldsymbol{x}$ 上平方误差的加权均值：$\bar{E}(h \mid \boldsymbol{x}) = \sum_{i=1}^T w_i E(h_i \mid \boldsymbol{x})$ |
| $p(\boldsymbol{x})$ | 样本空间中样本 $\boldsymbol{x}$ 的概率密度函数 |
| $E_i, A_i, E$ | 全样本空间积分后的个体泛化误差 $E_i = \int E(h_i \mid \boldsymbol{x}) p(\boldsymbol{x})\mathrm{d}\boldsymbol{x}$、个体分歧 $A_i = \int A(h_i \mid \boldsymbol{x}) p(\boldsymbol{x})\mathrm{d}\boldsymbol{x}$、集成泛化误差 $E = \int E(H \mid \boldsymbol{x}) p(\boldsymbol{x})\mathrm{d}\boldsymbol{x}$
#### 完整无跳步推导（式 8.31 $\to$ 式 8.36）
**第一步：展开集成在单样本 $\boldsymbol{x}$ 上的分歧 $\bar{A}(h \mid \boldsymbol{x})$**
利用 $\sum_{i=1}^T w_i = 1$ 与 $H(\boldsymbol{x}) = \sum_{i=1}^T w_i h_i(\boldsymbol{x})$：
$$\begin{aligned} \bar{A}(h \mid \boldsymbol{x}) &= \sum_{i=1}^T w_i \big(h_i(\boldsymbol{x}) - H(\boldsymbol{x})\big)^2 \\ &= \sum_{i=1}^T w_i \Big( h_i(\boldsymbol{x})^2 - 2 h_i(\boldsymbol{x}) H(\boldsymbol{x}) + H(\boldsymbol{x})^2 \Big) \\ &= \sum_{i=1}^T w_i h_i(\boldsymbol{x})^2 - 2 H(\boldsymbol{x}) \underbrace{\sum_{i=1}^T w_i h_i(\boldsymbol{x})}_{= \, H(\boldsymbol{x})} + H(\boldsymbol{x})^2 \underbrace{\sum_{i=1}^T w_i}_{= \, 1} \\ &= \sum_{i=1}^T w_i h_i(\boldsymbol{x})^2 - 2 H(\boldsymbol{x})^2 + H(\boldsymbol{x})^2 \\ &= \sum_{i=1}^T w_i h_i(\boldsymbol{x})^2 - H(\boldsymbol{x})^2 \end{aligned}$$

**第二步：展开单样本上的“个体加权误差”减去“集成误差”**
$$\begin{aligned} \bar{E}(h \mid \boldsymbol{x}) - E(H \mid \boldsymbol{x}) &= \sum_{i=1}^T w_i \big(f(\boldsymbol{x}) - h_i(\boldsymbol{x})\big)^2 - \big(f(\boldsymbol{x}) - H(\boldsymbol{x})\big)^2 \\ &= \sum_{i=1}^T w_i \Big( f(\boldsymbol{x})^2 - 2 f(\boldsymbol{x}) h_i(\boldsymbol{x}) + h_i(\boldsymbol{x})^2 \Big) - \Big( f(\boldsymbol{x})^2 - 2 f(\boldsymbol{x}) H(\boldsymbol{x}) + H(\boldsymbol{x})^2 \Big) \\ &= f(\boldsymbol{x})^2 \underbrace{\sum_{i=1}^T w_i}_{= \, 1} - 2 f(\boldsymbol{x}) \underbrace{\sum_{i=1}^T w_i h_i(\boldsymbol{x})}_{= \, H(\boldsymbol{x})} + \sum_{i=1}^T w_i h_i(\boldsymbol{x})^2 - f(\boldsymbol{x})^2 + 2 f(\boldsymbol{x}) H(\boldsymbol{x}) - H(\boldsymbol{x})^2 \\ &= \sum_{i=1}^T w_i h_i(\boldsymbol{x})^2 - H(\boldsymbol{x})^2 \end{aligned}$$

**第三步：联立两式，推广至全样本空间**
对比第一步与第二步的化简结果，二者完全相等，于是得到单样本上的恒等式（式 8.31）：
$$\bar{A}(h \mid \boldsymbol{x}) = \bar{E}(h \mid \boldsymbol{x}) - E(H \mid \boldsymbol{x})$$
该式对样本空间中所有样本 $\boldsymbol{x}$ 均成立，两边同乘概率密度 $p(\boldsymbol{x})$ 并在全样本空间上积分（式 8.32）：
$$\sum_{i=1}^T w_i \int A(h_i \mid \boldsymbol{x}) p(\boldsymbol{x})\mathrm{d}\boldsymbol{x} = \sum_{i=1}^T w_i \int E(h_i \mid \boldsymbol{x}) p(\boldsymbol{x})\mathrm{d}\boldsymbol{x} - \int E(H \mid \boldsymbol{x}) p(\boldsymbol{x})\mathrm{d}\boldsymbol{x}$$
代入 $E_i, A_i, E$ 的定义，并记个体泛化误差的加权均值为 $\bar{E} = \sum_{i=1}^T w_i E_i$、加权分歧值为 $\bar{A} = \sum_{i=1}^T w_i A_i$，移项即得著名的 **误差-分歧分解公式（式 8.36）**：
$$E = \bar{E} - \bar{A}$$
* **物理意义**：集成的泛化误差 $E$ 等于个体平均泛化误差 $\bar{E}$ 减去个体分歧（多样性）$\bar{A}$ ，因此**个体越准确（$\bar{E}$ 越小）、个体间差异越大（$\bar{A}$ 越大），集成泛化误差 $E$ 就越小**

1. 以上推导只适用于回归学习，难以推广到分类任务
2. 现实任务中难以直接对 $\bar{E} - \bar{A}$ 进行优化
### 2.2 多样性度量（Diversity Measure）
对于二分类任务 $y_i \in \{-1, +1\}$，典型做法是考察任意两个分类器 $h_i$ 与 $h_j$ 在含 $m$ 个样本的数据集 $D$ 上的成对型（Pairwise）相似/不相似性，先构造二者的 **预测结果列联表（Contingency Table）**（满足 $a+b+c+d=m$）：

|  | $h_i = +1$ | $h_i = -1$ |
| --- | --- | --- |
| **$h_j = +1$** | $a$（均预测为正类） | $c$（$h_i$ 负、$h_j$ 正） |
| **$h_j = -1$** | $b$（$h_i$ 正、$h_j$ 负） | $d$（均预测为反类） |

基于列联表的 4 种核心度量如下：

| 度量名称 | 核心公式 | 值域 | 多样性判读与关键说明 |
| --- | --- | --- | --- |
| **不合度量**<br><br>| $dis_{ij} = \dfrac{b+c}{m}$ （式 8.37） | $[0, 1]$ | 预测不一致的样本占比；**值越大，多样性越大** |
| **相关系数**<br><br>| $\rho_{ij} = \dfrac{ad - bc}{\sqrt{(a+b)(a+c)(c+d)(b+d)}}$ （式 8.38） | $[-1, 1]$ | 无关时为 $0$，正相关为正，负相关为负；**值越小（越负），多样性越大** |
| **$Q$-统计量**<br><br>| $Q_{ij} = \dfrac{ad - bc}{ad + bc}$ （式 8.39） | $[-1, 1]$ | 与 $\rho_{ij}$ 符号相同，计算更简洁；**值越小，多样性越大** |
| **$\kappa$-统计量**<br><br>| $\kappa = \dfrac{p_1 - p_2}{1 - p_2}$ （式 8.40） | 常见 $[0, 1]$，可取负值 | $p_1 = \dfrac{a+d}{m}$ 是实际一致率（联合概率）；<br>

<br>$p_2 = \dfrac{(a+b)(a+c)+(c+d)(b+d)}{m^2}$ 是假设两分类器独立时**偶然达成一致**的概率<br>

<br>完全一致时 $\kappa=1$；仅偶然一致时 $\kappa=0$；低于偶然一致时 $\kappa<0$；**$\kappa$ 越小，多样性越大**

* **$\kappa$-误差图（Kappa-Error Diagram，图 8.10）**：将集成中每一对分类器 $(h_i, h_j)$ 画成二维散点图上的一个点，**横坐标为 $\kappa$ 值，纵坐标为两者的平均误差**，点云越靠下，个体准确性越高；点云越靠左，多样性越大——理想集成的点云应尽量聚集在**左下角**

### 2.3 多样性增强（Diversity Enhancement）
如何在训练阶段主动制造“不同”？核心思路是在学习过程中引入随机性，教材总结了 4 类扰动机制：

| 扰动类型 | 核心做法 | 代表算法 / 机制 | 适用条件与关键细节 |
| --- | --- | --- | --- |
| **1. 数据样本扰动** | 对初始训练集采样，生成不同数据子集训练基学习器 | Bagging（自助采样）、AdaBoost（序列采样） | 仅对**不稳定基学习器**（决策树、神经网络）有效；对**稳定基学习器**（线性学习器、SVM、朴素贝叶斯、$k$ 近邻）效果有限 |
| **2. 输入属性扰动** | 从初始属性中抽取不同属性子集（子空间 Subspace）提供不同观察视角 | **随机子空间（Random Subspace）** 算法（图 8.11） | 适合**高维、含大量冗余属性**的数据（同时省算力）；若属性少或无冗余则不宜使用。**测试时必须对样本做同样的属性映射** |
| **3. 输出表示扰动** | 操纵训练样本的标记或输出形式 | **翻转法（Flipping Output）** 随机改部分标记；**输出调制法（Output Smearing）** 分类转回归；**ECOC** 纠错输出码拆解多分类 | 虽然翻转法在局部引入了标记噪声，但从集成全局视角能有效拉开基学习器差异 |
| **4. 算法参数扰动** | 随机设置不同的超参数、初始权值，或替换算法内部组件（如决策树属性选择机制） | **负相关法（Negative Correlation）** 用正则项强制神经网络参数不同 | 单一学习器做交叉验证调参时本就会训多个模型，集成只是把它们全用起来，因此**实际计算开销并不比单模型大很多**

> **组合使用**：不同扰动机制可以叠加，例如 **随机森林（Random Forest）** 就同时结合了**数据样本扰动**（自助采样）与**输入属性扰动**（节点划分时随机选属性子集）
## 4. 高频误区与考试/工程踩坑点（Gotchas）

1. **误区：把 $E = \bar{E} - \bar{A}$ 直接当损失函数去优化？**
* **绝对不行**，有三大硬伤（高频简答题考点）：
    1. $\bar{E}$ 和 $\bar{A}$ 定义在未知的**整个样本空间**上，无法直接求积分；
    2. $\bar{A}$ 依赖于最终集成 $H(\boldsymbol{x})$，必须在集成构造完毕后才能估计，不是可直接操作的优化量；
    3. 整个推导只适用于**回归任务**（平方误差），无法直接推广到分类任务
2. **误区：对所有模型都无脑套用 Bagging（数据样本扰动）**
* Bagging 依赖数据采样制造多样性，对决策树、神经网络这类**不稳定基学习器**效果极佳；但对 SVM、线性回归、朴素贝叶斯、$k$ 近邻等**稳定基学习器**，样本扰动几乎不改变决策边界，强行 Bagging 收益很小，此时应换用**输入属性扰动**（如随机子空间）等机制
3. **前沿认知**：8.6 节特别指出，现有的成对型多样性度量都存在显著缺陷，**“如何从本质上理解并刻画多样性”被公认为集成学习领域的“圣杯问题”**



