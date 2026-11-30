# 支持向量机
## 间隔与支持向量
给定训练集 $$D=\{(X_1,y_1),(X_2,y_2)......(X_m,y_m)\}，其中 y_i\in \{-1,+1\}$$
分类学习的思想就是找到一个超平面能正确将两类样本点分开

直观上理解应该去寻找两类样本点最中间的超平面，因为这个超平面的泛化能力是最强的

超平面可以用以下数学公式表示：
$$\boldsymbol{w}^{\mathrm{T}}\boldsymbol{x} + b = 0 $$
$\boldsymbol{w} = (w_1; w_2; \dots; w_d)$ 为法向量，决定了超平面的方向；$b$ 为位移项，决定了超平面与原点之间的距离

根据点到直线的距离公式很明显可得：任意样本点到超平面的直线距离为
$$r = \frac{\vert{}\boldsymbol{w}^{\mathrm{T}}\boldsymbol{x} + b\vert{}}{\Vert{}\boldsymbol{w}\Vert{}}$$
假设超平面 $(\boldsymbol{w}, b)$ 能将训练样本正确分类，即对于 $(\boldsymbol{x}_i, y_i) \in D$，若 $y_i = +1$，则有 $\boldsymbol{w}^{\mathrm{T}}\boldsymbol{x}_i + b > 0$；若 $y_i = -1$，则有 $\boldsymbol{w}^{\mathrm{T}}\boldsymbol{x}_i + b < 0$

利用直线的放缩性质(等号左右同时乘某一个倍数直线不发生改变)我们规定：
$$\begin{cases} \boldsymbol{w}^{\mathrm{T}}\boldsymbol{x}_i + b \geqslant +1, & y_i = +1 \ ; \\ \boldsymbol{w}^{\mathrm{T}}\boldsymbol{x}_i + b \leqslant 
-1, & y_i = -1\end{cases}$$
距离划分超平面最近的样本点使上述不等式等号成立，这些最近样本点称为支持向量

两个异类支持向量到划分超平面距离之和为(这个距离被称为间隔)
$$\gamma = \frac{2}{\Vert{}\boldsymbol{w}\Vert{}}$$
要尽可能将两类样本点分开就是要最大化间隔，欲找到具有“最大间隔”的划分超平面，也就是要找到能满足式中约束的参数 $\boldsymbol{w}$ 和 $b$，使得 $\gamma$ 最大
$$
\begin{aligned}
\max_{\boldsymbol{w}, b} \quad & \frac{2}{\|\boldsymbol{w}\|} \tag{6.5} \\
\text{s.t.} \quad & y_i(\boldsymbol{w}^{\mathrm{T}}\boldsymbol{x}_i + b) \geqslant 1, \quad i = 1, 2, \dots, m.
\end{aligned}
$$

显然，为了最大化间隔，仅需最大化 $\|\boldsymbol{w}\|^{-1}$，这等价于最小化 $\|\boldsymbol{w}\|^2$ 于是，式 (6.5) 可重写为

$$
\begin{aligned}
\min_{\boldsymbol{w}, b} \quad & \frac{1}{2} \|\boldsymbol{w}\|^2 \tag{6.6} \\
\text{s.t.} \quad & y_i(\boldsymbol{w}^{\mathrm{T}}\boldsymbol{x}_i + b) \geqslant 1, \quad i = 1, 2, \dots, m.
\end{aligned}
$$
## 对偶问题
我们希望对目标函数(6.6)求解得到最终模型
$$f(\boldsymbol{x})=\boldsymbol{w}^{\mathrm{T}}\boldsymbol{x} + b $$
注意到目标函数是凸函数可以优化计算，我们选择使用更加高效的计算方法

最终目标：**算出超平面 $f(\boldsymbol{x}) = \boldsymbol{w}^{\mathrm{T}}\boldsymbol{x} + b$ 里的参数 $\boldsymbol{w}$ 和 $b$**
### 第一步：为什么不直接解式 (6.6)，要绕弯子搞“对偶问题”？（图 1）

原来的式 (6.6) 要在 $m$ 个不等式约束下求 $\frac{1}{2}\|\boldsymbol{w}\|^2$ 的最小值，直接硬解不等式很麻烦，而且为了以后能处理非线性分类（核函数），数学家发明了一个“乾坤大挪移”：**用拉格朗日乘子法，把有约束的问题变成无约束的式子，再把求 $(\boldsymbol{w}, b)$ 转化成求 $\boldsymbol{\alpha}$**

#### 1. 构造拉格朗日函数：式 (6.8)
$$L(\boldsymbol{w}, b, \boldsymbol{\alpha}) = \frac{1}{2}\|\boldsymbol{w}\|^2 + \sum_{i=1}^{m}\alpha_i\left(1 - y_i(\boldsymbol{w}^{\mathrm{T}}\boldsymbol{x}_i + b)\right)$$
* **通俗理解**：原来要求每个样本都满足 $y_i(\boldsymbol{w}^{\mathrm{T}}\boldsymbol{x}_i + b) \ge 1$，移项就是 $1 - y_i(\boldsymbol{w}^{\mathrm{T}}\boldsymbol{x}_i + b) \le 0$
* 我们给每个样本配一个“罚款系数” $\alpha_i \ge 0$：如果某个点违反了规定（导致括号里 $> 0$），乘上 $\alpha_i$ 就会让总目标 $L$ 变大（相当于罚款）

#### 2. 书里省略的求偏导过程：怎么得到式 (6.9) 和 (6.10)？
对偶问题的做法是：先假设 $\boldsymbol{\alpha}$ 固定不变，求 $L$ 关于 $\boldsymbol{w}$ 和 $b$ 的最小值（高中知识：求导等于 0 处取极值）

* **对 $\boldsymbol{w}$ 求偏导**：
  * $\frac{1}{2}\|\boldsymbol{w}\|^2$ 求导，把平方的 $2$ 放下来和 $\frac{1}{2}$ 约掉，剩下 $\boldsymbol{w}$
  * 后面那一项展开是 $\sum \alpha_i - \sum \alpha_i y_i \boldsymbol{w}^{\mathrm{T}}\boldsymbol{x}_i - \sum \alpha_i y_i b$，只有中间一项带 $\boldsymbol{w}$，求导后剩下 $-\sum \alpha_i y_i \boldsymbol{x}_i$
  * 令导数 $= 0$：$\boldsymbol{w} - \sum_{i=1}^m \alpha_i y_i \boldsymbol{x}_i = 0 \implies$ **得到式 (6.9)：$\boldsymbol{w} = \sum_{i=1}^m \alpha_i y_i \boldsymbol{x}_i$**
* **对 $b$ 求偏导**：
  * 整个式 (6.8) 里只有 $-\sum \alpha_i y_i b$ 带着 $b$，对 $b$ 求导直接剩下 $-\sum \alpha_i y_i$
  * 令导数 $= 0 \implies$ **得到式 (6.10)：$0 = \sum_{i=1}^m \alpha_i y_i$**

#### 3. 书里又省略的代入化简：怎么得到式 (6.11)？
把刚才展开的式 (6.8) 拿过来，把式 (6.9) 和 (6.10) 塞进去，消掉 $\boldsymbol{w}$ 和 $b$：
$$L = \frac{1}{2}\boldsymbol{w}^{\mathrm{T}}\boldsymbol{w} + \sum_{i=1}^m \alpha_i - \boldsymbol{w}^{\mathrm{T}}\underbrace{\left(\sum_{i=1}^m \alpha_i y_i \boldsymbol{x}_i\right)}_{\text{这就是 }\boldsymbol{w}\text{ 啊！}} - b\underbrace{\left(\sum_{i=1}^m \alpha_i y_i\right)}_{\text{等于 }0}$$
* 最后一项直接变成 $0$，**$b$ 成功消失了！**
* 第三项变成 $-\boldsymbol{w}^{\mathrm{T}}\boldsymbol{w} = -\|\boldsymbol{w}\|^2$
* 第一项和第三项合并：$\frac{1}{2}\|\boldsymbol{w}\|^2 - \|\boldsymbol{w}\|^2 = -\frac{1}{2}\|\boldsymbol{w}\|^2$
* 再把 $\boldsymbol{w} = \sum \alpha_i y_i \boldsymbol{x}_i$ 代入 $\|\boldsymbol{w}\|^2 = \boldsymbol{w}^{\mathrm{T}}\boldsymbol{w}$ 中（两个求和相乘，为了区分下标，一个用 $i$ 一个用 $j$，就像 $(a+b)(a+b)$ 展开一样）：
  $$\|\boldsymbol{w}\|^2 = \left(\sum_{i=1}^m \alpha_i y_i \boldsymbol{x}_i^{\mathrm{T}}\right)\left(\sum_{j=1}^m \alpha_j y_j \boldsymbol{x}_j\right) = \sum_{i=1}^m \sum_{j=1}^m \alpha_i \alpha_j y_i y_j \boldsymbol{x}_i^{\mathrm{T}}\boldsymbol{x}_j$$
* 于是 $L$ 就变成了 **式 (6.11)**：我们要找一组 $\boldsymbol{\alpha}$，让 $\sum \alpha_i - \frac{1}{2} \sum\sum \alpha_i \alpha_j y_i y_j \boldsymbol{x}_i^{\mathrm{T}}\boldsymbol{x}_j$ **最大化**
### 第二步：惊人的发现——“支持向量”与 KKT 条件（图 2）
把 $\boldsymbol{w} = \sum \alpha_i y_i \boldsymbol{x}_i$ 代回原来的直线方程，就得到 **式 (6.12)**：
$$f(\boldsymbol{x}) = \sum_{i=1}^m \alpha_i y_i \boldsymbol{x}_i^{\mathrm{T}}\boldsymbol{x} + b$$
接着书上给出了 **KKT 条件式 (6.13)**（这是带不等式约束的优化问题能拿到最优解的“充要体检标准”）：
1. $\alpha_i \ge 0$（罚款系数非负）
2. $y_i f(\boldsymbol{x}_i) - 1 \ge 0$（每个点都必须老老实实待在安全区外）
3. $\alpha_i (y_i f(\boldsymbol{x}_i) - 1) = 0$（**最关键的一条**：两个数相乘等于 0，至少有一个是 0！）

**这说明了一个超级厉害的性质**：
* 如果一个样本点离分界线很远（$y_i f(\boldsymbol{x}_i) > 1$），说明括号里**不等于 0**，为了满足第 3 条相乘等于 0，它的 **$\alpha_i$ 必须等于 0**！在式 (6.12) 求和时，它乘以 $0$ 就没了，说明**远离边界的点对确定分界线毫无贡献**
* 只有当 $\alpha_i > 0$ 时，括号里才必须等于 0，即 $y_i f(\boldsymbol{x}_i) = 1$——说明这个点**刚好踩在马路边缘上，它就是支持向量**！
### 第三步：到底怎么算出所有的 $\alpha_i$？—— SMO 算法（图 3、图 4）
现在我们的目标很明确了：只要解出式 (6.11) 里的 $\alpha_1, \alpha_2, \dots, \alpha_m$ 就行了

但样本可能有几万个，也就是有几万个未知数 $\alpha$，同时算太慢了，于是天才们想出了 **SMO 算法**
#### 1. 核心思想：每次只调“两个”数
你可能想问：“每次只调 1 个 $\alpha_i$，把其他固定住，不行吗？”
**不行！** 因为式 (6.11) 有个死约束：$\sum_{i=1}^m \alpha_i y_i = 0$
这就好比 10 个人凑份子必须凑够 0 元，如果你把前 9 个人出的钱都锁死了，第 10 个人出多少钱其实已经**被迫固定了**，他根本动弹不得！
所以，**至少要同时挑出两个人（$\alpha_i$ 和 $\alpha_j$）**，把其他 $m-2$ 个人锁死，让这两个人像“跷跷板”一样此消彼长，才能保证总和依然为 0
#### 2. 怎么挑这两个人？（图 3 文字部分）
* **挑第一个 $\alpha_i$**：挑那个**违反 KKT 条件（式 6.13）最严重**的。哪里病得最重就先治哪里，这样优化进步最快
* **挑第二个 $\alpha_j$**：挑一个对应样本和第一个点**间隔最大（长得最不一样）**的，这样一次调整能迈出最大的一步
#### 3. 锁住其他人后，怎么算出 $\alpha_i$ 和 $\alpha_j$？（式 6.14 ~ 6.16）
把除了 $i$ 和 $j$ 以外的所有 $\alpha_k$ 看作固定常数，它们的加和记作常数 $c$（式 6.15），那么约束就变成了初中二元一次方程 **式 (6.16)**：
$$\alpha_i y_i + \alpha_j y_j = c$$
因为 $y_j$ 只能是 $+1$ 或者 $-1$，所以 $y_j^2 = 1$。我们把 $\alpha_j$ 用 $\alpha_i$ 表示出来：
$$\alpha_j = y_j(c - \alpha_i y_i)$$
把这个式子代回到庞大的式 (6.11) 中——**奇迹发生了**：
原本几万个未知数的复杂公式，因为其他 $\alpha$ 全是已知常数，而 $\alpha_j$ 又换成了 $\alpha_i$，整个式 (6.11) 瞬间退化成了一个**只有 $\alpha_i$ 这一个未知数的初中一元二次函数**（类似 $A\alpha_i^2 + B\alpha_i + C$ 的抛物线）！

* 求抛物线的最大值？初中生都会！直接算顶点坐标 $-\frac{B}{2A}$ 就行（学名叫“闭式解”），然后再结合 $\alpha_i \ge 0$ 和 $\alpha_j \ge 0$ 给出的范围上下限卡一下边界
* 算出新的 $\alpha_i$ 后，代回 $\alpha_j = y_j(c - \alpha_i y_i)$ 就算出了新的 $\alpha_j$。
* 不断重复“挑两个 $\rightarrow$ 算抛物线顶点”的过程，直到所有 $\alpha$ 都满足 KKT 条件不再变化，**所有的 $\alpha_i$ 就全部解出来了！**

### 第四步：最后一步，怎么求出 $b$？（图 4：式 6.17 ~ 6.18）
现在所有的 $\alpha_i$ 都知道了，只剩下最后一条鱼：偏移项 $b$

我们从解出来的 $\alpha$ 里，随便找一个 $\alpha_s > 0$ 的点（也就是支持向量，记所有支持向量的集合为 $S$）根据前面 KKT 条件知道，支持向量一定满足 $y_s f(\boldsymbol{x}_s) = 1$

把式 (6.12) 代入，就得到 **式 (6.17)**（因为非支持向量的 $\alpha_i = 0$，求和只需要写 $i \in S$）：
$$y_s \left(\sum_{i \in S} \alpha_i y_i \boldsymbol{x}_i^{\mathrm{T}}\boldsymbol{x}_s + b\right) = 1$$

#### 书里省略的一步代数变换：怎么变成式 (6.18)？
* 在式 (6.17) 两边同时乘以 $y_s$
* 因为标签 $y_s$ 不是 $+1$ 就是 $-1$，所以 **$y_s \times y_s = 1$**！
* 左边括号外面的 $y_s$ 消失了，右边变成了 $1 \times y_s = y_s$：
  $$\sum_{i \in S} \alpha_i y_i \boldsymbol{x}_i^{\mathrm{T}}\boldsymbol{x}_s + b = y_s$$
* 移项就把 $b$ 解出来了：
  $$b = y_s - \sum_{i \in S} \alpha_i y_i \boldsymbol{x}_i^{\mathrm{T}}\boldsymbol{x}_s$$

**为什么式 (6.18) 前面还要加个 $\frac{1}{|S|}\sum_{s \in S}$ ？**
理论上随便找一个支持向量算出来的 $b$ 都一样，但计算机算浮点数会有微小的精度误差，为了防止挑到的某一个点恰好有一点点误差导致结果偏掉，工程上就把**所有支持向量各自算出来的 $b$ 加起来求个平均值**（$|S|$ 就是支持向量的总个数），这样最稳妥（鲁棒）！

---

### 总结：一张流程图看完 SVM 是怎么解出来的

1. **原问题 (6.6)**：求 $\boldsymbol{w}, b$ 太难 $\xrightarrow{\text{拉格朗日+求导消元}}$ **对偶问题 (6.11)**：转而求 $\boldsymbol{\alpha}$
2. **用 SMO 算法解出 $\boldsymbol{\alpha}$**：每次挑两个 $\alpha_i, \alpha_j$ 当跷跷板，变成初中一元二次抛物线直接算顶点，迭代到收敛。
3. **筛选有效点**：大部分 $\alpha_i = 0$ 直接扔掉，只留下 $\alpha_i > 0$ 的**支持向量**
4. **算出 $b$ (6.18)**：把支持向量代回边界公式 $y_s f(\boldsymbol{x}_s)=1$ 算出 $b$ 并取平均
5. **大功告成**：把解出的 $\boldsymbol{\alpha}$ 和 $b$ 填进 **式 (6.12)** $f(\boldsymbol{x}) = \sum_{i \in S} \alpha_i y_i \boldsymbol{x}_i^{\mathrm{T}}\boldsymbol{x} + b$，以后来新样本 $\boldsymbol{x}$，直接往里一代，看结果是正还是负，就能分类了！

你看，虽然中间符号看起来密密麻麻，但真正用到的核心计算其实就两样：**求导数等于零** 和 **求抛物线顶点**

## 核函数
**当一条直线分不开数据时，我们通过“作弊”一样的数学技巧，把数据偷偷送到高维空间去切开，而且计算量几乎不增加**
### 一、 遇到大麻烦：如果找不到一条直线分开怎么办？
前面我们一直假设：红点和蓝点可以用一条直直的超平面分开（这叫**线性可分**）
显示任务中原始的样本空间很有可能不存在一个能正确划分两类两本的超平面
* **圆心里面**是一堆红豆
* **外围一圈**是一圈绿豆

你在二维桌面上拿一根直尺，无论怎么摆，**都绝对不可能一刀把红豆和绿豆切开**（这叫**线性不可分**）

#### 怎么办？——“升维打击”（拍桌子！）
想象一下你狠狠拍一下桌子，由于震动波让圆心里的红豆弹起来飞在半空中，而外圈的绿豆还留在桌面上
这时在**三维空间**里，你拿一张平平的硬纸板，横着从桌面和空中的红豆中间穿过去——**一刀切开了！**

这就是机器学习里著名的想法（Cover 定理）：**在低维空间里纠缠不清、切不开的数据，只要把它们映射（搬运）到更高的维度，往往就能用一个简单的平面一刀切开！**
### 二、 数学上怎么“升维”？——特征映射 $\phi(\boldsymbol{x})$
假设刚才桌子上的豆子只有两个坐标 $(x_1, x_2)$，红豆在圆内（$x_1^2 + x_2^2 < 1$），绿豆在圆外（$x_1^2 + x_2^2 > 1$）这是一个圆不是直线

现在我们强行发明一个“升维魔法”，把原来的二维点 $\boldsymbol{x} = (x_1, x_2)$ 变成三维的点：

令 $\phi(\boldsymbol{x})$ 表示将 $\boldsymbol{x}$ 映射后的特征向量
$$\phi(\boldsymbol{x}) = (x_1^2,\ \sqrt{2}x_1 x_2,\ x_2^2)$$
（先别管中间那个 $\sqrt{2}x_1x_2$ 是干嘛的，等会儿你会看到它的妙用！）

我们把新三维空间里的三个坐标轴叫 $(z_1, z_2, z_3)$，也就是 $z_1 = x_1^2,\ z_2 = \sqrt{2}x_1x_2,\ z_3 = x_2^2$。
那么原来那个圆的方程 $x_1^2 + x_2^2 = 1$，在新空间里就变成了：
$$z_1 + z_3 = 1$$
**在三维空间里，这是一个平平的平面方程！**

于是，我们把上一节学到的超平面公式、对偶问题公式里所有的 $\boldsymbol{x}$，全都替换成升维后的 $\phi(\boldsymbol{x})$：
* 预测模型（对应上一节的式 6.12）变成：
  $$f(\boldsymbol{x}) = \sum_{i=1}^m \alpha_i y_i \underbrace{\phi(\boldsymbol{x}_i)^{\mathrm{T}}\phi(\boldsymbol{x})}_{\text{高维内积}} + b$$
* 对偶优化问题（对应上一节的式 6.11）变成：
  $$\max_{\boldsymbol{\alpha}} \sum_{i=1}^m \alpha_i - \frac{1}{2}\sum_{i=1}^m\sum_{j=1}^m \alpha_i\alpha_j y_i y_j \underbrace{\phi(\boldsymbol{x}_i)^{\mathrm{T}}\phi(\boldsymbol{x}_j)}_{\text{高维内积}}$$
### 三、 算不动了！为什么需要“核技巧”（Kernel Trick）？
升维听起来很美，但马上会遇到一个致命问题：**维度爆炸，算力崩溃！**
* 刚才 2 维升到 3 维还好算；
* 如果原始数据有 1000 个特征，升维做二次组合就会变成约 **50 万维**；
* 如果做五次方组合，维度是天文数字，甚至有些映射直接把数据送到**无穷多维**！电脑根本算不动 $\phi(\boldsymbol{x})$
#### 救星来了：仔细看上面公式里的下划线！
在优化问题和最终预测公式里，**$\phi(\boldsymbol{x})$ 从来没有单独出现过！**
它们永远都是**成双成对地以“点乘（内积）”的形式出现**：$\phi(\boldsymbol{x}_i)^{\mathrm{T}}\phi(\boldsymbol{x}_j)$！

**既然我只关心两个点升维后的“内积结果”，我干嘛非要先把它们真的升到高维再点乘呢？有没有一个捷径直接在低维算一下，结果刚好等于高维点乘的结果？**
#### 看一个初中代数就能看懂的奇迹！
假设有两个原始二维向量：$\boldsymbol{x} = (x_1, x_2)$ 和 $\boldsymbol{z} = (z_1, z_2)$
我们直接在低维空间算一个极简单的函数 $\kappa(\boldsymbol{x}, \boldsymbol{z}) = (\boldsymbol{x}^{\mathrm{T}}\boldsymbol{z})^2$（先点乘，再平方）：

$$\begin{aligned}
\kappa(\boldsymbol{x}, \boldsymbol{z}) &= (x_1 z_1 + x_2 z_2)^2 \\
&= x_1^2 z_1^2 + 2x_1 z_1 x_2 z_2 + x_2^2 z_2^2 \quad \text{（初中完全平方公式展开）} \\
&= (x_1^2,\ \sqrt{2}x_1 x_2,\ x_2^2) \cdot (z_1^2,\ \sqrt{2}z_1 z_2,\ z_2^2)^{\mathrm{T}} \\
&= \phi(\boldsymbol{x})^{\mathrm{T}}\phi(\boldsymbol{z})
\end{aligned}$$

**见证奇迹的时刻到了！**
* **笨办法**：先把 $\boldsymbol{x}$ 和 $\boldsymbol{z}$ 分别算成三维向量 $\phi(\boldsymbol{x})$ 和 $\phi(\boldsymbol{z})$（如果原维度是 1000，这里就要算出 50 万维的向量），然后再把 50 万个数对应相乘相加
* **核函数捷径**：直接在原维度算 $(\boldsymbol{x}^{\mathrm{T}}\boldsymbol{z})^2$！只需要算一下点乘再平方，**两步出结果，而且和升到高维再点乘的结果一模一样！**

这个能“在低维直接算出高维内积结果”的捷径函数 $\kappa(\boldsymbol{x}_i, \boldsymbol{x}_j)$，就叫做**核函数（Kernel Function）**

把 $\kappa(\boldsymbol{x}_i, \boldsymbol{x}_j)$ 塞回式 (6.11) 和 (6.12)，就得到终极版公式：
* 对偶问题变成：
  $$\max_{\boldsymbol{\alpha}} \sum_{i=1}^m \alpha_i - \frac{1}{2}\sum_{i=1}^m\sum_{j=1}^m \alpha_i\alpha_j y_i y_j \kappa(\boldsymbol{x}_i, \boldsymbol{x}_j)$$
* 预测模型变成（书上叫**支持向量展式**）：
  $$f(\boldsymbol{x}) = \sum_{i=1}^m \alpha_i y_i \kappa(\boldsymbol{x}_i, \boldsymbol{x}) + b$$

这就是为什么之前无论如何也要绕弯子转成对偶问题——**只有转成对偶问题，样本才会变成 $\boldsymbol{x}_i^{\mathrm{T}}\boldsymbol{x}_j$ 的内积形式，核函数才有地方往里插！**
### 四、 随便写个函数都能当核函数吗？

答案是：**不能**
并不是随便写个 $\kappa(\boldsymbol{x}, \boldsymbol{z})$，背后都真的存在一个高维空间 $\phi$ 能和它对应上

西瓜书里给出了一个**核函数判定定理（定理 6.1 / Mercer 定理的等价形式）**：
假设你有 $m$ 个样本，你两两之间算一遍核函数值，排成一个 $m \times m$ 的大表格（叫**核矩阵 $K$**）：
$$K = \begin{pmatrix}
\kappa(\boldsymbol{x}_1, \boldsymbol{x}_1) & \cdots & \kappa(\boldsymbol{x}_1, \boldsymbol{x}_m) \\
\vdots & \ddots & \vdots \\
\kappa(\boldsymbol{x}_m, \boldsymbol{x}_1) & \cdots & \kappa(\boldsymbol{x}_m, \boldsymbol{x}_m)
\end{pmatrix}$$
只要这个表格满足两个条件，它就是一个合法的核函数：
1. **对称性**：$\kappa(\boldsymbol{x}_i, \boldsymbol{x}_j) = \kappa(\boldsymbol{x}_j, \boldsymbol{x}_i)$（谁在前谁在后一样）。
2. **半正定性**：这个矩阵是“半正定”的
   * **数学不好怎么理解“半正定”？** 你不用去算特征值，只要记住它的物理意义：**它保证了高维空间里的“长度”和“距离”不会出现负数（符合正常几何常识），同时也保证了我们的优化目标函数是个“碗”的形状，SMO 算法一定能找到唯一的最高点/最低点，不会迷路**

### 五、 实战中常用的核函数（不用自己发明，直接挑着用）
自己去证明一个新函数是不是半正定太难了，所以大家平时做机器学习，都是直接从前人验证好的“现成核函数库”里挑着用的（对应西瓜书表 6.1）：

1. **线性核（Linear Kernel）**
   $$\kappa(\boldsymbol{x}_i, \boldsymbol{x}_j) = \boldsymbol{x}_i^{\mathrm{T}}\boldsymbol{x}_j$$
   * **人话**：其实就是**没用核函数**，老老实实在原空间切一刀，适合数据本来就能用直线分开，或者特征本身已经特别多的场景（比如文本分类，动辄几万个词汇特征，不需要再升维了）

2. **多项式核（Polynomial Kernel）**
   $$\kappa(\boldsymbol{x}_i, \boldsymbol{x}_j) = (\boldsymbol{x}_i^{\mathrm{T}}\boldsymbol{x}_j)^d$$
   * **人话**：像上面举的例子一样，把特征做 $d$ 次方组合（比如 $x_1 x_2, x_1^2$ 等），$d=1$ 时就退化成线性核

3. **高斯核（Gaussian Kernel / RBF 径向基核）—— 最常用！**
   $$\kappa(\boldsymbol{x}_i, \boldsymbol{x}_j) = \exp\left(-\frac{\|\boldsymbol{x}_i - \boldsymbol{x}_j\|^2}{2\sigma^2}\right)$$
   * **人话理解它为什么这么神**：
     * 分子 $\|\boldsymbol{x}_i - \boldsymbol{x}_j\|^2$ 是两个样本点之间的**距离平方**
     * 如果两个点挨得特别近（距离 $\approx 0$），$e^0 = 1$；如果两个点离得十万八千里（距离很大），$e^{-\text{很大}} \approx 0$
     * 所以高斯核本质上是在**衡量两个样本的“相似度”**（越近越像，越远越陌生）
     * **更神奇的是**：把指数函数 $e^x$ 做泰勒展开（$1 + x + \frac{x^2}{2!} + \frac{x^3}{3!} + \dots$），它有无穷多项！这意味着**高斯核悄悄把数据映射到了“无穷多维”的空间！** 理论上，只要参数调得好，无穷维空间里几乎什么形状的数据都能切开
     * 参数 $\sigma$（带宽）控制着每个点的“影响力范围”：$\sigma$ 越小，影响范围越窄，分界线会绕着点画得特别精细（容易**过拟合**，只认死理）；$\sigma$ 越大，影响范围越广，分界线越平滑

4. **拉普拉斯核 & Sigmoid 核**
   * **拉普拉斯核**：$\exp\left(-\frac{\|\boldsymbol{x}_i - \boldsymbol{x}_j\|}{\sigma}\right)$，和高斯核长得极像，只是距离没平方
   * **Sigmoid 核**：$\tanh(\beta \boldsymbol{x}_i^{\mathrm{T}}\boldsymbol{x}_j + \theta)$，用了神经网络里常见的 Sigmoid 形状函数，用得相对少一些

> 💡 **吴恩达等大佬的调参经验口诀**：
> 如果不知道选哪个核函数，**特征特别多、样本少 $\rightarrow$ 用线性核**；**特征不多、样本也不算海量 $\rightarrow$ 无脑先试高斯核（RBF）**！

### 本节核心串烧
1. 直线切不开 $\rightarrow$ 想升维 $\phi(\boldsymbol{x})$
2. 升维算不动 $\rightarrow$ 发现公式里只需要算高维内积 $\phi(\boldsymbol{x}_i)^{\mathrm{T}}\phi(\boldsymbol{x}_j)$
3. 核函数 $\kappa$ 登场 $\rightarrow$ **在低维简单算一算，等价于高维内积**，既享受到高维“一刀切”的威力，又省下了海量的计算！

## 软间隔和正则化
前面我们聊的都是“完美主义”的 SVM：要求所有样本必须老老实实待在安全区外面，一个都不能出错，这叫**硬间隔（Hard Margin）**

这一节讲的就是：**怎么让 SVM 学会“睁一只眼闭一只眼”，变得更宽容、更实用**，并且顺便把整个机器学习里最核心的思想之一——**正则化**给点破了
### 一、 为什么要搞“软间隔”？—— 硬间隔太死板了！
假设班里有红队和蓝队两拨学生站队，本来中间画条直线就能分开，但突然有一个调皮的红队学生跑到了蓝队堆里（这就是数据里的**噪声/异常点**）

如果用之前的**硬间隔**（绝对不允许任何人越界）：
1. **可能根本无解**：无论怎么画直线，那个调皮的学生都在对面，找不到能完美分开的线
2. **严重过拟合**：就算用了高斯核函数把线扭成麻花，强行绕过去把那个调皮学生圈出来，这根弯弯曲曲的线虽然在训练时 100% 正确，但以后来新同学时一定会预测得很惨（因为边界太奇葩了，把偶然的噪声当成了真理）

**怎么办？**
把规矩放宽一点！允许少数几个样本**跨过安全边界，甚至跑到对面阵营去**，这就是**软间隔（Soft Margin）**
### 二、 怎么量化“宽容的代价”？—— 从 0/1 损失到合页损失

当然，允许犯错不代表鼓励犯错。我们的新目标是：
**既要马路尽量宽（$\min \frac{1}{2}\|\boldsymbol{w}\|^2$），又要犯错越界的惩罚尽量少**

最直观的惩罚是：**越界 1 个就罚 1 块钱**（这叫 **0/1 损失函数**）
但 0/1 损失有个致命缺陷：**数学上不连续、没法求导**，计算机算不动

于是数学家找了几个平滑好算的“替代损失函数”，其中 **SVM 最喜欢用的是合页损失（Hinge Loss）**：
$$\ell_{\text{hinge}}(z) = \max(0,\ 1 - z)$$
这里的 $z$ 就是 $y_i(\boldsymbol{w}^{\mathrm{T}}\boldsymbol{x}_i + b)$，我们代入几个数感受一下它为什么长得像门上的“合页”：
* **安全区外（$z \ge 1$）**：比如 $z = 2$，那么 $1 - 2 = -1$，$\max(0, -1) = 0$**不罚钱！**
* **踏入马路甚至越界（$z < 1$）**：
  * 比如刚踩进马路一点点（$z = 0.8$）：惩罚是 $1 - 0.8 = 0.2$（罚 2 毛）
  * 比如跑到对面阵营去了（$z = -2$）：惩罚是 $1 - (-2) = 3$（罚 3 块）
  **越错得离谱，罚得越狠！**
### 三、 请出数学工具：松弛变量 $\xi_i$ 和惩罚系数 $C$
若采用 hinge 损失，则式 (6.29) 变成
$$\min_{\boldsymbol{w}, b} \quad \frac{1}{2} \|\boldsymbol{w}\|^2 + C \sum_{i=1}^m \max \left( 0, 1 - y_i \left( \boldsymbol{w}^{\mathrm{T}}\boldsymbol{x}_i + b \right) \right) $$
为了方便用前面学过的拉格朗日乘子法求解，西瓜书把合页损失 $\max(0, 1 - y_i f(\boldsymbol{x}_i))$ 改写成了一个等价形式——给每个样本发一张 **特赦通行证 $\xi_i$**（**松弛变量**）：
$$\min_{\boldsymbol{w}, b, \xi_i} \frac{1}{2}\|\boldsymbol{w}\|^2 + C \sum_{i=1}^m \xi_i$$
$$\text{s.t. } \begin{cases} y_i(\boldsymbol{w}^{\mathrm{T}}\boldsymbol{x}_i + b) \ge 1 - \xi_i \\ \xi_i \ge 0 \end{cases}$$
#### 1. 怎么理解“特赦通行证” $\xi_i$？
原本的死规矩是 $y_i(\boldsymbol{w}^{\mathrm{T}}\boldsymbol{x}_i + b) \ge 1$
现在有个样本只考了 $0.3$ 分，离 $1$ 分还差 $0.7$。我们就发给它一张额度为 $\xi_i = 0.7$ 的通行证，规矩变成 $\ge 1 - 0.7 = 0.3$，它就过关了！
但是通行证不能白发，每发 $1$ 点额度都要交钱，所以目标函数里要加上 $C \sum \xi_i$，逼着模型尽量少发通行证
*(注：要让总罚款最少，只要点达标了就绝不多发，$\xi_i$ 刚好就等于 $\max(0, 1 - y_i f(\boldsymbol{x}_i))$，和合页损失一模一样！)*
#### 2. 超级重要的超参数：$C$（惩罚系数）
$C > 0$ 是我们人工设定的常数，你可以把它看作 **老师对犯错的严厉程度 / 罚款单价**：
* **如果 $C$ 非常大（比如 $10000$）**：罚金太贵了！模型吓得不敢发通行证，宁可把马路挤得很窄、边界扭曲，也要尽量让所有点都达标 $\rightarrow$ 退化回**硬间隔**，**容易过拟合**
* **如果 $C$ 非常小（比如 $0.01$）**：罚金便宜得像白菜！模型会想：“管它呢，发点通行证随便罚几毛钱，先把马路修得宽宽的、平平的再说！” $\rightarrow$ 容忍大量点越界，**容易欠拟合**

调参时调节 $C$，其实就是在 **马路宽（模型简单）** 和 **少犯错（训练准确率高）** 之间找平衡
### 四、 求解起来麻烦吗？—— 惊喜：几乎不用改代码！
你可能会担心：多了 $m$ 个新变量 $\xi_i$，前面学的拉格朗日对偶和 SMO 算法是不是全得推倒重来？

对等价形式用拉格朗日乘子法优化计算
$$
\begin{aligned}
L(\boldsymbol{w}, b, \boldsymbol{\alpha}, \boldsymbol{\xi}, \boldsymbol{\mu}) &= \frac{1}{2} \|\boldsymbol{w}\|^2 + C \sum_{i=1}^m \xi_i \\
&\quad + \sum_{i=1}^m \alpha_i \left( 1 - \xi_i - y_i \left( \boldsymbol{w}^{\mathrm{T}}\boldsymbol{x}_i + b \right) \right) - \sum_{i=1}^m \mu_i \xi_i , \tag{6.36}
\end{aligned}
$$
其中 $\alpha_i \geqslant 0, \mu_i \geqslant 0$ 是拉格朗日乘子
令 $L(\boldsymbol{w}, b, \boldsymbol{\alpha}, \boldsymbol{\xi}, \boldsymbol{\mu})$ 对 $\boldsymbol{w}, b, \xi_i$ 的偏导为零可得
$$
\begin{align}
\boldsymbol{w} &= \sum_{i=1}^m \alpha_i y_i \boldsymbol{x}_i , \tag{6.37} \\
0 &= \sum_{i=1}^m \alpha_i y_i , \tag{6.38} \\
C &= \alpha_i + \mu_i . \tag{6.39}
\end{align}
$$
**神奇的事情发生了：完全不用重来！**
经过拉格朗日运算后（给 $1-\xi_i$ 配乘子 $\alpha_i \ge 0$，给 $\xi_i \ge 0$ 配乘子 $\mu_i \ge 0$）瞬间得出一条极简单的关系：
$$C - \alpha_i - \mu_i = 0 \implies \mu_i = C - \alpha_i$$
因为乘子 $\mu_i$ 必须 $\ge 0$，所以 $C - \alpha_i \ge 0$，也就是说：**$\alpha_i \le C$**！

最终把 $\boldsymbol{w}, b, \xi_i$ 全部消掉后，得到的对偶问题和硬间隔的式 (6.11) **长得一模一样**，唯一的变化就是约束条件从 $\alpha_i \ge 0$ 变成了：
$$0 \le \alpha_i \le C$$
将式 (6.37)–(6.39) 代入式 (6.36) 即可得到式 (6.35) 的对偶问题
$$
\begin{aligned}
\max_{\boldsymbol{\alpha}} \quad & \sum_{i=1}^m \alpha_i - \frac{1}{2} \sum_{i=1}^m \sum_{j=1}^m \alpha_i \alpha_j y_i y_j \boldsymbol{x}_i^{\mathrm{T}}\boldsymbol{x}_j \tag{6.40} \\
\text{s.t.} \quad & \sum_{i=1}^m \alpha_i y_i = 0 , \\
& 0 \leqslant \alpha_i \leqslant C , \quad i = 1, 2, \dots, m .
\end{aligned}
$$
也就是说，**只要把之前 SMO 算法里 $\alpha_i$ 的上限从“正无穷”改成“$C$”，整个软间隔 SVM 就直接解出来了！**
#### 顺便看看软间隔下的 KKT 条件（样本的三种命运）：
解出所有的 $\alpha_i$ 后，每个样本对应三种状态：
1. **$\alpha_i = 0$**：乖宝宝，稳稳待在安全区外面（$\xi_i = 0$），对分界线没影响。
2. **$0 < \alpha_i < C$**：标准支持向量，刚好踩在马路边缘上（$y_i f(\boldsymbol{x}_i) = 1$）
3. **$\alpha_i = C$**：越界分子（$\xi_i > 0$），踩进了马路里面，甚至跑到对面阵营去了！它也在拉扯分界线，但拉扯力度最多只能达到上限 $C$，**防止个别极端异常点把分界线拽跑偏**（硬间隔里 $\alpha_i$ 没上限，一个异常点就能把整条线拽歪）
### 五、 升华主题：什么是“正则化”（Regularization）？
西瓜书在 6.4 节的最后，站到了一个更高的视角：不管是硬间隔、软间隔，还是别的机器学习算法（比如逻辑回归、神经网络），其实全都可以写成同一个 **终极统一公式**：
$$\min_f \ \underbrace{\Omega(f)}_{\text{结构风险（正则化项）}} + \ C \underbrace{\sum_{i=1}^m \ell(f(\boldsymbol{x}_i), y_i)}_{\text{经验风险（损失函数）}}$$
这个公式可以说是**整个传统机器学习的灵魂**，翻译成大白话就是考试备考的道理：
1. **第二项（经验风险）**：你在训练集（模拟卷）上 **做错题扣的分** 这一项越小，说明模型对已有数据拟合得越准
2. **第一项（结构风险 / 正则化项）**：对模型 **“复杂程度”的惩罚** 如果只追求模拟卷考 100 分，学生就会把答案死记硬背下来（过拟合）换一张新卷子（测试集）就考砸，正则化项逼着模型“别把规律总结得太复杂，尽量保持简单平滑”，这样泛化能力才强！

#### 顺便提一下常见的两种正则化（$L_2$ 范数 vs $L_1$ 范数）：
* **$L_2$ 正则化**（就是 SVM 里的 $\|\boldsymbol{w}\|_2^2 = w_1^2 + w_2^2 + \dots$）：惩罚大权重，让各个特征的权重都尽量小且均匀，模型更平滑
* **$L_1$ 正则化**（$\|\boldsymbol{w}\|_1 = |w_1| + |w_2| + \dots$）：它有个很特别的性质，**倾向于把不重要特征的权重直接压成严格的 $0$**（产生“稀疏解”），相当于顺便帮你做了“特征筛选”，把没用的特征直接踢掉！
### 到这里，SVM 的核心拼图就全部拼齐了！
回顾一下这四节的旅程，其实是一个非常合乎直觉的递进：
1. **初衷（6.1）**：想找一条**马路最宽**的直线把两类分开
2. **求解（6.2）**：直接求太难 $\rightarrow$ 变成对偶问题算 $\boldsymbol{\alpha}$，发现只跟边界上的**支持向量**有关，并用 SMO 每次调两个数算出来
3. **升级（6.3）**：直线切不开怎么办？用**核函数**在低维巧妙算高维内积，偷偷升维一刀切！
4. **落地（6.4）**：现实数据有噪声怎么办？用**软间隔**发通行证 $\xi_i$ 容忍犯错，通过 $C$ 权衡“马路宽”和“少犯错”，引出**正则化**的通用哲学

## 支持向量回归
前面讲解的是分类问题：现在考虑回归问题
同样的给定训练集 $$D=\{(X_1,y_1),(X_2,y_2)......(X_m,y_m)\}，其中\space y_i\in R$$
我们希望学习一个回归模型使得 $f(\boldsymbol{x})$ 和 $y$ 尽可能接近 $$f(\boldsymbol{x})=\boldsymbol{w}^{\mathrm{T}}\boldsymbol{x} + b$$

对样本 $(\boldsymbol{x}, y)$ 传统回归模型基于输出 $f(\boldsymbol{x})$ 与真实标签 $y$ 之间的差别来计算损失，当且仅当 $f(\boldsymbol{x})$ 与 $y$ 完全相同时损失才为零

支持向量回归假设我们能容忍 $f(\boldsymbol{x})$ 与 $y$ 之间最多有 $\epsilon$ 的偏差，即仅当 $f(\boldsymbol{x})$ 与 $y$ 之间的差别绝对值大于 $\epsilon$ 时才计算损失

这相当于以 $f(\boldsymbol{x})$ 为中心，构建了一个宽度为 $2\epsilon$ 的间隔带，若训练样本落入此间隔带则认为是被预测正确的

SVR 问题可形式化为

$$\min_{\boldsymbol{w}, b} \quad \frac{1}{2} \|\boldsymbol{w}\|^2 + C \sum_{i=1}^m \ell_{\epsilon}(f(\boldsymbol{x}_i) - y_i) , \tag{6.43}$$

其中 $C$ 为正则化常数，$\ell_{\epsilon}$ 是$\epsilon$-不敏感损失函数

$$
\ell_{\epsilon}(z) = \begin{cases}
0, & \text{if } |z| \leqslant \epsilon ; \\
|z| - \epsilon, & \text{otherwise.}
\end{cases} \tag{6.44}
$$
引入松弛变量 $\xi_i$ 和 $\hat{\xi}_i$，可将式 (6.43) 重写为
$$
\begin{aligned}
\min_{\boldsymbol{w}, b, \xi_i, \hat{\xi}_i} \quad & \frac{1}{2} \|\boldsymbol{w}\|^2 + C \sum_{i=1}^m (\xi_i + \hat{\xi}_i) \tag{6.45} \\
\text{s.t.} \quad & f(\boldsymbol{x}_i) - y_i \leqslant \epsilon + \xi_i , \\
& y_i - f(\boldsymbol{x}_i) \leqslant \epsilon + \hat{\xi}_i , \\
& \xi_i \geqslant 0, \ \hat{\xi}_i \geqslant 0 , \quad i = 1, 2, \dots, m .
\end{aligned}
$$
类似式 (6.36)，通过引入拉格朗日乘子 $\mu_i \geqslant 0, \ \hat{\mu}_i \geqslant 0, \ \alpha_i \geqslant 0, \ \hat{\alpha}_i \geqslant 0$，由拉格朗日乘子法可得式 (6.45) 的拉格朗日函数
$$
\begin{aligned}
L(\boldsymbol{w}, b, \boldsymbol{\alpha}, \hat{\boldsymbol{\alpha}}, \boldsymbol{\xi}, \hat{\boldsymbol{\xi}}, \boldsymbol{\mu}, \hat{\boldsymbol{\mu}}) &= \frac{1}{2} \|\boldsymbol{w}\|^2 + C \sum_{i=1}^m (\xi_i + \hat{\xi}_i) - \sum_{i=1}^m \mu_i \xi_i - \sum_{i=1}^m \hat{\mu}_i \hat{\xi}_i \\
&\quad + \sum_{i=1}^m \alpha_i \left( f(\boldsymbol{x}_i) - y_i - \epsilon - \xi_i \right) + \sum_{i=1}^m \hat{\alpha}_i \left( y_i - f(\boldsymbol{x}_i) - \epsilon - \hat{\xi}_i \right) . \tag{6.46}
\end{aligned}
$$
将式 (6.7) 代入，再令 $L(\boldsymbol{w}, b, \boldsymbol{\alpha}, \hat{\boldsymbol{\alpha}}, \boldsymbol{\xi}, \hat{\boldsymbol{\xi}}, \boldsymbol{\mu}, \hat{\boldsymbol{\mu}})$ 对 $\boldsymbol{w}, b, \xi_i$ 和 $\hat{\xi}_i$ 的偏导为零可得
$$
\begin{align}
\boldsymbol{w} &= \sum_{i=1}^m (\hat{\alpha}_i - \alpha_i) \boldsymbol{x}_i , \tag{6.47} \\
0 &= \sum_{i=1}^m (\hat{\alpha}_i - \alpha_i) , \tag{6.48} \\
C &= \alpha_i + \mu_i , \tag{6.49} \\
C &= \hat{\alpha}_i + \hat{\mu}_i . \tag{6.50}
\end{align}
$$
将式 (6.47)–(6.50) 代入式 (6.46)，即可得到 SVR 的对偶问题
$$
\begin{aligned}
\max_{\boldsymbol{\alpha}, \hat{\boldsymbol{\alpha}}} \quad & \sum_{i=1}^m y_i (\hat{\alpha}_i - \alpha_i) - \epsilon (\hat{\alpha}_i + \alpha_i) \tag{6.51} \\
& - \frac{1}{2} \sum_{i=1}^m \sum_{j=1}^m (\hat{\alpha}_i - \alpha_i)(\hat{\alpha}_j - \alpha_j) \boldsymbol{x}_i^{\mathrm{T}} \boldsymbol{x}_j \\
\text{s.t.} \quad & \sum_{i=1}^m (\hat{\alpha}_i - \alpha_i) = 0 , \\
& 0 \leqslant \alpha_i, \hat{\alpha}_i \leqslant C .
\end{aligned}
$$
上述过程中需满足 KKT 条件，即要求
$$
\begin{cases}
\alpha_i (f(\boldsymbol{x}_i) - y_i - \epsilon - \xi_i) = 0 , 如果样本点落在管道内（没接触到下界）不产生贡献\\
\hat{\alpha}_i (y_i - f(\boldsymbol{x}_i) - \epsilon - \hat{\xi}_i) = 0 , 如果样本点落在管道内（没接触到上界）不产生贡献\\
\alpha_i \hat{\alpha}_i = 0 , \ \xi_i \hat{\xi}_i = 0 , 一个点不可能同时在上界以上或者下界以下\\
(C - \alpha_i)\xi_i = 0 , \ (C - \hat{\alpha}_i)\hat{\xi}_i = 0 .
\end{cases} \tag{6.52}$$

将式 (6.47) 代入最初的回归模型则 SVR 的解形如
$$f(\boldsymbol{x}) = \sum_{i=1}^m (\hat{\alpha}_i - \alpha_i)\boldsymbol{x}_i^{\mathrm{T}}\boldsymbol{x} + b . \tag{6.53}$$

能使式 (6.53) 中的 $(\hat{\alpha}_i - \alpha_i) \neq 0$ 的样本即为 SVR 的支持向量，它们必落在 $\epsilon$-间隔带之外

由 KKT 条件可看出，对每个样本 $(\boldsymbol{x}_i, y_i)$ 都有 $(C - \alpha_i)\xi_i = 0$ 且 $\alpha_i(f(\boldsymbol{x}_i) - y_i - \epsilon - \xi_i) = 0$

于是，在得到 $\alpha_i$ 后，若 $0 < \alpha_i < C$，则必有 $\xi_i = 0$，进而有
$$b = y_i + \epsilon - \sum_{i=1}^m (\hat{\alpha}_i - \alpha_i)\boldsymbol{x}_i^{\mathrm{T}}\boldsymbol{x} . \tag{6.54}$$
因此，在求解式 (6.51) 得到 $\alpha_i$ 后，理论上来说，可任意选取满足 $0 < \alpha_i < C$ 的样本通过式 (6.54) 求得 $b$

实践中常采用一种更鲁棒的办法：选取多个（或所有）满足条件 $0 < \alpha_i < C$ 的样本求解 $b$ 后取平均值

若考虑特征映射形式 (6.19)，则相应的，式 (6.47) 将形如
$$\boldsymbol{w} = \sum_{i=1}^m (\hat{\alpha}_i - \alpha_i)\phi(\boldsymbol{x}_i) . \tag{6.55}$$
将式 (6.55) 代入 (6.19)，则 SVR 可表示为
$$f(\boldsymbol{x}) = \sum_{i=1}^m (\hat{\alpha}_i - \alpha_i)\kappa(\boldsymbol{x}, \boldsymbol{x}_i) + b , \tag{6.56}$$
其中 $\kappa(\boldsymbol{x}_i, \boldsymbol{x}_j) = \phi(\boldsymbol{x}_i)^{\mathrm{T}}\phi(\boldsymbol{x}_j)$ 为核函数

## 核方法
**“核函数发动机”其实是个万能引擎，几乎所有线性算法都能装上它，瞬间变成非线性算法！**
### 1. 万能通行证：表示定理（定理 6.2）
还记得我们在 SVM 和 SVR 里，通过拉格朗日乘子法最后预测公式总能写成：
$$f(\boldsymbol{x}) = \sum_{i=1}^m (\text{权重}_i)\,\kappa(\boldsymbol{x}, \boldsymbol{x}_i) + b$$
数学家研究后发现：**这根本不是巧合！**

于是有了 **表示定理（式 6.57 ~ 6.58）**：

只要你的学习目标是 **“模型复杂度惩罚 $\Omega$（单调递增） + 训练误差损失 $\ell$”**（几乎涵盖 99% 的机器学习算法），那么它的最优解 $h^*(\boldsymbol{x})$ **永远都可以直接写成所有训练样本核函数的线性组合（式 6.58）**：
$$h^*(\boldsymbol{x}) = \sum_{i=1}^m \alpha_i \kappa(\boldsymbol{x}, \boldsymbol{x}_i) \tag{6.58}$$

#### 💡 这个定理到底牛在哪？
以前我们要让一个算法用上核函数，必须从头推导拉格朗日对偶

现在有了表示定理这张 **VIP 通行证**，**不需要再推拉格朗日对偶了！** 你根据表示定理只需要直接把 $\alpha_i$ 算出来就行了！

> **核方法一句话总结**：只要把“未知的高维向量 $\boldsymbol{w}$”用表示定理写成“样本的线性组合”，再通过点乘把 $\phi$ 全部换成已知的核矩阵 $\mathbf{K}$，任何依赖内积的线性算法都能一键升级成非线性算法！