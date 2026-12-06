# 神经网络（西瓜书第 5 章 · 减阈值 vs 现代加偏置双轨精讲版）

> 本笔记在完整保留《机器学习》（西瓜书）第 5 章符号与公式编号的基础上，**全篇同步对照现代机器学习/深度学习主流的“加偏置”与“正梯度 $\delta$”体系**，彻底理清正负号、$\hat{y}-y$ 与 $y-\hat{y}$、$+\Delta$ 与 $-\eta\nabla$ 等最容易混淆的细节

## 0. 开篇必读：彻底终结“正负号”困扰的 4 条核心规律
### 规律 1：减阈值（$-\theta$） vs 加偏置（$+b$）——本质只是差一个负号
* **西瓜书（神经科学/早期文献习惯）**：把 $\theta$ 当成“激活门槛（阈值）”，输入必须超过门槛才能激活，所以写成 $\sum w_i x_i - \theta$
* **现代主流（线性代数/深度学习框架习惯）**：把 $b$ 当成“截距（偏置）”，方便写成统一的仿射变换 $\boldsymbol{w}^\top \boldsymbol{x} + b$
* **严格等价换算**：
  $$b = -\theta \qquad (\text{隐层 } b^{(1)}_h = -\gamma_h,\quad \text{输出层 } b^{(2)}_j = -\theta_j)$$
* **对求导的唯一影响**：设神经元的净输入为 $z$，则
  $$\text{西瓜书：}\frac{\partial z}{\partial \theta} = \frac{\partial(\beta - \theta)}{\partial \theta} = \mathbf{-1} \qquad\text{vs}\qquad \text{现代：}\frac{\partial z}{\partial b} = \frac{\partial(\beta + b)}{\partial b} = \mathbf{+1}$$
  正是这个 **$-1$**，导致西瓜书里阈值的更新公式多了一个负号；而现代写法里，**偏置和权重的更新符号完全统一**

### 规律 2：到底是 $\hat{y} - y$ 还是 $y - \hat{y}$？——记住一句铁律
> **求导（算梯度）永远是“预测减真实” $(\hat{y} - y)$；**
> **更新（负梯度下降）永远是“真实减预测” $(y - \hat{y})$！**

为什么？看均方误差对预测值 $\hat{y}$ 的求导：
$$\frac{\partial}{\partial \hat{y}}\left[\frac{1}{2}(\hat{y} - y)^2\right] = +(\hat{y} - y)$$
*(即使你把损失函数写成 $\frac{1}{2}(y - \hat{y})^2$，对 $\hat{y}$ 求导时由链式法则还要乘以内层导数 $\frac{\partial(y-\hat{y})}{\partial \hat{y}} = -1$，结果依然是 $-(y-\hat{y}) = \hat{y} - y$！)*

而梯度下降要求沿**负梯度**方向走，乘上负号后就翻转成了：
$$-\frac{\partial E}{\partial \hat{y}} = -(\hat{y} - y) = y - \hat{y}$$

> **万能物理直觉验算法（永远不会写反符号）**：
> 假设真实值 $y = 1$，预测值 $\hat{y} = 0.2$（**预测偏小了，需要把输出调大**），且输入 $x > 0$：
> * 要让净输入变大，权重 $w$ 必须**增大**，偏置 $b$ 必须**增大**，而阈值 $\theta$（因为带减号）必须**减小**
> * 此时 $y - \hat{y} = +0.8 > 0$，所以：
>   * $w \leftarrow w + \eta \cdot (\text{正数}) \cdot x$（增大，正确！）
>   * $b \leftarrow b + \eta \cdot (\text{正数})$（增大，正确！）
>   * $\theta \leftarrow \theta - \eta \cdot (\text{正数})$（减小，正确！）

### 规律 3：到底是 $+\Delta$ 还是 $-\eta\nabla$？——负号“提前吞”还是“最后减”
两套体系做的其实是**完全相同的梯度下降**，区别仅在于**把梯度下降的负号放在了哪里**：
* **西瓜书**：把梯度下降的负号**提前吞进**了 $\Delta v$ 以及中间误差项 $g_j, e_h$ 里：
  * 定义 $g_j \triangleq \mathbf{-}\frac{\partial E_k}{\partial \beta_j}$，所以 $\Delta w_{hj} = \mathbf{+}\eta g_j b_h$，更新写成 $w \leftarrow w \mathbf{+} \Delta w$
  * 但求 $\theta_j$ 时因为 $\frac{\partial(\beta_j-\theta_j)}{\partial \theta_j} = -1$ 又多出一个负号，导致 $\Delta \theta_j = \mathbf{-}\eta g_j$（**一正一负，极易记混！**）
* **现代主流**：中间误差项 $\delta$ **不吞负号**（保持纯粹的正偏导 $\delta \triangleq \mathbf{+}\frac{\partial L}{\partial z}$），把梯度下降的负号统一留在最后一步：
  * 权重梯度 $\frac{\partial L}{\partial w} = \delta \cdot \text{输入}$，偏置梯度 $\frac{\partial L}{\partial b} = \delta \cdot 1 = \delta$
  * 更新时**所有参数一律减学习率乘梯度**：$w \leftarrow w \mathbf{-} \eta \frac{\partial L}{\partial w}$，$b \leftarrow b \mathbf{-} \eta \frac{\partial L}{\partial b}$
* **两套误差项的精确关系**：
  $$g_j = -\delta^{(2)}_j, \qquad e_h = -\delta^{(1)}_h$$

### 规律 4：极易踩坑的“符号撞车”——西瓜书里的 $b_h$ 不是偏置！
* 在西瓜书第 5 章中：**$b_h$ 表示隐层第 $h$ 个神经元的输出值（activation）**，阈值用的是 $\gamma_h, \theta_j$
* 在现代深度学习中：**$b$ 专指偏置（bias）**，隐层激活输出通常记为 $a_h$（activation）或 $h_h$（hidden state）
* 为了既对照西瓜书又不串台，本笔记在现代写法中统一用 **$a_h$ 表示隐层输出**、用 **$b^{(1)}_h, b^{(2)}_j$ 表示偏置**

### 终极双轨速查表（建议反复对照）

| 概念 | 西瓜书体系（减阈值 + 负梯度项 $g,e$） | 现代主流体系（加偏置 + 正梯度项 $\delta$） | 等价关系 |
| :--- | :--- | :--- | :--- |
| **净输入** | $\beta_j - \theta_j$ / $\alpha_h - \gamma_h$ | $z^{(2)}_j = \sum w_{hj}a_h + b^{(2)}_j$ / $z^{(1)}_h = \sum v_{ih}x_i + b^{(1)}_h$ | $b^{(2)}_j = -\theta_j,\; b^{(1)}_h = -\gamma_h$ |
| **隐层输出** | $b_h = f(\alpha_h - \gamma_h)$ | $a_h = f(z^{(1)}_h)$ | $a_h \equiv b_h$ |
| **更新框架** | $v \leftarrow v + \Delta v,\quad \Delta v = -\eta \frac{\partial E}{\partial v}$ | $v \leftarrow v - \eta \frac{\partial L}{\partial v}$ | 完全一致 |
| **输出层误差项** | $g_j \triangleq -\frac{\partial E_k}{\partial \beta_j} = \hat{y}_j(1-\hat{y}_j)(y_j - \hat{y}_j)$ | $\delta^{(2)}_j \triangleq +\frac{\partial L}{\partial z^{(2)}_j} = (\hat{y}_j - y_j)\hat{y}_j(1-\hat{y}_j)$ | $g_j = -\delta^{(2)}_j$ |
| **隐层误差项** | $e_h \triangleq -\frac{\partial E_k}{\partial \alpha_h} = b_h(1-b_h)\sum_j w_{hj}g_j$ | $\delta^{(1)}_h \triangleq +\frac{\partial L}{\partial z^{(1)}_h} = a_h(1-a_h)\sum_j w_{hj}\delta^{(2)}_j$ | $e_h = -\delta^{(1)}_h$ |
| **输出层权重更新** | $w_{hj} \leftarrow w_{hj} \mathbf{+} \eta g_j b_h$ | $w_{hj} \leftarrow w_{hj} \mathbf{-} \eta \delta^{(2)}_j a_h$ | 数值完全相同 |
| **输出层阈值/偏置** | $\theta_j \leftarrow \theta_j \mathbf{-} \eta g_j$ | $b^{(2)}_j \leftarrow b^{(2)}_j \mathbf{-} \eta \delta^{(2)}_j$ | $b^{(2)}_{j,\text{new}} = -\theta_{j,\text{new}}$ |
| **隐层权重更新** | $v_{ih} \leftarrow v_{ih} \mathbf{+} \eta e_h x_i$ | $v_{ih} \leftarrow v_{ih} \mathbf{-} \eta \delta^{(1)}_h x_i$ | 数值完全相同 |
| **隐层阈值/偏置** | $\gamma_h \leftarrow \gamma_h \mathbf{-} \eta e_h$ | $b^{(1)}_h \leftarrow b^{(1)}_h \mathbf{-} \eta \delta^{(1)}_h$ | $b^{(1)}_{h,\text{new}} = -\gamma_{h,\text{new}}$ |

## 1. 神经元模型（M-P 神经元）

```mermaid
graph LR
    subgraph 输入与权重
        X1["x1"] -->|w1| Neuron
        X2["x2"] -->|w2| Neuron
        Dots1["..."] -.-> Neuron
        Xi["xi: 第 i 个神经元的输入"] -->|wi: 第 i 个连接权重| Neuron
        Dots2["..."] -.-> Neuron
        Xn["xn"] -->|wn| Neuron
    end

    Neuron(("当前神经元: 阈值 θ / 偏置 b")) --> Y["输出 y"]
```

神经元接收其他 $n$ 个神经元传递的输入信号，通过带权重的连接累加得到总输入，再结合阈值（或偏置）并经由激活函数产生输出：

* **西瓜书写法（减阈值）**：总输入值与阈值 $\theta$ 比较
  $$y = f\left(\sum_{i=1}^{n} w_i x_i - \theta\right)$$
* **现代主流写法（加偏置）**：总输入值加上偏置 $b$（其中 $b = -\theta$）
  $$y = f\left(\sum_{i=1}^{n} w_i x_i + b\right) = f\left(\boldsymbol{w}^\top \boldsymbol{x} + b\right)$$

经典神经网络常使用 **Sigmoid** 函数作为激活函数（记作 $f(x)$ 或 $\sigma(x)$）：
$$\sigma(x) = \frac{1}{1 + e^{-x}}$$
其导数形式非常优美，可直接用自身输出表示：
$$\sigma'(x) = \sigma(x)\big(1 - \sigma(x)\big)$$

## 2. 感知机与多层网络
### 2.1 感知机：适合解决线性可分问题

感知机由两层神经元组成，输入层接收外界信号后传递给输出层，输出层是 M-P 神经元（亦称**阈值逻辑单元**）

```mermaid
graph BT
    subgraph 输入层
        x1(("x1"))
        x2(("x2"))
    end

    subgraph 输出层
        out(("M-P 神经元"))
    end
    x1 -- w1 --> out
    x2 -- w2 --> out
    out --> y["输出 y"]
```

给定训练集 $D$，权重 $w_i\;(i=1,2,\dots,n)$ 与阈值 $\theta$（或偏置 $b$）可通过学习得到

激活函数通常取阶跃函数（净输入 $\ge 0$ 时输出 $1$，否则输出 $0$）
#### 哑节点（增广向量）统一写法对比
为了把阈值/偏置统一进权重向量中学习，两套体系引入的**哑节点固定输入**正好符号相反：
* **西瓜书（减阈值）**：将阈值 $\theta$ 视为固定输入 **$x_{n+1} = -1$** 的哑节点对应的连接权重 $w_{n+1} = \theta$：
  $$\sum_{i=1}^n w_i x_i - \theta = \sum_{i=1}^n w_i x_i + \theta \cdot (-1) = \sum_{i=1}^{n+1} w_i x_i$$
* **现代主流（加偏置）**：将偏置 $b$ 视为固定输入 **$x_{n+1} = +1$** 的哑节点对应的连接权重 $w_{n+1} = b$：
  $$\sum_{i=1}^n w_i x_i + b = \sum_{i=1}^n w_i x_i + b \cdot (+1) = \sum_{i=1}^{n+1} w_i x_i$$

#### 感知机参数更新规则（双轨对照）
对当前训练样本 $(\boldsymbol{x}, y)$，若感知机当前输出为 $\hat{y}$，学习率为 $\eta \in (0, 1)$：

* **西瓜书写法（$+\Delta$ 形式，减阈值）**：
  $$w_i \leftarrow w_i + \Delta w_i, \qquad \Delta w_i = \eta (y - \hat{y}) x_i$$
  把哑节点 $x_{n+1} = -1$ 代入上式，立即得到阈值 $\theta$ 的更新公式（**带负号**）：
  $$\theta \leftarrow \theta + \Delta \theta, \qquad \Delta \theta = \eta (y - \hat{y})(-1) = -\eta (y - \hat{y})$$
* **现代主流写法（加偏置，等价于减梯度形式）**：
  $$w_i \leftarrow w_i + \eta (y - \hat{y}) x_i \quad \Longleftrightarrow \quad w_i \leftarrow w_i - \eta (\hat{y} - y) x_i$$
  把哑节点 $x_{n+1} = +1$ 代入，立即得到偏置 $b$ 的更新公式（**与权重同号**）：
  $$b \leftarrow b + \eta (y - \hat{y}) \quad \Longleftrightarrow \quad b \leftarrow b - \eta (\hat{y} - y)$$

> **为什么是 $(y - \hat{y})$？直观验算一下：**
> * 若真实标签 $y = 1$、预测 $\hat{y} = 0$（预测小了），则 $y - \hat{y} = +1$：权重沿 $+\eta \boldsymbol{x}$ 移动、偏置 $b$ 增大 $+\eta$（等价于阈值 $\theta$ 减小 $-\eta$），净输入 $\boldsymbol{w}^\top\boldsymbol{x} + b$ 严格增大 $\eta(\|\boldsymbol{x}\|^2 + 1) > 0$，推动预测从 $0$ 走向 $1$
> * 若真实标签 $y = 0$、预测 $\hat{y} = 1$（预测大了），则 $y - \hat{y} = -1$：净输入严格减小，推动预测从 $1$ 走向 $0$
> * 若预测正确 $\hat{y} = y$，则 $y - \hat{y} = 0$，该样本不触发权重更新

#### 感知机训练的两大特点
1. **“见好就收”训练机制**：对单个样本，只要预测值等于真实标签（$\hat{y} = y$），就不做参数调整；一旦**整个训练集上所有样本都分类正确**，算法立刻停止迭代（不会继续追求更大间隔）
2. **解不唯一**：线性可分问题存在无数条分离超平面（直线），感知机找到任意一条能分开训练集的即可，结果依赖初值与样本遍历顺序；而寻找“间隔最大”的最优解则是 **SVM（支持向量机）** 的核心内容

### 2.2 多层前馈神经网络：适合解决非线性可分问题
单层感知机无法解决异或（XOR）等非线性可分问题，需要引入隐含层构成**多层前馈神经网络**：
* 每层神经元与下一层神经元**全互连**
* 神经元之间不存在同层连接，也不存在跨层连接
* 输入层仅负责接收外界输入，不包含计算（无激活函数与阈值/偏置）；隐层与输出层才包含功能神经元

## 3. 误差逆传播（BackPropagation，BP）算法
**误差逆传播（BackPropagation，简称 BP）算法**是迄今最成功的神经网络学习算法，也是整个现代深度学习的基石
### 一、网络结构与核心符号双轨对照（看懂西瓜书图 5.7）
假设我们有一个单隐层前馈神经网络（输入层 $d$ 个神经元、隐层 $q$ 个神经元、输出层 $l$ 个神经元），对训练样本 $(\boldsymbol{x}_k, \boldsymbol{y}_k)$，其中 $\boldsymbol{x}_k = (x_1, x_2, \dots, x_d)$，$\boldsymbol{y}_k = (y_1^k, y_2^k, \dots, y_l^k)$：

| 层级与含义 | 西瓜书符号（减阈值） | 现代主流符号（加偏置） | 说明 / 换算 |
| :--- | :--- | :--- | :--- |
| 输入 $\to$ 隐层权重 | $v_{ih}$ | $v_{ih}$（矩阵记作 $\boldsymbol{W}^{(1)}$） | 为方便逐项对照，标量推导沿用 $v_{ih}$ |
| 隐层加权和 / 净输入 | $\alpha_h = \sum_{i=1}^d v_{ih} x_i$ | $z^{(1)}_h = \sum_{i=1}^d v_{ih} x_i + b^{(1)}_h$ | 现代把偏置直接包进净输入 $z$ |
| 隐层阈值 / 偏置 | 阈值 $\gamma_h$ | 偏置 $b^{(1)}_h$ | $b^{(1)}_h = -\gamma_h$ |
| **隐层激活输出** | **$b_h = f(\alpha_h - \gamma_h)$** | **$a_h = f(z^{(1)}_h)$** | **重点防混：西瓜书的 $b_h$ 是输出，不是偏置！** |
| 隐层 $\to$ 输出层权重 | $w_{hj}$ | $w_{hj}$（矩阵记作 $\boldsymbol{W}^{(2)}$） | 标量推导沿用 $w_{hj}$ |
| 输出层加权和 / 净输入 | $\beta_j = \sum_{h=1}^q w_{hj} b_h$ | $z^{(2)}_j = \sum_{h=1}^q w_{hj} a_h + b^{(2)}_j$ | $z^{(2)}_j = \beta_j - \theta_j$ |
| 输出层阈值 / 偏置 | 阈值 $\theta_j$ | 偏置 $b^{(2)}_j$ | $b^{(2)}_j = -\theta_j$ |
| 输出层预测值【式 (5.3)】 | $\hat{y}_j^k = f(\beta_j - \theta_j)$ | $\hat{y}_j^k = f(z^{(2)}_j)$ | 两者前向结果完全相等 |

> **关键细节提醒**
> 1. **激活函数统一**：西瓜书中隐层和输出层均采用 Sigmoid 函数 $f(x) = \frac{1}{1 + e^{-x}}$
> 2. **“减阈值”带来的负号连锁反应**：西瓜书写 $\beta_j - \theta_j$ 与 $\alpha_h - \gamma_h$，导致阈值更新式 (5.12) 和 (5.14) 前面带负号；现代写法 $z = \sum w x + b$ 让所有参数更新统一为“减梯度”
> 3. **参数总数**：$d \times q$ 个 $v_{ih}$，$q \times l$ 个 $w_{hj}$，$q$ 个 $\gamma_h$（或 $b^{(1)}_h$），$l$ 个 $\theta_j$（或 $b^{(2)}_j$），合计 $(d + l + 1)q + l$ 个待定参数

### 二、零跳步严密数学推导（双轨对照版）

#### 前置引理：证明 Sigmoid 函数的导数性质【式 (5.9)】
设 $f(x) = \frac{1}{1 + e^{-x}} = (1 + e^{-x})^{-1}$，对其求导：
$$f'(x) = -(1 + e^{-x})^{-2} \cdot (-e^{-x}) = \frac{e^{-x}}{(1 + e^{-x})^2}$$
拆分为两项乘积：
$$f'(x) = \frac{1}{1 + e^{-x}} \cdot \frac{e^{-x}}{1 + e^{-x}} = \frac{1}{1 + e^{-x}} \cdot \frac{(1 + e^{-x}) - 1}{1 + e^{-x}} = \frac{1}{1 + e^{-x}} \left(1 - \frac{1}{1 + e^{-x}}\right)$$
即得到【式 (5.9)】：
$$f'(x) = f(x)\bigl(1 - f(x)\bigr)$$

#### 目标函数与梯度下降策略对比
对单个训练样本 $(\boldsymbol{x}_k, \boldsymbol{y}_k)$，均方误差定义为【式 (5.4)】（现代文献也常记作损失函数 $L$）：
$$E_k = L = \frac{1}{2} \sum_{j=1}^l (\hat{y}_j^k - y_j^k)^2$$
*(系数 $\frac{1}{2}$ 是为了求导时恰好消去平方的指数 $2$)*

两套体系采用**完全相同的梯度下降法则**，只是书写形式不同：
* **西瓜书写法【式 (5.5)】**：$v \leftarrow v + \Delta v$，其中 $\Delta v \triangleq -\eta \frac{\partial E_k}{\partial v}$
* **现代主流写法**：直接写作 $v \leftarrow v - \eta \frac{\partial L}{\partial v}$

下面我们分 **4 类参数**，逐一给出**西瓜书完整推导**与**现代加偏置完整推导**的零跳步对照

#### 1. 隐层 $\to$ 输出层权值 $w_{hj}$【式 (5.10)、(5.11)】
**影响路径**：$w_{hj}$ 只出现在第 $j$ 个输出神经元的净输入中，只影响 $\hat{y}_j^k$，进而影响 $E_k$（与其他输出神经元 $j' \neq j$ 无关）

##### 方式 A：西瓜书推导（减阈值 + 负梯度项 $g_j$）
由链式法则【式 (5.7)】：
$$\frac{\partial E_k}{\partial w_{hj}} = \frac{\partial E_k}{\partial \hat{y}_j^k} \cdot \frac{\partial \hat{y}_j^k}{\partial \beta_j} \cdot \frac{\partial \beta_j}{\partial w_{hj}}$$
逐项求导：
1. $\frac{\partial E_k}{\partial \hat{y}_j^k} = \frac{1}{2} \cdot 2(\hat{y}_j^k - y_j^k) = \hat{y}_j^k - y_j^k$（**求导永远是预测减真实**）
2. $\frac{\partial \hat{y}_j^k}{\partial \beta_j} = f'(\beta_j - \theta_j) \cdot \frac{\partial(\beta_j - \theta_j)}{\partial \beta_j} = \hat{y}_j^k(1 - \hat{y}_j^k) \cdot 1 = \hat{y}_j^k(1 - \hat{y}_j^k)$
3. $\frac{\partial \beta_j}{\partial w_{hj}} = b_h$【式 (5.8)】

代入 $\Delta w_{hj} = -\eta \frac{\partial E_k}{\partial w_{hj}}$【式 (5.6)】：
$$\Delta w_{hj} = -\eta \left(\frac{\partial E_k}{\partial \hat{y}_j^k} \cdot \frac{\partial \hat{y}_j^k}{\partial \beta_j}\right) \cdot b_h$$
西瓜书将**带负号的括号部分**定义为输出层梯度项 $g_j$【式 (5.10)】：
$$g_j \triangleq -\frac{\partial E_k}{\partial \hat{y}_j^k} \cdot \frac{\partial \hat{y}_j^k}{\partial \beta_j} = -(\hat{y}_j^k - y_j^k)\hat{y}_j^k(1 - \hat{y}_j^k) = \hat{y}_j^k(1 - \hat{y}_j^k)(y_j^k - \hat{y}_j^k)$$
*(负号把 $\hat{y}_j^k - y_j^k$ 翻成了“真实减预测” $y_j^k - \hat{y}_j^k$)*

于是得到更新量【式 (5.11)】与更新式：
$$\Delta w_{hj} = +\eta g_j b_h \quad \Longrightarrow \quad w_{hj} \leftarrow w_{hj} + \eta g_j b_h$$

##### 方式 B：现代主流推导（加偏置 + 正梯度误差项 $\delta^{(2)}_j$）
现代写法把 $z^{(2)}_j = \sum_h w_{hj} a_h + b^{(2)}_j$ 作为中间变量，定义**输出层误差项（纯正偏导，不吞负号）**：
$$\delta^{(2)}_j \triangleq \frac{\partial L}{\partial z^{(2)}_j} = \frac{\partial L}{\partial \hat{y}_j^k} \cdot \frac{\partial \hat{y}_j^k}{\partial z^{(2)}_j} = (\hat{y}_j^k - y_j^k)\cdot \hat{y}_j^k(1 - \hat{y}_j^k)$$
*(一眼可见：$\delta^{(2)}_j = -g_j$！)*

接着算权重的真实梯度：
$$\frac{\partial L}{\partial w_{hj}} = \frac{\partial L}{\partial z^{(2)}_j} \cdot \frac{\partial z^{(2)}_j}{\partial w_{hj}} = \delta^{(2)}_j \cdot a_h$$
最后统一用“减学习率乘梯度”更新：
$$w_{hj} \leftarrow w_{hj} - \eta \frac{\partial L}{\partial w_{hj}} = w_{hj} - \eta \delta^{(2)}_j a_h$$
*(把 $\delta^{(2)}_j = -g_j$ 与 $a_h = b_h$ 代入，$- \eta (-g_j) b_h = +\eta g_j b_h$，与西瓜书丝毫不差！)*

#### 2. 输出层阈值 $\theta_j$【式 (5.12)】 vs 输出层偏置 $b^{(2)}_j$
**影响路径**：$\theta_j$（或 $b^{(2)}_j$）只影响第 $j$ 个输出神经元的净输入与输出 $\hat{y}_j^k$，进而影响 $E_k$

##### 方式 A：西瓜书推导（减阈值，书上省略，此处严格补全）
由链式法则：
$$\frac{\partial E_k}{\partial \theta_j} = \frac{\partial E_k}{\partial \hat{y}_j^k} \cdot \frac{\partial \hat{y}_j^k}{\partial \theta_j}$$
关键一步：因为 $\hat{y}_j^k = f(\beta_j - \theta_j)$，对 $\theta_j$ 求偏导会冒出一个 **$-1$**：
$$\frac{\partial \hat{y}_j^k}{\partial \theta_j} = f'(\beta_j - \theta_j) \cdot \frac{\partial(\beta_j - \theta_j)}{\partial \theta_j} = f'(\beta_j - \theta_j) \cdot (-1) = -\frac{\partial \hat{y}_j^k}{\partial \beta_j}$$
因此，把前面定义的 $g_j = -\frac{\partial E_k}{\partial \hat{y}_j^k} \cdot \frac{\partial \hat{y}_j^k}{\partial \beta_j}$ 直接对照进来：
$$\frac{\partial E_k}{\partial \theta_j} = \frac{\partial E_k}{\partial \hat{y}_j^k} \cdot \left(-\frac{\partial \hat{y}_j^k}{\partial \beta_j}\right) = -\frac{\partial E_k}{\partial \hat{y}_j^k} \cdot \frac{\partial \hat{y}_j^k}{\partial \beta_j} = +g_j$$
再代入梯度下降公式 $\Delta \theta_j = -\eta \frac{\partial E_k}{\partial \theta_j}$，干净利落地得到【式 (5.12)】：
$$\Delta \theta_j = -\eta g_j \quad \Longrightarrow \quad \theta_j \leftarrow \theta_j - \eta g_j$$

> **为什么这里不再绕晕了？**
> 记住一句话：因为 $\beta_j - \theta_j$ 里 $\theta_j$ 前面自带负号，所以 $\frac{\partial E_k}{\partial \theta_j} = -\frac{\partial E_k}{\partial \beta_j} = +g_j$（竟然正好等于正的 $g_j$！），再走一步负梯度下降 $\Delta \theta_j = -\eta \frac{\partial E_k}{\partial \theta_j}$，自然就成了 $-\eta g_j$

##### 方式 B：现代主流推导（加偏置——优雅到只需一行！）
因为 $z^{(2)}_j = \sum_h w_{hj} a_h + b^{(2)}_j$，对偏置求偏导为 **$+1$**：
$$\frac{\partial L}{\partial b^{(2)}_j} = \frac{\partial L}{\partial z^{(2)}_j} \cdot \frac{\partial z^{(2)}_j}{\partial b^{(2)}_j} = \delta^{(2)}_j \cdot 1 = \delta^{(2)}_j$$
统一用“减学习率乘梯度”更新：
$$b^{(2)}_j \leftarrow b^{(2)}_j - \eta \delta^{(2)}_j$$

**双轨等价检验**：若初始满足 $b^{(2)}_j = -\theta_j$，更新后：
$$b^{(2)}_{j,\text{new}} = b^{(2)}_j - \eta \delta^{(2)}_j = -\theta_j - \eta(-g_j) = -(\theta_j - \eta g_j) = -\theta_{j,\text{new}}$$
两套公式在数学上 100% 等价，但现代写法**没有任何额外符号翻转**！

#### 3. 输入层 $\to$ 隐层权值 $v_{ih}$【式 (5.13)、(5.15)】（反向传播核心）
**影响路径**：$v_{ih}$ 影响隐层第 $h$ 个神经元的输入与输出，而**该隐层输出同时连接着输出层所有 $l$ 个神经元**！因此误差必须从所有 $l$ 个输出神经元“汇总求和”传回第 $h$ 个隐层神经元

##### 方式 A：西瓜书推导（减阈值 + 负梯度项 $e_h$）
由多元复合函数链式法则：
$$\frac{\partial E_k}{\partial v_{ih}} = \frac{\partial E_k}{\partial b_h} \cdot \frac{\partial b_h}{\partial \alpha_h} \cdot \frac{\partial \alpha_h}{\partial v_{ih}}$$
逐项展开：
1. **误差反向传播汇总 $\frac{\partial E_k}{\partial b_h}$**：由于 $b_h$ 流向 $\beta_1, \dots, \beta_l$，需对 $j=1 \dots l$ 求和：
   $$\frac{\partial E_k}{\partial b_h} = \sum_{j=1}^l \frac{\partial E_k}{\partial \beta_j} \cdot \frac{\partial \beta_j}{\partial b_h}$$
   其中 $\frac{\partial E_k}{\partial \beta_j} = \frac{\partial E_k}{\partial \hat{y}_j^k}\frac{\partial \hat{y}_j^k}{\partial \beta_j} = -g_j$，且 $\frac{\partial \beta_j}{\partial b_h} = w_{hj}$，故：
   $$\frac{\partial E_k}{\partial b_h} = -\sum_{j=1}^l w_{hj} g_j$$
2. **隐层激活导数**：$\frac{\partial b_h}{\partial \alpha_h} = f'(\alpha_h - \gamma_h) \cdot 1 = b_h(1 - b_h)$
3. **线性输入导数**：$\frac{\partial \alpha_h}{\partial v_{ih}} = x_i$

代入 $\Delta v_{ih} = -\eta \frac{\partial E_k}{\partial v_{ih}}$，定义**隐层梯度项 $e_h$**【式 (5.15)】：
$$e_h \triangleq -\frac{\partial E_k}{\partial b_h} \cdot \frac{\partial b_h}{\partial \alpha_h} = -\left(-\sum_{j=1}^l w_{hj} g_j\right) b_h(1 - b_h) = b_h(1 - b_h) \sum_{j=1}^l w_{hj} g_j$$
*(隐层梯度 $e_h$ 由输出层所有 $g_j$ 沿权重 $w_{hj}$ 加权逆向传回，再乘本层激活导数 $b_h(1-b_h)$——这就是“误差逆传播”名字的由来！)*

于是得到更新公式【式 (5.13)】：
$$\Delta v_{ih} = +\eta e_h x_i \quad \Longrightarrow \quad v_{ih} \leftarrow v_{ih} + \eta e_h x_i$$

##### 方式 B：现代主流推导（加偏置 + 正梯度误差项 $\delta^{(1)}_h$）
直接对隐层净输入 $z^{(1)}_h$ 定义正误差项 $\delta^{(1)}_h \triangleq \frac{\partial L}{\partial z^{(1)}_h}$：
$$\delta^{(1)}_h = \frac{\partial L}{\partial a_h} \cdot \frac{\partial a_h}{\partial z^{(1)}_h} = \left(\sum_{j=1}^l \frac{\partial L}{\partial z^{(2)}_j} \cdot \frac{\partial z^{(2)}_j}{\partial a_h}\right) \cdot f'(z^{(1)}_h) = a_h(1 - a_h)\sum_{j=1}^l w_{hj} \delta^{(2)}_j$$
*(对比可见：公式结构完全对称，且依然满足 $\delta^{(1)}_h = -e_h$！)*

再求权重梯度并更新：
$$\frac{\partial L}{\partial v_{ih}} = \frac{\partial L}{\partial z^{(1)}_h} \cdot \frac{\partial z^{(1)}_h}{\partial v_{ih}} = \delta^{(1)}_h \cdot x_i \quad \Longrightarrow \quad v_{ih} \leftarrow v_{ih} - \eta \delta^{(1)}_h x_i$$

#### 4. 隐层阈值 $\gamma_h$【式 (5.14)】 vs 隐层偏置 $b^{(1)}_h$
##### 方式 A：西瓜书推导（减阈值）
因为 $b_h = f(\alpha_h - \gamma_h)$，对 $\gamma_h$ 求导再次出现 **$-1$**：
$$\frac{\partial b_h}{\partial \gamma_h} = f'(\alpha_h - \gamma_h) \cdot (-1) = -\frac{\partial b_h}{\partial \alpha_h}$$
从而：
$$\frac{\partial E_k}{\partial \gamma_h} = \frac{\partial E_k}{\partial b_h} \cdot \left(-\frac{\partial b_h}{\partial \alpha_h}\right) = -\frac{\partial E_k}{\partial b_h} \cdot \frac{\partial b_h}{\partial \alpha_h} = +e_h$$
代入 $\Delta \gamma_h = -\eta \frac{\partial E_k}{\partial \gamma_h}$，即得【式 (5.14)】：
$$\Delta \gamma_h = -\eta e_h \quad \Longrightarrow \quad \gamma_h \leftarrow \gamma_h - \eta e_h$$

##### 方式 B：现代主流推导（加偏置）
因为 $z^{(1)}_h = \sum_i v_{ih} x_i + b^{(1)}_h$，对 $b^{(1)}_h$ 求导为 **$+1$**：
$$\frac{\partial L}{\partial b^{(1)}_h} = \frac{\partial L}{\partial z^{(1)}_h} \cdot 1 = \delta^{(1)}_h \quad \Longrightarrow \quad b^{(1)}_h \leftarrow b^{(1)}_h - \eta \delta^{(1)}_h$$

#### 附：现代深度学习矩阵向量化写法（无缝衔接 PyTorch / 现代教材）
当把参数整理为矩阵 $\boldsymbol{W}^{(1)} \in \mathbb{R}^{q \times d}$、$\boldsymbol{b}^{(1)} \in \mathbb{R}^{q}$、$\boldsymbol{W}^{(2)} \in \mathbb{R}^{l \times q}$、$\boldsymbol{b}^{(2)} \in \mathbb{R}^{l}$（输入 $\boldsymbol{x} \in \mathbb{R}^d$ 为列向量）时，整套 BP 算法浓缩为极简的 **前向 4 行 + 反向 4 行**：

* **前向传播**：
  $$\boldsymbol{z}^{(1)} = \boldsymbol{W}^{(1)}\boldsymbol{x} + \boldsymbol{b}^{(1)}, \quad \boldsymbol{a} = f(\boldsymbol{z}^{(1)})$$
  $$\boldsymbol{z}^{(2)} = \boldsymbol{W}^{(2)}\boldsymbol{a} + \boldsymbol{b}^{(2)}, \quad \hat{\boldsymbol{y}} = f(\boldsymbol{z}^{(2)})$$
* **反向传播**（$\odot$ 表示逐元素相乘）：
  $$\boldsymbol{\delta}^{(2)} = (\hat{\boldsymbol{y}} - \boldsymbol{y}) \odot f'(\boldsymbol{z}^{(2)})$$
  $$\boldsymbol{\delta}^{(1)} = \left((\boldsymbol{W}^{(2)})^\top \boldsymbol{\delta}^{(2)}\right) \odot f'(\boldsymbol{z}^{(1)})$$
* **梯度与统一更新**（全部是“减学习率乘梯度”）：
  $$\nabla_{\boldsymbol{W}^{(2)}} L = \boldsymbol{\delta}^{(2)} \boldsymbol{a}^\top, \quad \nabla_{\boldsymbol{b}^{(2)}} L = \boldsymbol{\delta}^{(2)}, \qquad \nabla_{\boldsymbol{W}^{(1)}} L = \boldsymbol{\delta}^{(1)} \boldsymbol{x}^\top, \quad \nabla_{\boldsymbol{b}^{(1)}} L = \boldsymbol{\delta}^{(1)}$$
  $$\boldsymbol{\Theta} \leftarrow \boldsymbol{\Theta} - \eta \nabla_{\boldsymbol{\Theta}} L \qquad (\boldsymbol{\Theta} \in \{\boldsymbol{W}^{(1)}, \boldsymbol{b}^{(1)}, \boldsymbol{W}^{(2)}, \boldsymbol{b}^{(2)}\})$$

### 三、完整手算实例（2-2-2 网络：双轨数值完全等价验证）

我们构造与西瓜书图 5.9 相同结构的 **2 输入、2 隐层、2 输出**网络，用同一组初始条件**同时跑通“减阈值”和“加偏置”两套公式**，亲眼验证每一个数字如何严丝合缝地对应！

* **样本**：$\boldsymbol{x} = (x_1, x_2) = (1, 0)$，真实标签 $\boldsymbol{y} = (y_1, y_2) = (1, 0)$，学习率 $\eta = 0.1$
* **初始权重**（两套体系完全相同）：
  * 输入 $\to$ 隐层：$v_{11}=0.2,\; v_{21}=0.4,\; v_{12}=-0.3,\; v_{22}=0.1$
  * 隐层 $\to$ 输出：$w_{11}=0.5,\; w_{21}=-0.2,\; w_{12}=-0.4,\; w_{22}=0.6$
* **初始阈值 vs 初始偏置**（满足 $b = -\theta$）：
  * 西瓜书阈值：$\gamma_1 = 0.1,\; \gamma_2 = 0.2$；$\quad \theta_1 = 0.1,\; \theta_2 = -0.1$
  * 现代偏置：$b^{(1)}_1 = -0.1,\; b^{(1)}_2 = -0.2$；$\quad b^{(2)}_1 = -0.1,\; b^{(2)}_2 = +0.1$

#### 第 1 步：前向传播（两套体系净输入与输出一模一样）

1. **隐层计算**：
   * 隐层神经元 1：
     * 西瓜书：$\alpha_1 = 0.2 \times 1 + 0.4 \times 0 = 0.2$，$\alpha_1 - \gamma_1 = 0.2 - 0.1 = 0.1$
     * 现代：$z^{(1)}_1 = 0.2 \times 1 + 0.4 \times 0 + (-0.1) = 0.1$
     * 激活输出：$b_1 = a_1 = \frac{1}{1 + e^{-0.1}} \approx 0.5250$
   * 隐层神经元 2：
     * 西瓜书：$\alpha_2 = -0.3 \times 1 + 0.1 \times 0 = -0.3$，$\alpha_2 - \gamma_2 = -0.3 - 0.2 = -0.5$
     * 现代：$z^{(1)}_2 = -0.3 \times 1 + 0.1 \times 0 + (-0.2) = -0.5$
     * 激活输出：$b_2 = a_2 = \frac{1}{1 + e^{0.5}} \approx 0.3775$

2. **输出层计算**：
   * 输出神经元 1：
     * 西瓜书：$\beta_1 = 0.5 \times 0.5250 + (-0.2) \times 0.3775 = 0.1870$，$\beta_1 - \theta_1 = 0.1870 - 0.1 = 0.0870$
     * 现代：$z^{(2)}_1 = 0.1870 + (-0.1) = 0.0870$
     * 预测输出：$\hat{y}_1 = \frac{1}{1 + e^{-0.0870}} \approx 0.5217$
   * 输出神经元 2：
     * 西瓜书：$\beta_2 = (-0.4) \times 0.5250 + 0.6 \times 0.3775 = 0.0165$，$\beta_2 - \theta_2 = 0.0165 - (-0.1) = 0.1165$
     * 现代：$z^{(2)}_2 = 0.0165 + (+0.1) = 0.1165$
     * 预测输出：$\hat{y}_2 = \frac{1}{1 + e^{-0.1165}} \approx 0.5291$

3. **当前误差**：
   $$E_k = L = \frac{1}{2}\left[(0.5217 - 1)^2 + (0.5291 - 0)^2\right] \approx 0.2544$$
   *(直觉预判：$\hat{y}_1 = 0.5217 < 1$ 需要变大；$\hat{y}_2 = 0.5291 > 0$ 需要变小)*

#### 第 2 步：输出层误差项（$g_j$ vs $\delta^{(2)}_j$，互为相反数）

* **西瓜书（真实减预测）**：
  $$g_1 = 0.5217 \times (1 - 0.5217) \times (1 - 0.5217) \approx +0.1194$$
  $$g_2 = 0.5291 \times (1 - 0.5291) \times (0 - 0.5291) \approx -0.1318$$
* **现代主流（预测减真实）**：
  $$\delta^{(2)}_1 = (0.5217 - 1) \times 0.5217 \times (1 - 0.5217) \approx -0.1194 = -g_1$$
  $$\delta^{(2)}_2 = (0.5291 - 0) \times 0.5291 \times (1 - 0.5291) \approx +0.1318 = -g_2$$

#### 第 3 步：隐层误差项（$e_h$ vs $\delta^{(1)}_h$，依然互为相反数）

* **西瓜书**：
  $$e_1 = 0.5250 \times 0.4750 \times \bigl[0.5 \times 0.1194 + (-0.4) \times (-0.1318)\bigr] = 0.2494 \times 0.1124 \approx +0.0280$$
  $$e_2 = 0.3775 \times 0.6225 \times \bigl[(-0.2) \times 0.1194 + 0.6 \times (-0.1318)\bigr] = 0.2350 \times (-0.1030) \approx -0.0242$$
* **现代主流**：
  $$\delta^{(1)}_1 = 0.5250 \times 0.4750 \times \bigl[0.5 \times (-0.1194) + (-0.4) \times 0.1318\bigr] \approx -0.0280 = -e_1$$
  $$\delta^{(1)}_2 = 0.3775 \times 0.6225 \times \bigl[(-0.2) \times (-0.1194) + 0.6 \times 0.1318\bigr] \approx +0.0242 = -e_2$$

#### 第 4 步：更新所有参数（亲眼见证完全等价！）

* **隐层 $\to$ 输出层权重**（西瓜书 $w_{hj} + \eta g_j b_h$ vs 现代 $w_{hj} - \eta \delta^{(2)}_j a_h$，结果完全一致）：
  * $w_{11} \leftarrow 0.5 + 0.1 \times 0.1194 \times 0.5250 = 0.5 - 0.1 \times (-0.1194) \times 0.5250 = \mathbf{0.5063}$ （增大，助推 $\hat{y}_1$ 变大）
  * $w_{12} \leftarrow -0.4 + 0.1 \times (-0.1318) \times 0.5250 = -0.4 - 0.1 \times 0.1318 \times 0.5250 = \mathbf{-0.4069}$ （减小，助推 $\hat{y}_2$ 变小）
  * $w_{21} \leftarrow -0.2 + 0.1 \times 0.1194 \times 0.3775 = \mathbf{-0.1955}$ （增大）
  * $w_{22} \leftarrow 0.6 + 0.1 \times (-0.1318) \times 0.3775 = \mathbf{0.5950}$ （减小）

* **输出层阈值 vs 偏置**（核心对比！）：
  * 神经元 1（需要 $\hat{y}_1$ 变大 $\Rightarrow$ 阈值 $\theta_1$ 变小 / 偏置 $b^{(2)}_1$ 变大）：
    * 西瓜书：$\theta_1 \leftarrow 0.1 - 0.1 \times 0.1194 = \mathbf{0.0881}$
    * 现代：$b^{(2)}_1 \leftarrow -0.1 - 0.1 \times (-0.1194) = \mathbf{-0.0881} = -\theta_{1,\text{new}}$
  * 神经元 2（需要 $\hat{y}_2$ 变小 $\Rightarrow$ 阈值 $\theta_2$ 变大 / 偏置 $b^{(2)}_2$ 变小）：
    * 西瓜书：$\theta_2 \leftarrow -0.1 - 0.1 \times (-0.1318) = \mathbf{-0.0868}$
    * 现代：$b^{(2)}_2 \leftarrow +0.1 - 0.1 \times (+0.1318) = \mathbf{+0.0868} = -\theta_{2,\text{new}}$

* **输入层 $\to$ 隐层权重**（西瓜书 $v_{ih} + \eta e_h x_i$ vs 现代 $v_{ih} - \eta \delta^{(1)}_h x_i$，结果完全一致）：
  * $v_{11} \leftarrow 0.2 + 0.1 \times 0.0280 \times 1 = 0.2 - 0.1 \times (-0.0280) \times 1 = \mathbf{0.2028}$
  * $v_{21} \leftarrow 0.4 + 0 = \mathbf{0.4000}$ （因为 $x_2 = 0$，该输入未激活，其连接权重不更新）
  * $v_{12} \leftarrow -0.3 + 0.1 \times (-0.0242) \times 1 = -0.3 - 0.1 \times 0.0242 \times 1 = \mathbf{-0.3024}$
  * $v_{22} \leftarrow 0.1 + 0 = \mathbf{0.1000}$

* **隐层阈值 vs 偏置**：
  * 隐层 1：
    * 西瓜书：$\gamma_1 \leftarrow 0.1 - 0.1 \times 0.0280 = \mathbf{0.0972}$
    * 现代：$b^{(1)}_1 \leftarrow -0.1 - 0.1 \times (-0.0280) = \mathbf{-0.0972} = -\gamma_{1,\text{new}}$
  * 隐层 2：
    * 西瓜书：$\gamma_2 \leftarrow 0.2 - 0.1 \times (-0.0242) = \mathbf{0.2024}$
    * 现代：$b^{(1)}_2 \leftarrow -0.2 - 0.1 \times (+0.0242) = \mathbf{-0.2024} = -\gamma_{2,\text{new}}$

所有参数的调整方向不仅与物理直觉完全一致，而且两套体系在每一轮迭代后都严格保持 $b_{\text{new}} = -\theta_{\text{new}}$，产生完全相同的下一轮预测！

### 四、西瓜书 5.3 节其余核心知识点串联
1. **标准 BP vs 累积 BP（第 104–105 页）**
   * **标准 BP 算法**：每读入**一个**样本 $(\boldsymbol{x}_k, \boldsymbol{y}_k)$ 就基于单样本误差 $E_k$ 更新一次参数（对应现代的随机梯度下降 **SGD**），缺点是不同样本的更新方向可能互相“抵消”，需要更多轮（epoch）才能收敛；优点是在大数据集上往往能更快获得较好的解
   * **累积 BP 算法**：基于全训练集累积误差 $E = \frac{1}{m}\sum_{k=1}^m E_k$【式 (5.16)】推导，扫描完**整个训练集**后才更新一次参数（对应批量梯度下降 **Batch GD**）。参数更新频率低，但累积误差降到一定程度后下降非常缓慢
   * *(现代深度学习折中采用 **Mini-batch SGD**，即每次取一小批样本计算平均梯度并更新，兼顾收敛稳定性与 GPU 并行效率)*

2. **隐层结构与万能逼近定理（第 105 页）**
   * Hornik 等人（1989）证明：**只需一个包含足够多神经元的单隐层前馈网络，就能以任意精度逼近任意复杂度的连续函数**
   * 但隐层神经元个数 $q$ 没有通用解析公式，实际中常通过 **“试错法”（trial-by-error）** 结合验证集来确定

3. **缓解 BP 网络过拟合的两大策略（第 105–106 页）**
   因为神经网络表示能力极强，极易过拟合（训练误差持续下降，验证/测试误差先降后升），西瓜书给出两种经典对策：
   * **早停（Early Stopping）**：将数据划分为训练集和验证集。用训练集更新参数，每轮在验证集上评估误差，当训练误差仍在降低但验证误差开始升高时停止训练，并回滚至验证误差最小的那组参数
   * **正则化（Regularization）**【式 (5.17)】：在目标函数中加入参数平方和惩罚项（即 L2 正则化 / 权重衰减）：
     $$E = \lambda \frac{1}{m}\sum_{k=1}^m E_k + (1 - \lambda)\sum_i w_i^2$$
     其中 $\lambda \in (0, 1)$ 通过交叉验证确定，加入 $\sum w_i^2$ 后，优化过程会偏好数值较小的参数，使网络输出曲线更加平滑，从而缓解过拟合
     *(现代工程小提示：西瓜书式 (5.17) 笼统地将所有连接权与阈值都计入 $\sum w_i^2$，但在现代深度学习实践（如 PyTorch Weight Decay）中，通常**只对权重 $\boldsymbol{W}$ 加 L2 惩罚，不对偏置 $\boldsymbol{b}$ 惩罚**，因为偏置只控制曲线的平移而不影响其弯曲程度/复杂度)*

## 4. 全局最小与局部极小
### 4.1 最小值与极小值点
训练神经网络本质上是在由连接权与阈值/偏置构成的**参数空间**（西瓜书记作 $(w, \theta)$，现代记作 $(w, b)$）中，寻找能使误差 $E$ 最小的一组**参数**

* **核心痛点**：“全局最小”一定是“局部极小”，但“局部极小”不一定是“全局最小”

### 4.2 为什么会陷入局部极小值
BP 算法本质上是梯度下降：每次沿负梯度方向移动。一旦到达某个梯度为 $0$ 的点（驻点），参数更新量变为 $0$，算法便会停止迭代——此时可能停在了局部极小点，而非全局最优点。*(注：现代高维深度学习理论还指出，在超高维参数空间中，梯度为 $0$ 的点更多时候是**鞍点（Saddle Point）**而非真正的局部极小点)*

### 4.3 如何跳出局部极小值
1. **多组随机初始化（“多次空降”）**：用多组不同的随机初始参数分别训练多个神经网络，取最终误差最小的模型作为解
2. **模拟退火（Simulated Annealing）**：在每一步都以一定概率接受比当前更差的结果（允许偶尔“往高处走”以翻越山丘），且该概率随训练轮次增加逐渐衰减至 $0$
3. **随机梯度下降（SGD）**：与使用全训练集计算精确梯度的标准梯度下降不同，随机梯度下降用单个样本（或小批量）估计梯度，引入的随机噪声使得即使落入局部极小点，计算出的梯度仍可能不为 $0$，从而有机会跳出局部极小

## 5. 其他常见的神经网络
### 1. RBF 网络（径向基函数网络）
使用径向基函数作为隐层激活函数，输出层则是隐层神经元输出的线性组合：
$$\varphi(\boldsymbol{x}) = \sum_{i=1}^{q} w_i \rho(\boldsymbol{x}, \boldsymbol{c}_i) \tag{5.18}$$
$$\rho(\boldsymbol{x}, \boldsymbol{c}_i) = e^{-\beta_i \|\boldsymbol{x} - \boldsymbol{c}_i\|^2} \tag{5.19}$$

#### 参数说明
* **$q$**：隐层神经元个数
* **$\boldsymbol{c}_i$**：第 $i$ 个隐层神经元所对应的中心向量
* **$w_i$**：第 $i$ 个隐层神经元到输出层的连接权重
* **$\rho(\boldsymbol{x}, \boldsymbol{c}_i)$**：径向基函数，是一种沿径向对称的标量函数，通常定义为样本 $\boldsymbol{x}$ 到数据中心 $\boldsymbol{c}_i$ 之间欧氏距离的单调函数（常用高斯径向基函数）

#### 训练步骤与优缺点
* **两步训练法**：
  1. 确定神经元中心 $\boldsymbol{c}_i$（常用随机采样或 K-means 聚类等无监督方法）
  2. 利用 BP 算法等方法确定参数 $w_i$ 与 $\beta_i$
* **优缺点**：单隐层结构简单、局部逼近能力强、训练速度通常快于多层 BP 网络；但在高维数据下中心点 $\boldsymbol{c}_i$ 的数量和位置较敏感，容易受到维度灾难影响

### 2. ART 网络（自适应谐振理论网络 · 无监督竞争性学习）
* **竞争性学习**：所有神经元竞争对输入样本进行响应，谁最匹配谁成为“胜利神经元”
* **工作流程**：比较层接收输入样本并传递给识别层，识别层竞争产生胜利神经元；随后将样本与胜利神经元的相似度与**警戒阈值 $\rho$** 比较：
  1. 若相似度大于阈值 $\rho$，样本归属到当前胜利神经元代表的类别，并更新该神经元权重以吸收新样本特征
  2. 否则，重置模块在识别层**创建一个新的神经元**来记住这个新类别
* **核心优势**：较好地缓解了**“可塑性（学习新知识）—稳定性（不遗忘旧知识）”窘境**，适合增量学习与在线学习

### 3. SOM 网络（自组织映射网络 · 无监督竞争性学习）
输出层神经元不是并列一排，而是排列成一个低维（通常是二维）平面网格

#### 训练过程
1. 高维输入样本进入后，网格上所有神经元计算自身权重向量与该样本的距离，距离最近者成为**胜利神经元**
2. 更新权重时，不仅胜利神经元向输入样本靠近，它在二维网格上的**物理邻居们**也会跟着一起向该样本靠近（距离越近，更新幅度越大）

#### 核心特点
1. **拓扑保持**：得益于“邻居一起动”的机制，高维空间中相似的样本会被映射到二维网格中相邻的位置
2. **自组织聚类与可视化**：无需人工标签，网格能自动呈现数据的聚类分布与拓扑结构

### 4. 级联相关网络（Cascade-Correlation）
前面几种网络的隐层神经元数和层数均需人工预设，而级联相关网络是一种**结构自适应（构造式）**的有监督神经网络：网络结构在训练过程中**动态生长**出来

1. **起步**：初始**没有隐层**，输入层直接连接输出层，训练这组权重直至误差不再下降
2. **生长（级联 + 相关）**：冻结已有权重，新增一个隐层神经元
   * **级联（Cascade）**：新神经元不仅接收所有原始输入，还接收**之前所有已添加隐层神经元的输出**（越往后加的节点层越深，形成级联）
   * **相关（Correlation）**：训练新节点的输入权重，目标是**最大化其输出与网络当前剩余误差之间的相关性**（专门拟合最难啃的残差）
3. **再训练**：冻结新节点输入权重，将其输出接入输出层并重新训练输出层权重。重复第 2、3 步直至误差达标

#### 核心特点
* **自动确定网络规模与深度**：无需像普通 BP 那样靠“试错法”猜隐层节点数 $q$
* **训练速度快**：每次只需训练单层或单个新节点，无需跨多层反向传播梯度
* **缺点**：在数据量小、噪声大时，若持续添加节点极易**过拟合**

### 5. Elman 网络（经典的循环/递归神经网络）
前四种网络均为**前馈网络**，信号单向传播、无时间记忆。但语音、文本、股票走势等属于**时间序列**，当前输出既依赖当前输入，也依赖历史状态

Elman 网络是最早、最经典的**递归神经网络（RNN，Recurrent Neural Network）**之一：
* 主体仍是三层前馈结构（输入层 $\rightarrow$ 隐层 $\rightarrow$ 输出层）
* 关键新增组件为**状态层（或称承接层，Context Layer）**：在 $t$ 时刻，网络把 $t-1$ 时刻**隐层自身的输出**保存下来，连同 $t$ 时刻的新输入 $\boldsymbol{x}_t$ 一起送入隐层

#### 核心特点与历史意义
* **动态记忆能力**：状态层充当神经网络的“短期记忆缓存”，隐层状态浓缩了历史输入信息，对时序数据高度敏感
* **训练方法**：可将网络沿时间轴展开，采用推广的 BP 算法（**BPTT，随时间反向传播**）计算梯度并更新权重
* **历史意义**：打破了前馈网络“无状态、无记忆”的局限，是现代序列模型的直系先驱——为了解决其长序列记忆衰减（梯度消失）问题，后续演化出了 **LSTM**、**GRU**，并一路发展到现代的 **Transformer / 大语言模型**
