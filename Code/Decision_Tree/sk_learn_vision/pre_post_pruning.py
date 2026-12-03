#用sklearn实现决策树预剪枝和后剪枝
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def Pruning():
    """
    数据加载和随机化预处理
    """
    cancer=load_breast_cancer()
    X=cancer.data.copy() # type: ignore
    y=cancer.target # type: ignore
    rng=np.random.RandomState(42)
    mask=rng.rand(*X.shape)<0.05
    X[mask]=np.nan

    """
    搭建数据填充器
    """
    imputer=SimpleImputer(strategy="median")

    """
    数据处理:将整个数据集划分为训练集验证集和测试集
    用训练集得到的中位数填充测试集和验证集上的缺失数据
    """
    X_temp,X_test,y_temp,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
    X_train,X_verify,y_train,y_verify=train_test_split(X_temp,y_temp,test_size=0.25,random_state=42)
    X_train=imputer.fit_transform(X_train)
    X_verify=imputer.transform(X_verify)
    X_test=imputer.transform(X_test)

    """
    搭建基础的决策树
    """
    full_tree=DecisionTreeClassifier(criterion="gini",random_state=42)
    full_tree.fit(X_train,y_train)
    print(
        f"[1. 未剪枝]   节点数: {full_tree.tree_.node_count:2d}, 深度: {full_tree.get_depth()} | "
        f"训练准确率: {full_tree.score(X_train, y_train):.2%}, "
        f"测试准确率: {full_tree.score(X_test, y_test):.2%}"
    )


    """
    搭建预剪枝决策树
    """
    pre_tree=DecisionTreeClassifier(
        criterion="gini",
        max_depth=6,
        min_samples_leaf=5,
        min_impurity_decrease=0.01,
        random_state=42
    )
    pre_tree.fit(X_train,y_train)
    print(
        f"[2. 预剪枝]   节点数: {pre_tree.tree_.node_count:2d}, 深度: {pre_tree.get_depth()} | "
        f"训练准确率: {pre_tree.score(X_train, y_train):.2%}, "
        f"测试准确率: {pre_tree.score(X_test, y_test):.2%}"
    )

    """
    搭建后剪枝决策树
    """
    path=full_tree.cost_complexity_pruning_path(X_train,y_train)
    ccp_alphas=path.ccp_alphas[:-1]

    best_alpha=0.0
    best_score=-1.0
    best_tree=full_tree

    for alpha in ccp_alphas:
        tree=DecisionTreeClassifier(criterion="gini",ccp_alpha=alpha,random_state=42)
        tree.fit(X_train,y_train)
        score=tree.score(X_verify,y_verify)

        if score>=best_score:
            best_score=score
            best_alpha=alpha
            best_tree=tree

    print(
        f"[3. 后剪枝]   最优 alpha={best_alpha:.4f}, 节点数: {best_tree.tree_.node_count:2d}, "
        f"深度: {best_tree.get_depth()} | "
        f"训练准确率: {best_tree.score(X_train, y_train):.2%}, "
        f"测试准确率: {best_tree.score(X_test, y_test):.2%}"
    )

Pruning()