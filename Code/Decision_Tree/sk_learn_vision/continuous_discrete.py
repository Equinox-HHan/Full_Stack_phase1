import numpy as np  # noqa: I001
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier,export_text

def ContinuousDiscrete():
    data = [
        # 色泽, 根蒂, 敲声, 纹理, 脐部, 触感, 密度, 含糖率, 标签
        ["青绿","蜷缩","浊响","清晰","凹陷","硬滑",0.697,0.460,"好瓜"],
        ["乌黑","蜷缩","沉闷","清晰","凹陷","硬滑",0.774,0.376,"好瓜"],
        [np.nan,"蜷缩","浊响","清晰","凹陷","硬滑",0.634,0.264,"好瓜"],  # 色泽缺失
        ["青绿","蜷缩","沉闷","清晰","凹陷","硬滑",0.608,0.318,"好瓜"],
        ["浅白","蜷缩","浊响","清晰","凹陷","硬滑",np.nan,0.215,"好瓜"],  # 密度缺失
        ["青绿","稍蜷","浊响","清晰","稍凹","软粘",0.403,0.237,"好瓜"],
        ["乌黑","稍蜷","浊响","稍糊","稍凹","软粘",0.481,0.149,"好瓜"],
        ["乌黑","稍蜷","浊响","清晰","稍凹","硬滑",0.437,0.211,"好瓜"],
        ["乌黑","稍蜷","沉闷","稍糊","稍凹","硬滑",0.666,0.091,"坏瓜"],
        ["青绿","硬挺","清脆","清晰","平坦","软粘",0.243,0.267,"坏瓜"],
        ["浅白","硬挺","清脆","模糊","平坦","硬滑",0.245,np.nan,"坏瓜"],  # 含糖率缺失
        ["浅白","蜷缩","浊响","模糊","平坦","软粘",0.343,0.099,"坏瓜"],
        ["青绿","稍蜷","浊响",np.nan,"凹陷","硬滑",0.639,0.161,"坏瓜"],  # 纹理缺失
        ["浅白","稍蜷","沉闷","稍糊","凹陷","硬滑",0.657,0.198,"坏瓜"],
        ["乌黑","稍蜷","浊响","清晰","稍凹","软粘",0.360,0.370,"坏瓜"],
        ["浅白","蜷缩","浊响","模糊","平坦","硬滑",0.593,0.042,"坏瓜"],
        ["青绿","蜷缩","沉闷","稍糊","稍凹","硬滑",0.719,0.103,"坏瓜"],
    ]
    columns=["色泽","根蒂","敲声","纹理","脐部","触感","密度","含糖率","好瓜"]
    df=pd.DataFrame(data=data,columns=columns)

    """
    第一步:从dataset中分离出特征列表和标签
    """
    X=df.drop(columns=["好瓜"])
    y=df["好瓜"]

    """
    分离出离散属性列表和连续属性列表
    """
    discrete_list=["色泽","根蒂","敲声","纹理","脐部","触感"]
    continuous_list=["密度","含糖率"]

    """
    为离散属性搭建管道
    stepA:用众数替代缺失值
    stepB:需要对离散属性进行One Hot编码
    """
    discrete_pipeline=Pipeline(
        steps=[
            ("SimpleImputer",SimpleImputer(strategy="most_frequent")),
            ("OneHotEncoder",OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    """
    为连续属性搭建管道:用中位数替代缺失值
    """
    continuous_pipeline=Pipeline(
        steps=[
            ("SimpleImputer",SimpleImputer(strategy="median"))
        ]
    )

    """
    将两条并行管道垂直组合
    """
    processor=ColumnTransformer(
        transformers=[
            ("discrete",discrete_pipeline,discrete_list),
            ("continuous",continuous_pipeline,continuous_list)
        ]
    )

    """
    搭建对外流水线:向外暴露接口
    """
    module=Pipeline(
        steps=[
            ("processor",processor),
            ("decisionTree",DecisionTreeClassifier(criterion="entropy",random_state=42))
        ]
    )

    module.fit(X=X,y=y)
    predict=module.predict(X=X)
    print(f"accuracy={accuracy_score(y_pred=predict,y_true=y):.2f}")

    clf=module.named_steps["decisionTree"]
    feature_names = list(module.named_steps["processor"].get_feature_names_out())
    print("\n决策树规则展示:")
    print(export_text(clf, feature_names=feature_names))

ContinuousDiscrete()