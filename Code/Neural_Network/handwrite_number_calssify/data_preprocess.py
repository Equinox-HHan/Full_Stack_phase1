#数据预处理文件
#使用python完成底层实现
import numpy as np


class DataPreprocess:
    def __init__(self) -> None:
        pass


    def dataset_split(self,X:np.ndarray,y:np.ndarray,train_ratio:float=0.7,varify_ratio:float=0.15,test_ratio:float=0.15,seed:int=42)->tuple:
        """数据集分类函数"""
        np.random.seed(seed)
        if train_ratio+varify_ratio+test_ratio>1.0:
            raise ValueError(f"总分类比例：{train_ratio+varify_ratio+test_ratio}>1.0")

        #将数据打乱进行随机洗牌        
        M=X.shape[0]
        radom_index=np.random.permutation(M)
        X_shuffle=X[radom_index]
        y_shuffle=y[radom_index]

        #按照比例划分训练集验证集和测试集
        train_end=int(M*train_ratio)
        varify_end=int(M*(train_ratio+varify_ratio))

        X_train=X_shuffle[:train_end]
        y_train=y_shuffle[:train_end]
        X_varify=X_shuffle[train_end:varify_end]
        y_varify=y_shuffle[train_end:varify_end]
        X_test=X_shuffle[varify_end:]
        y_test=y_shuffle[varify_end:]

        return ((X_train,y_train),(X_varify,y_varify),(X_test,y_test))


    def one_hot(self,y:np.ndarray,num_classes:int=10)->np.ndarray:
        """进行One-Hot编码"""
        return np.eye(num_classes)[y]


    def normalization(self,X:np.ndarray)->np.ndarray:
        "像素点取值[0,16],进行归一化处理防止梯度消失"
        return X/16.0

    def decoding(self,y_predict:np.ndarray)->np.ndarray:
        """根据预测向量返回预测值"""
        return np.argmax(y_predict,axis=1)
    