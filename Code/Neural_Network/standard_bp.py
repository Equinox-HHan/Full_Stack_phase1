# 用python实现现代机器学习BP算法
# 尝试使用类进行标准包装保留接口
import numpy as np
import pandas as pd


class StandardBackPropagation:
    def __init__(self,data_set:pd.DataFrame,batch_size:int,neuron_num:int,learning_rate:float,epochs:int,mode:str) -> None:
        """初始化函数

        - Args:
            data_set:传入DataFrame格式数据
            batch-size:超参数单次训练样本数
            neuron_num:超参数隐层神经元数量
            learning_rate:超参数学习率
            epochs:超参数迭代轮次
            mode:超参数BP模式
        """
        self.data_set=data_set
        self.batch_size=batch_size
        self.neuron_num=neuron_num
        self.lr=learning_rate
        self.epochs=epochs
        self.mode=mode

        self.M=data_set.shape[0] #总样本数
        self.X=np.array(data_set["X"].tolist(),dtype=float).reshape(self.M,-1)
        self.y=np.array(data_set["y"].tolist(),dtype=float).reshape(self.M,-1)
        d=len(self.X[1]) #单个样本X的特征数量
        l=len(self.y[1]) #单个标签y的特征数量

        #单隐层神经网络：_1为输入层到隐层，_2为隐层到输出层
        self.weights_1=np.random.uniform(-0.5,0.5,size=(d,neuron_num)) #(d,q)
        self.weights_2=np.random.uniform(-0.5,0.5,size=(neuron_num,l)) #(q,l)
        self.bias_1=np.zeros(shape=(1,neuron_num))
        self.bias_2=np.zeros(shape=(1,l))


    def sigmoid(self,z:np.ndarray)->np.ndarray:
        """激活函数"""
        base=1+np.exp(-z)
        return 1/base


    def forward_calculate(self,X:np.ndarray)->tuple[np.ndarray,np.ndarray]:
        """前向计算函数
        
        - Args:
            X:传入的训练数据(支持SGD单样本和Batch-SGD样本集)
        """
        z_1=X@self.weights_1+self.bias_1 #(m,d)@(d,q)=(m,q)+(1,q)=(m,q)
        hidden_layer=self.sigmoid(z_1)

        z_2=hidden_layer@self.weights_2+self.bias_2 #(m,q)@(q,l)=(m,l)+(1,l)=(m,l)
        y_pred=self.sigmoid(z_2)
        return (hidden_layer,y_pred)


    def back_propagation(self,X:np.ndarray,y:np.ndarray)->None:
        """反向传播函数
        
        - IMPORTANT:
            当Batch-Size>1时:求解隐层和输出层的误差项g和e保留原始梯度
            只有最后更新权重时再进行平均化
            计算偏置变化量直接使用np.mean()求平均
        """
        m=X.shape[0]
        hidden_layer,y_pred=self.forward_calculate(X)
        batch_loss=0.5*np.sum((y_pred-y)**2)/m

        g=(1-y_pred)*y_pred*(y_pred-y) #(m,l)
        e=(hidden_layer*(1.0-hidden_layer))*(g@self.weights_2.T) #(m,q)
        
        delta_weight2=self.lr*(hidden_layer.T@g)/m
        delta_bias2=np.mean(self.lr*g,axis=0,keepdims=True)

        delta_weight1=self.lr*(X.T@e)/m
        delta_bias1=np.mean(self.lr*e,axis=0,keepdims=True)

        self.weights_2-=delta_weight2
        self.weights_1-=delta_weight1
        self.bias_2-=delta_bias2
        self.bias_1-=delta_bias1

        return batch_loss
    

    def fit(self)->list:
        record=[]
        if self.mode=="SGD":
            m=1
        elif self.mode=="Batch-GD":
            m=self.M
        elif self.mode=="Mini-Batch":
            m=self.batch_size
        else:
            raise ValueError(f"未知模式:{self.mode}")

        for epoch in range(self.epochs):
            epoch_error=0.0
            if self.mode!="Batch-GD":
                random_index=np.random.permutation(self.M)
                self.X=self.X[random_index]
                self.y=self.y[random_index]

            for i in range(0,self.M,m):
                X_slice=self.X[i:i+m]
                y_slice=self.y[i:i+m]
                batch_loss=self.back_propagation(X_slice,y_slice)
                epoch_error+=batch_loss*X_slice.shape[0]                

            average_loss=epoch_error/self.M
            record.append(average_loss)
            if average_loss<1e-16:
                print(f"训练在第{epoch+1}轮收敛")
                break

        return record


    def predict(self,X_test:np.ndarray,y_test:np.ndarray)->tuple:
        _,y_pred=self.forward_calculate(X_test)
        if y_test is None:
            return y_pred,None
        
        y_test=y_test.reshape(X_test.shape[0],-1)
        Loss=0.5*np.sum((y_pred-y_test)**2)/X_test.shape[0]
        return (y_test,Loss)


if __name__ == "__main__":
    df=pd.DataFrame({
        "X": [[0, 0], [0, 1], [1, 0], [1, 1]],
        "y": [0, 1, 1, 0],
    })

    for mode in ["SGD", "Mini-Batch", "Batch-GD"]:
        model=StandardBackPropagation(df,batch_size=2,neuron_num=4,learning_rate=0.8,epochs=3000,mode=mode)
        losses = model.fit()
        preds, test_loss = model.predict(model.X, model.y)
        print(f"模式 {mode:10s} | 最终 Loss: {losses[-1]:.5f} | 预测结果: {np.round(preds.ravel(), 3)}")