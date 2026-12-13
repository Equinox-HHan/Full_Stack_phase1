#实现现代标准BP算法
import numpy as np


class BackPropagation:
    def __init__(self,learning_rate:float=0.1,neuron_num:int=64,epochs:int=300,mode:str="Mini-Batch",batch_size:int=32,alpha:float=0.005) -> None:
        """类的初始化函数,只负责初始化超参数,实现数据和函数功能解耦"""
        self.mode=mode
        self.alpha=alpha
        self.epochs=epochs
        self.lr=learning_rate
        self.batch_size=batch_size
        self.neuron_num=neuron_num

        #超参数通过参数传入实现数据和模块解耦
        #模型自身参数(weights,bias)保留在类内
        self.weights_1:np.ndarray=np.empty(0)
        self.weights_2:np.ndarray=np.empty(0)
        self.bias_1:np.ndarray=np.empty(0)
        self.bias_2:np.ndarray=np.empty(0)

    def sigmoid_function(self,z:np.ndarray)->np.ndarray:
        """激活函数"""
        z=np.clip(z,-100,100)
        return 1.0/(1.0+np.exp(-z))


    def forward_calculate(self,X:np.ndarray)->tuple[np.ndarray,np.ndarray]:
        """前向传播函数"""
        z_1=X@self.weights_1+self.bias_1
        A=self.sigmoid_function(z_1)

        z_2=A@self.weights_2+self.bias_2
        y_pred=self.sigmoid_function(z_2)
        return (A,y_pred)


    def compute_loss(self,X:np.ndarray,y:np.ndarray)->float:
        """Loss计算函数"""
        B=X.shape[0]
        _,y_pred=self.forward_calculate(X)
        mse_loss=0.5*np.sum((y_pred-y)**2)/B
        reg_loss=0.5*self.alpha*(np.sum(self.weights_1**2)+np.sum(self.weights_2**2))
        return mse_loss+reg_loss



    def back_propagation(self,X:np.ndarray,y:np.ndarray)->float:
        """反向传播函数"""
        B=X.shape[0]
        A,y_pred=self.forward_calculate(X)

        mse_loss=0.5*np.sum((y_pred-y)**2)/B
        reg_loss=0.5*self.alpha*(np.sum(self.weights_1**2)+np.sum(self.weights_2**2))
        Loss=mse_loss+reg_loss

        grad_2=(y_pred-y)*y_pred*(1.0-y_pred)
        grad_1=A*(1.0-A)*(grad_2@self.weights_2.T)

        dirta_weights_2=self.lr*((A.T@grad_2)/B+self.alpha*self.weights_2)
        dirta_weights_1=self.lr*((X.T@grad_1)/B+self.alpha*self.weights_1)
        dirta_bias_2=np.mean(self.lr*grad_2,axis=0,keepdims=True)
        dirta_bias_1=np.mean(self.lr*grad_1,axis=0,keepdims=True)

        self.weights_1-=dirta_weights_1
        self.weights_2-=dirta_weights_2
        self.bias_1-=dirta_bias_1
        self.bias_2-=dirta_bias_2

        return Loss


    def fit(self,X:np.ndarray,y:np.ndarray,X_val:np.ndarray,y_val:np.ndarray,patience:int=20)->dict:
        """fit训练函数"""
        M,d=X.shape[0],X.shape[1]
        l=y.shape[1]

        self.weights_1=np.random.randn(d,self.neuron_num)*np.sqrt(1.0/d)
        self.weights_2=np.random.randn(self.neuron_num,l)*np.sqrt(1.0/self.neuron_num)
        self.bias_1=np.zeros(shape=(1,self.neuron_num))
        self.bias_2=np.zeros(shape=(1,l))

        if self.mode=="Mini-Batch":pass
        elif self.mode=="SGD":
            self.batch_size=1
        elif self.mode=="Batch-GD":
            self.batch_size=M
        else:raise ValueError(f"mode:{self.mode}-BP类型错误")

        train_losses,val_losses=[],[]
        best_val_loss=float("inf")
        best_param=None
        no_improve_count=0

        for epoch in range(self.epochs):
            epoch_error=0.0

            random_index=np.random.permutation(M)
            X_shuffle=X[random_index]
            y_shuffle=y[random_index]

            for i in range(0,M,self.batch_size):
                X_slice=X_shuffle[i:i+self.batch_size]
                y_slice=y_shuffle[i:i+self.batch_size]

                train_loss=self.back_propagation(X_slice,y_slice)
                epoch_error+=train_loss*X_slice.shape[0]

            average_loss=epoch_error/M
            train_losses.append(average_loss)
            if average_loss<1e-15:
                print(f"训练集误差趋近于0: 训练在第{epoch+1}轮收敛")
                break

            #验证集判断早停防止过拟合
            #损失Loss与自身最优损失比较而不是和训练集Loss比较
            if X_val is not None and y_val is not None:
                var_loss=self.compute_loss(X_val,y_val)
                val_losses.append(var_loss)

                if var_loss-best_val_loss<-1e-5:
                    best_val_loss=var_loss
                    no_improve_count=0
                    best_param=(self.weights_1.copy(),self.weights_2.copy(),self.bias_1.copy(),self.bias_2.copy())
                else:no_improve_count+=1

                if no_improve_count>patience and best_param is not None:
                    print(f"早停：训练在第{epoch+1}轮停止，参数回滚")
                    self.weights_1,self.weights_2,self.bias_1,self.bias_2=best_param
                    break

        return {"train_loss":train_losses,"val_loss":val_losses}


    def predict(self,X:np.ndarray)->np.ndarray:
        """预测函数"""
        _,y_pred=self.forward_calculate(X)
        return y_pred
        
