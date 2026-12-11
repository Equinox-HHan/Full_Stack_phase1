#全部遵循西瓜书减阈值写法
import numpy as np


class BackPropagation:
    def __init__(self,data_set:list[list[tuple]],epochs:int,learning_rate:float,neuron_num) -> None:
        self.lr=learning_rate
        self.data_set=data_set
        self.epochs=epochs
        self.neuron=neuron_num

        self.d=len(data_set[0][0])
        self.l=len(data_set[0][1])
        self.q=neuron_num
        self.weights_v=np.random.uniform(-0.5,0.5,size=(self.d,self.q))
        self.weights_w=np.random.uniform(-0.5,0.5,size=(self.q,self.l))
        self.yita=np.zeros(shape=(1,self.q))
        self.theta=np.zeros(shape=(1,self.l))

    def sigmoid(self,z:np.ndarray)->np.ndarray:
        base=1+np.exp(-z)
        return 1/base

    def forward_calculate(self,X:np.ndarray)->tuple[np.ndarray,np.ndarray]:
        z=X@self.weights_v-self.yita
        middle=self.sigmoid(z)

        z_y=middle@self.weights_w-self.theta
        y_pred=self.sigmoid(z_y)
        return (middle,y_pred)

    def back_propagation(self,X:np.ndarray,y:np.ndarray)->None:
        middle,y_pred=self.forward_calculate(X)
        g=y_pred*(1-y_pred)*(y-y_pred)
        dirta_w=self.lr*(middle.T@g)
        dirta_theta=-self.lr*g

        e=(middle*(1.0-middle))*(g@self.weights_w.T)
        dirta_v=self.lr*(X.T@e)
        dirta_yita=-self.lr*e

        self.weights_w+=dirta_w
        self.weights_v+=dirta_v
        self.yita+=dirta_yita
        self.theta+=dirta_theta

    def train(self)->list:
        record=[]
        for i in range(self.epochs):
            total_loss=0.0
            for sample in self.data_set:
                X=np.array([sample[0]]).reshape(1,self.d)
                y=np.array([sample[1]]).reshape(1,self.l)

                _,y_pred=self.forward_calculate(X)
                # 注意这里的loss需要是单个数字
                # 使用sum求和避免total_loss成为数组
                total_loss+=0.5*np.sum((y_pred-y)**2)
                self.back_propagation(X,y)
            record.append(total_loss/len(self.data_set))
        return record