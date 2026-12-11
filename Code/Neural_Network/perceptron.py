#用python实现感知机
import numpy as np  # noqa: I001
import random


class PerceptronAndOr:
    """
    实现与门(AND)或者或门(or)的感知机
    """
    def __init__(self,learning_rate:float,data_set:list,epochs:int) -> None:
        """
        其中data_set中元素是三元组
        """
        self.epochs=epochs
        self.lr=learning_rate
        self.data_set=data_set
        self.w1=random.random()
        self.w2=random.random()
        self.bias=random.random()

    def step(self,z:float)->int:
        """
        激活函数:阶跃函数
        """
        return 1 if z>=0 else 0

    def predict(self,x1:int,x2:int)->float:
        """
        前向传播计算
        """
        z=self.w1*x1+self.w2*x2+self.bias*(-1.0)
        y_predict=self.step(z)
        return y_predict

    def train(self)->None:
        """
        对整个样本集执行多轮训练
        添加flag见好就收
        """
        for i in range(self.epochs):
            all_correct=True
            for sample in self.data_set:
                x1=sample[0]
                x2=sample[1]
                y_true=sample[2]
                y_pred=self.predict(x1,x2)

                if y_pred!=y_true:
                    all_correct=False
                    self.w1=self.w1+self.lr*(y_true-y_pred)*x1
                    self.w2=self.w2+self.lr*(y_true-y_pred)*x2
                    self.bias=self.bias+self.lr*(y_true-y_pred)*(-1)

            if all_correct:
                print(f"训练在{i+1}轮收敛")
                break

        print(self.w1,self.w2,self.bias,sep="\t")


class Perceptron:
    """
    一般情况下的感知机
    """
    def __init__(self,data_set:list[tuple[list,int]],learning_rate:float,epochs:int) -> None:
        """
        data_set遵循[(X_1,y_1),(X_2,y_2)......(X_m,y_m)],其中X_i=[x1,x2,x3......xd]
        """
        self.epochs=epochs
        self.lr=learning_rate
        self.data_set=data_set
        self.bias=random.random()
        self.weights=np.random.random((1,len(self.data_set[0][0])))

    # 感知机的激活函数是阶跃函数    
    def step(self,z:float)->float:
        return 1 if z>=0 else 0
    
    def calculate_prob(self,x_list:np.ndarray)->float:
        z=np.dot(self.weights,x_list)+(-1)*self.bias
        # 修改激活函数为阶跃函数
        return self.step(z)

    def train(self)->None:
        for i in range(self.epochs):
            all_correct=True
            for x_list,label in self.data_set:
                x_list=np.array(x_list)
                y_pred=self.calculate_prob(x_list)
                error=label-y_pred
                if error!=0:
                    all_correct=False
                self.weights+=self.lr*error*x_list
                self.bias+=self.lr*error*(-1.0)
            if all_correct:
                print(f"训练在第{i+1}轮收敛")
                break
        print(self.weights,self.bias,sep="\t")

data_set=[
    (0,0,0),
    (0,1,0),
    (1,0,0),
    (1,1,1)
]
data_setA=[
    ([0, 0, 1], 0),
    ([0, 1, 0], 0),
    ([1, 0, 1], 0),
    ([1, 1, 0], 1),
    ([1, 1, 1], 1)
]
perceptron=PerceptronAndOr(0.05,data_set,20)
perceptron.train()

perceptronA=Perceptron(data_setA,0.01,100)
perceptronA.train()