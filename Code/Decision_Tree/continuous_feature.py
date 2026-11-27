#处理带有连续值的属性
import numpy as np  # noqa: I001
from collections import Counter


class TreeNode:
    def __init__(self,is_leaf:bool=False,label=None,feature=None,is_continuous:bool=False,cut_point=None) -> None:
        """
        param:is_leaf:该节点是否为叶子节点
        param:label:该节点记录的标签
        param:feature:该节点的属性值
        param:is_conitnous:该节点属性是否连续
        """
        self.is_leaf=is_leaf
        self.label=label
        self.feature=feature
        self.is_continuous=is_continuous
        self.cut_point=cut_point
        self.children={}


class AttributeChoose:
    def __init__(self,data_set:list[tuple[dict,str]],feature_set:set,feature_values:dict[str,list]) -> None:
        """
        param:data_set:未加工的数据集
        param:feature_set:可选属性聚合
        param:feature_values:属性对应的属性值字典(如果属性是连续值,value=None)
        """
        self.data_set=data_set
        self.feature_set=feature_set
        self.feature_values=feature_values

    """
    工具函数：计算信息熵和基尼指数
    """
    def calculate_Ent(self,data_set:list[tuple[dict,str]])->float:
        n=len(data_set)
        if n==0:
            return 0.0
        
        Ent=0.0
        V_frequency=Counter(sample[1] for sample in data_set)
        for v_frequency in V_frequency.values():
            p=v_frequency/n
            if p>0:
                Ent+=p*np.log2(p)

        return -Ent

    def calculate_Gini(self,data_set:list[tuple[dict,str]])->float:
        n=len(data_set)
        if n==0:
            return 0.0
        
        Gini=1.0
        V_frequency=Counter(sample[1] for sample in data_set)
        for v_frequency in V_frequency.values():
            p=v_frequency/n
            if p>0:
                Gini-=p**2

        return Gini

    def calculate_Ent_continuous(self,Ent:float,continuous_attribute:str,data_set:list[tuple[dict,str]])->tuple[float,float|None]:
        cut_points=self.calculate_cutPoint(continuous_attribute,data_set)
        if not cut_points:
            return(-1.0,None)
        best_cutPoint=0.0
        best_Gain=-1.0

        for cut_point in cut_points:
            D_plus=[sample for sample in data_set if sample[0][continuous_attribute]>cut_point]
            D_minus=[sample for sample in data_set if sample[0][continuous_attribute]<=cut_point]

            Ent_Dplus=self.calculate_Ent(D_plus)
            Ent_Dminus=self.calculate_Ent(D_minus)
            Ent_sum=len(D_plus)/len(data_set)*Ent_Dplus+len(D_minus)/len(data_set)*Ent_Dminus
            Gain_cutPoint=Ent-Ent_sum

            if Gain_cutPoint>best_Gain:
                best_Gain=Gain_cutPoint
                best_cutPoint=cut_point

        return (best_Gain,best_cutPoint)

    def calculate_Gini_continuous(self,continuous_attribute:str,data_set:list[tuple[dict,str]])->tuple[float,float|None]:
        cut_points=self.calculate_cutPoint(continuous_attribute,data_set)
        if not cut_points:
            return(float("inf"),None)
        best_cutPoint=0.0
        best_Gini=float("inf")

        for cut_point in cut_points:
            D_plus=[sample for sample in data_set if sample[0][continuous_attribute]>cut_point]
            D_minus=[sample for sample in data_set if sample[0][continuous_attribute]<=cut_point]
            Gini_Dplus=self.calculate_Gini(D_plus)
            Gini_Dminus=self.calculate_Gini(D_minus)

            Gini_sum=len(D_plus)/len(data_set)*Gini_Dplus+len(D_minus)/len(data_set)*Gini_Dminus

            if Gini_sum<best_Gini:
                best_Gini=Gini_sum
                best_cutPoint=cut_point

        return (best_Gini,best_cutPoint)
    
    """
    工具函数：寻找连续属性的所有切分点
    """
    def calculate_cutPoint(self,continuous_attribute:str,data_set:list[tuple[dict,str]])->list[float]:
        continuous_attris=sorted({sample[0][continuous_attribute]for sample in data_set})
        
        
        cut_points=[]
        if len(continuous_attris)<=1:
            return cut_points

        for i in range(len(continuous_attris)-1):
            cut_point=(continuous_attris[i]+continuous_attris[i+1])/2
            cut_points.append(cut_point)

        return cut_points

    
    """
    离散属性和连续属性的最佳属性选择函数
    实现了增益率和基尼指数两种选择方式
    """
    def gain_ratio(self,data_set:list[tuple[dict,str]])->list[str|None]:
        n=len(data_set)
        Ent=self.calculate_Ent(data_set)
        record=[]

        for attribute in self.feature_set:
            Gain_ratio=0.0
            Ent_v=0.0
            IV=0.0
            cut_Point=None

            if self.feature_values[attribute] is None:
                [Gain_a,cut_Point]=self.calculate_Ent_continuous(Ent,attribute,data_set)
                if cut_Point is None:
                    continue

                length_minus=len([sample for sample in data_set if sample[0][attribute]<=cut_Point])
                length_plus=n-length_minus

                for length in (length_minus,length_plus):
                    if length>0:
                        IV-=length/n*np.log2(length/n)

                Gain_ratio=Gain_a/IV if IV>0 else 0

            else:
                for value in self.feature_values[attribute]:
                    data_v=[sample for sample in self.data_set if sample[0][attribute]==value]

                    if len(data_v)>0: 
                        weight=len(data_v)/n
                        Ent_v+=self.calculate_Ent(data_v)*weight
                        IV-=weight*np.log2(weight)

                Gain_a=Ent-Ent_v
                Gain_ratio=Gain_a/IV if IV>0 else 0

            record.append((attribute,Gain_a,Gain_ratio,cut_Point))

        if not record:
            return[None,None]
        
        average_gain=np.mean([sample[1] for sample in record])
        upon_list=[sample for sample in record if sample[1]>=average_gain-1e-12]
        upon_list.sort(key=lambda x:x[2],reverse=True)
        return [upon_list[0][0],upon_list[0][3]]

    def gini_index(self,data_set:list[tuple[dict,str]])->list:
        n=len(data_set)
        Gini=float("inf")
        best_attribute=None
        cut_point=None

        for attribute in self.feature_set:
            Gini_a=0.0
            cur_cut_point=None

            if self.feature_values[attribute]==None:
                Gini_a,cur_cut_point=self.calculate_Gini_continuous(attribute,data_set)
                if cur_cut_point is None:
                    continue
            else:
                for value in self.feature_values[attribute]:
                    data_v=[sample for sample in data_set if sample[0][attribute]==value]
                    Gini_v=self.calculate_Gini(data_v)
                    Gini_a+=len(data_v)/n*Gini_v

            if Gini_a<Gini:
                Gini=Gini_a
                best_attribute=attribute
                cut_point=cur_cut_point

        return [best_attribute,cut_point]

    
class DecisionTree:
    def __init__(self) -> None:
        pass

    """
    辅助函数：判断第二种递归返回情况
    1. 样本标签不同但所有属性上取值相同
    2. 属性集为空集
    """
    def is_feature_value_same(self,train_set:list[dict[str,str]],feature_set:set)->bool:
        if not feature_set or len(train_set)<=1:
            return True
        
        first_sample=[train_set[0][attribute] for attribute in feature_set]
        for sample in train_set[1:]:
            values=[sample[attribute] for attribute in feature_set]

            if values!=first_sample:
                return False

        return True
    
    def generate_tree(self,data_set:list[tuple[dict,str]],feature_set:set,feature_values:dict[str,list])->TreeNode:
        node=TreeNode()
        X=[train_set for train_set,_ in data_set]
        y=[label for _,label in data_set]

        if len(set(y))==1:
            node.is_leaf=True
            node.label=y[0]
            return node

        if self.is_feature_value_same(X,feature_set):
            node.is_leaf=True
            node.label=Counter(y).most_common(1)[0][0]
            return node

        method=AttributeChoose(data_set,feature_set,feature_values)
        best_attribute,cut_point=method.gain_ratio(data_set)
        if best_attribute is None:
            node.is_leaf=True
            node.label=Counter(y).most_common(1)[0][0]
            return node
        
        node.feature=best_attribute
        node.cut_point=cut_point
        node.is_continuous=(feature_values[best_attribute]==None)

        if feature_values[best_attribute]is not None:
            for feature_value in feature_values[best_attribute]:
                Data_v=[(x,y)for x,y in data_set if x[best_attribute]==feature_value]

                if len(Data_v)==0:
                    child_node=TreeNode(True,Counter(y).most_common(1)[0][0])
                    node.children[feature_value]=child_node
                else:
                    child_node=self.generate_tree(Data_v,feature_set-{best_attribute},feature_values)
                    node.children[feature_value]=child_node

        else:
            Data_plus=[(x,y)for x,y in data_set if x[best_attribute]>cut_point]
            Data_minus=[(x,y)for x,y in data_set if x[best_attribute]<=cut_point]

            child_node=self.generate_tree(Data_plus,feature_set,feature_values)
            node.children[1]=child_node
            child_node=self.generate_tree(Data_minus,feature_set,feature_values)
            node.children[0]=child_node

        return node