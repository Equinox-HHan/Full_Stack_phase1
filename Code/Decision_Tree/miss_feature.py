#处理属性有缺失值的情况
import numpy as np  # noqa: I001

class TreeNode:
    def __init__(self,is_leaf:bool=False,label:str|None=None,feature:str|None=None) -> None:
        self.is_leaf=is_leaf
        self.label=label
        self.feature=feature
        self.children={}

class DataProcess:
    def __init__(self,data_set:list[tuple[dict,str,float]],feature_set:set,feature_values:dict[str,list]) -> None:
        self.data_set=data_set
        self.feature_set=feature_set
        self.feature_values=feature_values

    """
    tool function:
    """
    def data_set_filter(self,attribute:str)->tuple[list,float]:
        sub_dataset=[sample for sample in self.data_set if sample[0][attribute] is not None]
        if not sub_dataset:
            return ([],0.0)
        
        sub_weight=[sample[2] for sample in sub_dataset]
        total_weight=[sample[2] for sample in self.data_set]
        alpha=np.sum(sub_weight)/np.sum(total_weight) if np.mean(total_weight)>0 else 0
        return (sub_dataset,alpha)

    def calculate_weight(self,data_set:list)->float:
        return np.sum([weight for _,_,weight in data_set])

    def counter(self,data_set:list)->str:
        sample_weights:dict[str,float]={}
        for _,label,weight in data_set:
            sample_weights[label]=sample_weights.get(label,0.0)+weight
        return max(sample_weights,key=sample_weights.get) # type: ignore
        
    def feature_is_same(self,X:list,A:set)->bool:
        if not A or len(X)<=1:
            return True
        
        first_val=[X[0][attribute] for attribute in A]
        for sample in X[1:]:
            values_set=[sample[attribute] for attribute in A]
            if values_set!=first_val:
                return False

        return True
  
class AttributeChoose:
    def __init__(self,data_set:list[tuple[dict,str,float]],feature_set:set,feature_values:dict[str,list],filter_machine:DataProcess) -> None:
        self.data_set=data_set
        self.feature_set=feature_set
        self.feature_values=feature_values
        self.filter_machine=filter_machine

    """
    tool function
    calculate Ent,Gini and IV
    """
    def calculate_Ent(self,data_set)->float:
        total_weight=sum(weight for _,_,weight in data_set)
        if total_weight==0:
            return 0.0
        
        label_weight={}
        for _,label,weight in data_set:
            label_weight[label]=label_weight.get(label,0.0)+weight

        Ent=0.0
        for weight in label_weight.values():
            p=weight/total_weight
            if p>0:
                Ent-=p*np.log2(p)

        return Ent

    def gain_ratio(self)->list:
        record=[]

        for attribute in self.feature_set:
            Ent_a,IV_a=0.0,0.0
            processed_dataset,alpha=self.filter_machine.data_set_filter(attribute)
            Ent_valid=self.calculate_Ent(processed_dataset)
            weight_valid=self.filter_machine.calculate_weight(processed_dataset)
            if alpha==0.0:
                continue

            for value in self.feature_values[attribute]:
                Data_v=[sample for sample in processed_dataset if sample[0][attribute]==value]
                weight_v=self.filter_machine.calculate_weight(Data_v)

                if weight_v>0:
                    p=weight_v/weight_valid
                    Ent_a+=p*self.calculate_Ent(Data_v)
                    IV_a-=p*np.log2(p)

            Gain_a=alpha*(Ent_valid-Ent_a)
            Gain_ratio_a=Gain_a/IV_a if IV_a>0 else 0.0
            record.append((attribute,Gain_a,Gain_ratio_a))

        if not record:
            return [None,None]

        average_gain=np.mean([sample[1] for sample in record])
        final_list=sorted(filter(lambda x:x[1]>=average_gain,record),key=lambda x:x[2],reverse=True)
        return [final_list[0][0],final_list[0][2]]

class DicisionTree:
    def __init__(self,data_set:list[tuple[dict,str,float]],feature_set:set,feature_values:dict[str,list]) -> None:
        self.data_set=data_set
        self.feature_set=feature_set
        self.feature_values=feature_values

    def generate_tree(self,data_set:list[tuple[dict,str,float]],feature_set:set,feature_values:dict[str,list])->TreeNode:
        node=TreeNode()
        data_process=DataProcess(data_set,feature_set,feature_values)
        X=[sample_x for sample_x,_,_ in data_set]
        y=[y for _,y,_ in data_set]
        

        if len(set(y))==1:
            node.is_leaf=True
            node.label=y[0]
            return node
        if data_process.feature_is_same(X,feature_set):
            node.is_leaf=True
            node.label=data_process.counter(data_set)
            return node

        choose_machine=AttributeChoose(data_set,feature_set,feature_values,data_process)
        best_attribute,_=choose_machine.gain_ratio()
        if best_attribute is None:
            node.is_leaf=True
            node.label=data_process.counter(data_set)
            return node

        node.feature=best_attribute
        node.label=data_process.counter(data_set)

        data_valid=[sample for sample in data_set if sample[0][best_attribute]is not None]
        data_missing=[sample for sample in data_set if sample[0][best_attribute]is None]
        weight_valid=data_process.calculate_weight(data_valid)

        if weight_valid==0:
            node.is_leaf=True
            return node
        
        for value in feature_values[best_attribute]:
            Data_valid_v=[sample for sample in data_valid if sample[0][best_attribute]==value]

            if not Data_valid_v:
                node.children[value]=TreeNode(True,data_process.counter(data_set))
            else:
                r_v=data_process.calculate_weight(Data_valid_v)/weight_valid
                D_missing=[(x,label,weight*r_v) for x,label,weight in data_missing]
                Data_v=Data_valid_v+D_missing
                node.children[value]=self.generate_tree(Data_v,feature_set-{best_attribute},feature_values)

        return node
    