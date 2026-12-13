import numpy as np  # noqa: I001
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier
from back_propagation import BackPropagation
from data_preprocess import DataPreprocess

def main():

    #加载数据集
    X_raw,y_raw=load_digits(return_X_y=True)
    assert isinstance(X_raw,np.ndarray) and isinstance(y_raw,np.ndarray)

    #划分训练集验证集和测试集
    data_process=DataPreprocess()
    (X_train,y_train),(X_val,y_val),(X_test,y_test)=data_process.dataset_split(X_raw,y_raw)

    #对所有X数据进行归一化处理 
    X_train_norm=data_process.normalization(X_train)
    X_val_norm=data_process.normalization(X_val)
    X_test_norm=data_process.normalization(X_test)

    #对标签进行One-Hot编码
    y_train_oh=data_process.one_hot(y_train,num_classes=10)
    y_val_oh=data_process.one_hot(y_val,num_classes=10)


    #实例化模型进行训练
    model=BackPropagation(learning_rate=0.5,neuron_num=64,epochs=500,mode="Mini-Batch",batch_size=32,alpha=0.0001)
    fit=model.fit(X_train_norm,y_train_oh,X_val_norm,y_val_oh,patience=20)

    y_pred_prob=model.predict(X_test_norm)
    y_pred_decode=data_process.decoding(y_pred_prob)
    model_accuracy=np.mean(y_test==y_pred_decode)
    print(f"手写模型准确率{model_accuracy*100:.2f}%")


    sk_model = MLPClassifier(
        hidden_layer_sizes=(64,),
        activation="logistic",
        solver="sgd",
        batch_size=32,
        learning_rate_init=0.8,
        alpha=1e-4,
        early_stopping=True,
        n_iter_no_change=20,
        max_iter=300,
        random_state=42,
    )
    sk_model.fit(X_train_norm,y_train)
    sk_acc=sk_model.score(X_test_norm,y_test)
    print(f"Sklearn-MLP测试集准确率: {sk_acc*100:.2f}%")

    # 7. 画出 Loss 曲线
    plt.plot(fit["train_loss"],label="Train Loss")
    plt.plot(fit["val_loss"],label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"My BP on Digits (Test Acc: {model_accuracy*100:.2f}%)")
    plt.legend()
    plt.show()


if __name__=="__main__":
    main()