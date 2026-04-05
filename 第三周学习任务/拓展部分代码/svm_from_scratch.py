#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets, linear_model
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


class LinearSVM_SGD:
    def __init__(self, lr=0.001, C=1.0, epochs=200, random_state=None, verbose=False):
        self.lr = lr
        self.C = C
        self.epochs = epochs
        self.random_state = random_state
        self.verbose = verbose
        self.w = None
        self.b = 0.0

    def fit(self, X, y):
        if self.random_state is not None:
            np.random.seed(self.random_state)
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0.0

        for epoch in range(1, self.epochs + 1):
            idx = np.arange(n_samples)
            np.random.shuffle(idx)
            for i in idx:
                xi = X[i]
                yi = y[i]
                margin = yi * (np.dot(self.w, xi) + self.b)
                if margin < 1:
                    
                    self.w = self.w - self.lr * (self.w - self.C * yi * xi)
                    self.b = self.b + self.lr * self.C * yi
                else:
                    
                    self.w = self.w - self.lr * self.w

            if self.verbose and epoch % max(1, (self.epochs // 10)) == 0:
                # 计算当前损失（用于监控）
                margins = y * (X.dot(self.w) + self.b)
                hinge = np.maximum(0, 1 - margins)
                loss = 0.5 * np.dot(self.w, self.w) + self.C * np.sum(hinge)
                print(f"Epoch {epoch}/{self.epochs}  loss={loss:.4f}")

    def decision_function(self, X):
        return X.dot(self.w) + self.b

    def predict(self, X):
        return np.sign(self.decision_function(X))


def load_iris_binary():
    iris = datasets.load_iris()
    # 使用 petal length & petal width（二维，便于可视化）
    X = iris.data[:, 2:4]
    y = iris.target
    # 仅保留类别 0 和 1（setosa vs versicolor），把它们映射为 SVM 所需的 {-1, +1}
    mask = y != 2
    X = X[mask]
    y = y[mask]
    y_svm = np.where(y == 0, -1, 1)
    y_lr = np.where(y == 0, 0, 1)
    return X, y_svm, y_lr


def evaluate_model(name, y_true, y_pred):
    print("\n" + "=" * 40)
    print(f"{name} 性能：")
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Confusion matrix:\n", confusion_matrix(y_true, y_pred))
    print("Classification report:\n", classification_report(y_true, y_pred))


def plot_decision_boundary(ax, model, X, y, scaler=None, title=''):
    # 在缩放后的空间绘制决策边界
    if scaler is not None:
        X_plot = scaler.transform(X)
    else:
        X_plot = X
    x_min, x_max = X_plot[:, 0].min() - 1, X_plot[:, 0].max() + 1
    y_min, y_max = X_plot[:, 1].min() - 1, X_plot[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]

    # 兼容自写模型和 sklearn 模型
    try:
        Z = model.predict(grid)
    except Exception:
        try:
            Z = np.sign(model.decision_function(grid))
        except Exception:
            Z = model.predict(grid)
    Z = Z.reshape(xx.shape)

    ax.contourf(xx, yy, Z, alpha=0.2, cmap=plt.cm.coolwarm)
    ax.scatter(X_plot[:, 0], X_plot[:, 1], c=(y == 1), cmap=plt.cm.coolwarm, edgecolors='k')
    ax.set_title(title)
    ax.set_xlabel('feature 1 (scaled)')
    ax.set_ylabel('feature 2 (scaled)')


def main():
    X, y_svm, y_lr = load_iris_binary()
    # 同时为 SVM (-1/1) 和 Logistic (0/1) 做划分
    X_train, X_test, y_train_svm, y_test_svm, y_train_lr, y_test_lr = train_test_split(
        X, y_svm, y_lr, test_size=0.2, random_state=42, stratify=y_lr)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 训练手写 SVM
    svm = LinearSVM_SGD(lr=0.01, C=1.0, epochs=200, random_state=42, verbose=True)
    svm.fit(X_train_scaled, y_train_svm)
    y_pred_svm = svm.predict(X_test_scaled)
    # 转换为 0/1 以便与 sklearn 的指标兼容
    y_pred_svm_label = (y_pred_svm == 1).astype(int)
    evaluate_model("SVM-from-scratch", y_test_lr, y_pred_svm_label)

    # sklearn LogisticRegression 基线
    lr = linear_model.LogisticRegression()
    lr.fit(X_train_scaled, y_train_lr)
    y_pred_lr = lr.predict(X_test_scaled)
    evaluate_model("LogisticRegression (sklearn)", y_test_lr, y_pred_lr)

    # 可视化决策边界
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    plot_decision_boundary(axes[0], svm, X_test, y_test_lr, scaler=scaler, title='SVM-from-scratch')
    plot_decision_boundary(axes[1], lr, X_test, y_test_lr, scaler=scaler, title='LogisticRegression')
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
