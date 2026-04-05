import numpy as np
import pandas as pd
from scipy.stats import mode
from sklearn.metrics import accuracy_score, silhouette_score
import matplotlib.pyplot as plt


# --- 1. 数据加载 ---
def load_data(file_path):
    column_names = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'class']
    try:
        data = pd.read_csv(file_path, header=None, names=column_names)
        # 将类别字符串转换为数字标签 (0, 1, 2)
        data['class'] = data['class'].astype('category').cat.codes
        return data.iloc[:, 0:4].values, data['class'].values
    except FileNotFoundError:
        print(f"错误：找不到文件 {file_path}，请确保文件名和路径正确。")
        exit()


# --- 2. 手写 K-Means 算法  ---
class KMeansManual:
    def __init__(self, k=3, max_iter=100):
        self.k = k
        self.max_iter = max_iter
        self.centroids = None
        self.labels = None

    def fit(self, X):
        np.random.seed(42)
        # 1. 随机初始化中心点
        random_indices = np.random.choice(X.shape[0], self.k, replace=False)
        self.centroids = X[random_indices]

        for _ in range(self.max_iter):
            # 2. 计算距离并分配簇
            distances = np.sqrt(((X[:, np.newaxis, :] - self.centroids[np.newaxis, :, :]) ** 2).sum(axis=2))
            self.labels = np.argmin(distances, axis=1)

            # 3. 更新中心点
            new_centroids = np.zeros_like(self.centroids)
            for i in range(self.k):
                cluster_points = X[self.labels == i]
                if len(cluster_points) > 0:
                    new_centroids[i] = cluster_points.mean(axis=0)
                else:
                    new_centroids[i] = self.centroids[i]

            # 4. 判断收敛
            if np.allclose(self.centroids, new_centroids):
                break
            self.centroids = new_centroids


# --- 3. 模型评估 ---
def evaluate_model_sklearn(y_true, y_pred):
    labels = np.zeros_like(y_pred)
    for i in range(3):
        mask = (y_pred == i)
        if np.sum(mask) == 0: continue
        # 找出该簇中出现最多的真实标签
        most_common_label = mode(y_true[mask]).mode
        if isinstance(most_common_label, np.ndarray):
            most_common_label = most_common_label[0]
        labels[mask] = most_common_label

    # 使用 sklearn 计算准确率
    acc = accuracy_score(y_true, labels)

    # 使用 sklearn 计算轮廓系数
    sil = silhouette_score(X, y_pred)

    return acc, sil


# --- 主程序 ---
if __name__ == "__main__":
    # 1. 加载数据
    file_path = 'iris.data'
    X, y = load_data(file_path)

    # 2. 训练模型
    kmeans = KMeansManual(k=3)
    kmeans.fit(X)

    # 3. 评估模型
    acc, sil = evaluate_model_sklearn(y, kmeans.labels)

    print("=== 最终评估结果 ===")
    print(f"1. 聚类准确率 (Accuracy): {acc:.4f}")
    print(f"2. 轮廓系数 (Silhouette Score): {sil:.4f}")
    print(f"3. 聚类中心坐标:\n {kmeans.centroids}")

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# --- 1. 数据降维 (为了可视化) ---
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

# 将质心也转换到 PCA 空间
centroids_pca = pca.transform(kmeans.centroids)

# --- 2. 绘图设置 ---
# 创建 1行2列 的子图
# ax 是一个数组 [ax0, ax1]
fig, ax = plt.subplots(1, 2, figsize=(14, 6))

# 显式地取出两个子图对象
ax1 = ax[0]  # 左边的图：聚类结果
ax2 = ax[1]  # 右边的图：肘部法则

# --- 图1：聚类结果散点图 (使用 ax1) ---
ax1.scatter(X_pca[:, 0], X_pca[:, 1], c=kmeans.labels, cmap='viridis', alpha=0.6, s=50)
ax1.scatter(centroids_pca[:, 0], centroids_pca[:, 1], c='red', s=200, marker='X', label='质心')

ax1.set_title(f'K-Means 聚类结果 (PCA降维)\nK={kmeans.k}', fontsize=14)
ax1.set_xlabel('主成分 1')
ax1.set_ylabel('主成分 2')
ax1.legend()
ax1.grid(True, linestyle='--', alpha=0.7)

# --- 图2：肘部法则 (使用 ax2) ---
# 计算不同 K 值下的误差平方和 (WCSS)
inertias = []
K_range = range(1, 8)

for k in K_range:
    km_temp = KMeansManual(k=k)
    km_temp.fit(X)

    # 手动计算 WCSS
    wcss = 0
    for i in range(k):
        cluster_points = X[km_temp.labels == i]
        if len(cluster_points) > 0:
            wcss += np.sum((cluster_points - km_temp.centroids[i]) ** 2)
    inertias.append(wcss)

ax2.plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
ax2.axvline(x=3, color='r', linestyle='--', label='K=3')

ax2.set_title('肘部法则 (确定最佳 K 值)', fontsize=14)
ax2.set_xlabel('聚类数量 (K)')
ax2.set_ylabel('误差平方和 (WCSS)')
ax2.set_xticks(K_range)
ax2.legend()
ax2.grid(True, linestyle='--', alpha=0.7)

plt.tight_layout()
plt.show()

# 打印 PCA 信息

# 获取整个数组
ratios = pca.explained_variance_ratio_
print(f"PCA 主成分1 解释了 {ratios[0]:.2%} 的信息")
print(f"PCA 主成分2 解释了 {ratios[1]:.2%} 的信息")
print(f"总共保留了 {ratios.sum():.2%} 的原始数据信息")
