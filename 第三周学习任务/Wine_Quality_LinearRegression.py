import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- 1. 读取数据 ---
file_path = 'winequality-red.csv'
data = pd.read_csv(file_path, sep=';')

# --- 2. 数据清洗与特征分离 ---
# X 是所有特征列，y 是目标列 'quality'
X = data.drop('quality', axis=1).values
y = data['quality'].values

# --- 3. 数据标准化  ---
# 公式: (x - 均值) / 标准差
mean = np.mean(X, axis=0)
std = np.std(X, axis=0)
X_scaled = (X - mean) / std


# --- 4. 训练集/测试集划分 ---
def train_test_split_custom(X, y, test_size=0.2, seed=42):
    np.random.seed(seed)
    # 生成随机索引
    indices = np.random.permutation(len(X))
    # 计算分割点
    split_idx = int(len(X) * (1 - test_size))

    # 划分索引
    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


X_train, X_test, y_train, y_test = train_test_split_custom(X_scaled, y)

print(f"训练集特征形状: {X_train.shape}")
print(f"测试集特征形状: {X_test.shape}")



# --- 定义线性回归模型类 ---
class LinearRegressionScratch:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.lr = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.losses = []

    def fit(self, X, y):
        # 初始化参数
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        # 梯度下降
        for i in range(self.n_iterations):
            # 1. 前向传播：计算预测值 y = wx + b
            y_pred = np.dot(X, self.weights) + self.bias

            # 2. 计算损失 (MSE)
            loss = (1 / n_samples) * np.sum((y_pred - y) ** 2)
            self.losses.append(loss)

            # 3. 计算梯度
            dw = (2 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (2 / n_samples) * np.sum(y_pred - y)

            # 4. 更新参数
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

            # 每100次打印一次损失
            if i % 100 == 0:
                print(f"线性回归迭代 {i}, 损失: {loss:.4f}")

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias


# --- 训练线性回归模型 ---
print("\n--- 开始训练线性回归模型 ---")
lin_reg = LinearRegressionScratch(learning_rate=0.01, n_iterations=1000)
lin_reg.fit(X_train, y_train)

# --- 评估线性回归 ---
y_pred_lin = lin_reg.predict(X_test)

# 计算均方误差 (MSE)
mse = np.mean((y_pred_lin - y_test) ** 2)
# 计算 R2 分数
ss_res = np.sum((y_test - y_pred_lin) ** 2)
ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
r2 = 1 - (ss_res / ss_tot)

print(f"\n线性回归结果:")
print(f"MSE: {mse:.4f}")
print(f"R2 Score: {r2:.4f}")


# --- 5. 线性回归可视化 ---

# 计算残差 (真实值 - 预测值)
residuals = y_test - y_pred_lin

plt.style.use('seaborn-v0_8')
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号

# === 图1: 残差图 ===
# 作用：如果模型完美，点应该随机分布在0轴上下。
# 如果呈现"U型"或"漏斗型"，说明模型没学好。
plt.figure(figsize=(8, 6))
plt.scatter(y_pred_lin, residuals, alpha=0.5, color='purple')
plt.axhline(0, color='red', linestyle='--') # 画一条0轴参考线
plt.xlabel('预测值')
plt.ylabel('残差 (真实值 - 预测值)')
plt.title('残差分布图')
plt.grid(True)
plt.show()

# === 图2: 预测值与真实值分布对比 ===
# 作用：看模型预测的整体趋势是否偏离

plt.figure(figsize=(8, 6))
plt.hist(y_test, bins=20, alpha=0.5, label='真实评分', color='blue', edgecolor='black')
plt.hist(y_pred_lin, bins=20, alpha=0.5, label='预测评分', color='orange', edgecolor='black')
plt.xlabel('酒质评分')
plt.ylabel('样本数量')
plt.title('真实值与预测值分布对比')
plt.legend()
plt.grid(True, axis='y')
plt.show()

# === 图3: 特征重要性 (系数) ===
# 作用：看哪个特征对结果影响最大
# 因为数据做过标准化，系数的大小直接代表影响程度
feature_names = data.drop('quality', axis=1).columns
coefficients = lin_reg.weights # 获取训练好的权重

plt.figure(figsize=(10, 6))
plt.barh(feature_names, coefficients, color='skyblue')
plt.xlabel('系数大小')
plt.title('特征对酒质的影响程度 (系数越大影响越大)')
plt.grid(True, axis='x')
plt.show()

# === 打印详细误差分析 ===
print("-" * 30)
print("误差详细分析:")
print(f"平均绝对误差: {np.mean(np.abs(residuals)):.4f}") # 平均猜错多少分
print(f"最大误差: {np.max(np.abs(residuals)):.4f}")      # 最离谱的一次猜错多少
print(f"R² 分数: {r2:.4f}")
print("-" * 30)

# 简单解读
if r2 < 0.1:
    print("提示: R² 很低，说明线性关系不强，或者特征里缺少关键信息。")
else:
    print("提示: 模型捕捉到了一定的线性规律。")

