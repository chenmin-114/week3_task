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

# --- 3. 手写数据标准化  ---
# 公式: (x - 均值) / 标准差
mean = np.mean(X, axis=0)
std = np.std(X, axis=0)
X_scaled = (X - mean) / std


# --- 4. 手写训练集/测试集划分 ---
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


# --- 1. 重新处理标签 y ---
# 质量 > 6 为好酒 (1), 否则为坏酒 (0)
y_binary = (y > 6).astype(int)

# 重新划分数据集（使用二分类标签）
X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split_custom(X_scaled, y_binary)

# --- 2. 定义逻辑回归模型类 ---
class LogisticRegressionScratch:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.lr = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.losses = []

    def _sigmoid(self, z):
        # 限制 z 的范围防止溢出
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        for i in range(self.n_iterations):
            # 前向传播
            linear_pred = np.dot(X, self.weights) + self.bias
            predictions = self._sigmoid(linear_pred)

            # 计算损失 (交叉熵损失)
            # 添加极小值防止 log(0)
            epsilon = 1e-10
            loss = (-1 / n_samples) * np.sum(y * np.log(predictions + epsilon) + (1 - y) * np.log(1 - predictions + epsilon))
            self.losses.append(loss)

            # 计算梯度
            dw = (1 / n_samples) * np.dot(X.T, (predictions - y))
            db = (1 / n_samples) * np.sum(predictions - y)

            # 更新参数
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

            if i % 100 == 0:
                print(f"逻辑回归迭代 {i}, 损失: {loss:.4f}")

    def predict(self, X):
        linear_pred = np.dot(X, self.weights) + self.bias
        y_pred = self._sigmoid(linear_pred)
        # 阈值设为 0.5
        class_pred = [1 if y > 0.5 else 0 for y in y_pred]
        return np.array(class_pred)

# --- 训练逻辑回归模型 ---
print("\n--- 开始训练逻辑回归模型 ---")
log_reg = LogisticRegressionScratch(learning_rate=0.05, n_iterations=1000)
log_reg.fit(X_train_clf, y_train_clf)

# --- 评估逻辑回归 ---
y_pred_clf = log_reg.predict(X_test_clf)

# 计算准确率
accuracy = np.mean(y_pred_clf == y_test_clf)
print(f"\n逻辑回归结果 (阈值>6为好酒):")
print(f"准确率: {accuracy * 100:.2f}%")


# --- 1：混淆矩阵 ---

# 1. 计算混淆矩阵的四个值
# 真实为0，预测为0 (真负例)
tn = np.sum((y_test_clf == 0) & (y_pred_clf == 0))
# 真实为0，预测为1 (假正例)
fp = np.sum((y_test_clf == 0) & (y_pred_clf == 1))
# 真实为1，预测为0 (假负例)
fn = np.sum((y_test_clf == 1) & (y_pred_clf == 0))
# 真实为1，预测为1 (真正例)
tp = np.sum((y_test_clf == 1) & (y_pred_clf == 1))


# 打印具体指标
print(f"真正例(好酒猜对): {tp}, 假负例(好酒猜错): {fn}")
print(f"真负例(坏酒猜对): {tn}, 假正例(坏酒猜错): {fp}")


# --- 2. 计算详细评估指标 ---

# 防止分母为0，加一个极小值
epsilon = 1e-10

# 1. 精确率：预测是好酒的里面，是真的好酒的比例
# Precision = TP / (TP + FP)
precision = tp / (tp + fp + epsilon)

# 2. 召回率：所有真正的好酒里面，被找出来的比例
# Recall = TP / (TP + FN)
recall = tp / (tp + fn + epsilon)

# 3. F1 分数：精确率和召回率的调和平均数
# F1 = 2 * (P * R) / (P + R)
f1_score = 2 * (precision * recall) / (precision + recall + epsilon)

print("-" * 30)
print("详细评估指标:")
print(f"准确率:  {accuracy:.4f}")
print(f"精确率:  {precision:.4f}")
print(f"召回率:  {recall:.4f}")
print(f"F1 分数: {f1_score:.4f}")
print("-" * 30)

# --- 4. 简单分析 ---
if precision > recall:
    print("分析: 模型比较保守，预测是好酒的一般都是真的好酒（宁缺毋滥）。")
else:
    print("分析: 模型比较激进，努力想把好酒都找出来，但可能会误杀一些坏酒（宁可错杀）。")