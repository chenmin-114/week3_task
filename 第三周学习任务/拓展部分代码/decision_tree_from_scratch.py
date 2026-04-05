#!/usr/bin/env python3

import os
import re
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.tree import DecisionTreeClassifier as SklearnDT


warnings.filterwarnings('ignore')


class Node:
    def __init__(self, gini, num_samples, num_samples_per_class, predicted_class):
        self.gini = gini
        self.num_samples = num_samples
        self.num_samples_per_class = num_samples_per_class
        self.predicted_class = predicted_class
        self.feature_index = None
        self.threshold = None
        self.left = None
        self.right = None


class DecisionTreeScratch:
    def __init__(self, max_depth=5, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_classes_ = None
        self.n_features_ = None
        self.tree_ = None

    def fit(self, X, y):
        self.n_classes_ = len(np.unique(y))
        self.n_features_ = X.shape[1]
        self.tree_ = self._grow_tree(X, y)

    def _gini(self, y):
        m = y.size
        if m == 0:
            return 0
        counts = np.bincount(y, minlength=self.n_classes_)
        prob = counts / m
        return 1.0 - np.sum(prob ** 2)

    def _best_split(self, X, y):
        m, n = X.shape
        if m < 2:
            return None, None
        best_idx, best_thr = None, None
        best_gini = 1.0
        for idx in range(n):
            sorted_idx = np.argsort(X[:, idx])
            x_sorted = X[sorted_idx, idx]
            y_sorted = y[sorted_idx]

            left_counts = np.zeros(self.n_classes_, dtype=int)
            right_counts = np.bincount(y_sorted, minlength=self.n_classes_)

            for i in range(1, m):
                cls = y_sorted[i - 1]
                left_counts[cls] += 1
                right_counts[cls] -= 1

                if x_sorted[i] == x_sorted[i - 1]:
                    continue

                gini_left = 1.0 - np.sum((left_counts / i) ** 2)
                gini_right = 1.0 - np.sum((right_counts / (m - i)) ** 2)
                gini = (i * gini_left + (m - i) * gini_right) / m

                if gini < best_gini:
                    best_gini = gini
                    best_idx = idx
                    best_thr = (x_sorted[i] + x_sorted[i - 1]) / 2.0

        return best_idx, best_thr

    def _grow_tree(self, X, y, depth=0):
        num_samples_per_class = [np.sum(y == i) for i in range(self.n_classes_)]
        predicted_class = int(np.argmax(num_samples_per_class))
        node = Node(
            gini=self._gini(y),
            num_samples=y.size,
            num_samples_per_class=num_samples_per_class,
            predicted_class=predicted_class,
        )

        if depth < self.max_depth and y.size >= self.min_samples_split and node.gini > 0.0:
            idx, thr = self._best_split(X, y)
            if idx is not None:
                indices_left = X[:, idx] <= thr
                X_left, y_left = X[indices_left], y[indices_left]
                X_right, y_right = X[~indices_left], y[~indices_left]
                if y_left.size > 0 and y_right.size > 0:
                    node.feature_index = idx
                    node.threshold = thr
                    node.left = self._grow_tree(X_left, y_left, depth + 1)
                    node.right = self._grow_tree(X_right, y_right, depth + 1)

        return node

    def predict(self, X):
        return np.array([self._predict_inputs(inputs) for inputs in X])

    def _predict_inputs(self, inputs):
        node = self.tree_
        while node.left:
            if inputs[node.feature_index] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.predicted_class


def find_first_column(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def load_titanic(local_path='train.csv'):
    if os.path.exists(local_path):
        print(f"加载本地 Titanic 文件: {local_path}")
        return pd.read_csv(local_path)
    try:
        import seaborn as sns
        print("未找到本地文件，尝试从 seaborn 加载 Titanic 数据集。")
        return sns.load_dataset('titanic')
    except Exception:
        print("未找到本地 train.csv，且 seaborn 不可用。将回退为 sklearn 的 Iris 数据集作为演示（非 Titanic）。")
        return None


def preprocess_titanic(df):
    df = df.copy()

    # 尝试识别常用列名
    surv_col = find_first_column(df, ['Survived', 'survived'])
    pclass_col = find_first_column(df, ['Pclass', 'pclass'])
    age_col = find_first_column(df, ['Age', 'age'])
    sibsp_col = find_first_column(df, ['SibSp', 'sibsp'])
    parch_col = find_first_column(df, ['Parch', 'parch'])
    fare_col = find_first_column(df, ['Fare', 'fare'])
    sex_col = find_first_column(df, ['Sex', 'sex'])
    embarked_col = find_first_column(df, ['Embarked', 'embarked'])
    name_col = find_first_column(df, ['Name', 'name'])

    if surv_col is None:
        raise ValueError('找不到生存列（Survived/survived）')

    # 缺失值填充
    if age_col is not None:
        df[age_col] = df[age_col].fillna(df[age_col].median())
    if fare_col is not None:
        df[fare_col] = df[fare_col].fillna(df[fare_col].median())
    if embarked_col is not None and df[embarked_col].isnull().any():
        try:
            mode = df[embarked_col].mode(dropna=True)[0]
            df[embarked_col] = df[embarked_col].fillna(mode)
        except Exception:
            df[embarked_col] = df[embarked_col].fillna('S')

    
    if sibsp_col is not None and parch_col is not None:
        df['FamilySize'] = df[sibsp_col].fillna(0).astype(int) + df[parch_col].fillna(0).astype(int) + 1
    else:
        df['FamilySize'] = 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

    # Title 提取
    if name_col is not None:
        df['Title'] = df[name_col].astype(str).str.extract(',\s*([^\.]+)\.', expand=False)
        df['Title'] = df['Title'].str.strip()
        df['Title'] = df['Title'].replace([
            'Lady','Countess','Capt','Col','Don','Dr','Major','Rev','Sir','Jonkheer','Dona'
        ], 'Rare')
        df['Title'] = df['Title'].replace({'Mlle':'Miss','Ms':'Miss','Mme':'Mrs'})
        df['Title'] = df['Title'].fillna('Rare')

    # 类别编码（one-hot）
    dummy_cols = []
    if sex_col is not None:
        dummy_cols.append(sex_col)
    if embarked_col is not None:
        dummy_cols.append(embarked_col)
    if 'Title' in df.columns:
        dummy_cols.append('Title')

    if dummy_cols:
        df = pd.get_dummies(df, columns=dummy_cols, drop_first=True)

    # 去掉非特征列
    drop_list = [c for c in ['PassengerId','Name','Ticket','Cabin','alive','who','adult_male','deck','embark_town','class'] if c in df.columns]

    features = [c for c in df.columns if c not in drop_list and c != surv_col and pd.api.types.is_numeric_dtype(df[c])]

    X = df[features].values
    y = df[surv_col].values.astype(int)

    print(f"预处理后样本数={len(df)}, 特征数={X.shape[1]}")
    print("使用特征:", features)
    return X, y, features


def main():
    df = load_titanic('train.csv')
    if df is None:
        
        from sklearn import datasets
        iris = datasets.load_iris()
        X = iris.data
        y = iris.target
        features = iris.feature_names
        print("使用 Iris 数据集作为回退演示（非 Titanic）。")
    else:
        X, y, features = preprocess_titanic(df)

    
    classes = np.unique(y)
    mapping = {v: i for i, v in enumerate(classes)}
    y_mapped = np.array([mapping[v] for v in y])

    X_train, X_test, y_train, y_test = train_test_split(X, y_mapped, test_size=0.2, random_state=42, stratify=y_mapped)

    # 自实现决策树
    tree = DecisionTreeScratch(max_depth=5, min_samples_split=10)
    tree.fit(X_train, y_train)
    y_pred = tree.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"DecisionTreeScratch accuracy: {acc:.4f}")
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
    print("Classification report:\n", classification_report(y_test, y_pred))

    # sklearn 基线
    sk_tree = SklearnDT(max_depth=5, random_state=42)
    sk_tree.fit(X_train, y_train)
    y_pred_sk = sk_tree.predict(X_test)
    acc_sk = accuracy_score(y_test, y_pred_sk)
    print(f"sklearn DecisionTree accuracy: {acc_sk:.4f}")
    print("Confusion matrix (sklearn):\n", confusion_matrix(y_test, y_pred_sk))
    print("Classification report (sklearn):\n", classification_report(y_test, y_pred_sk))


if __name__ == '__main__':
    main()
