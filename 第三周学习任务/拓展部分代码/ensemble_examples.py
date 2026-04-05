#!/usr/bin/env python3

import warnings
warnings.filterwarnings('ignore')

import numpy as np
from collections import Counter
from sklearn import datasets
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.base import clone


def load_titanic_like():
    
    try:
        import decision_tree_from_scratch as dt
        df = dt.load_titanic('train.csv')
        if df is not None:
            X, y, features = dt.preprocess_titanic(df)
            return X, y, features
    except Exception:
        pass
    return None, None, None


def load_dataset():
    X, y, features = load_titanic_like()
    if X is not None:
        print('使用 Titanic 数据（或 seaborn 备选数据）进行演示')
        return X, y, features
    iris = datasets.load_iris()
    print('回退到 Iris 数据集（示例）')
    X = iris.data
    y = iris.target
    features = iris.feature_names
    return X, y, features


def majority_vote(preds):
    
    preds = np.asarray(preds)
    n_samples = preds.shape[1]
    out = np.zeros(n_samples, dtype=int)
    for i in range(n_samples):
        counts = Counter(preds[:, i])
        out[i] = counts.most_common(1)[0][0]
    return out


def bagging_from_scratch(X_train, y_train, X_test, base_estimator, n_estimators=20, max_samples=1.0, random_state=42):
    rng = np.random.RandomState(random_state)
    models = []
    n = X_train.shape[0]
    sample_size = int(max_samples * n)
    for t in range(n_estimators):
        idx = rng.randint(0, n, size=sample_size)
        model = clone(base_estimator)
        model.fit(X_train[idx], y_train[idx])
        models.append(model)
    # predict
    preds = np.array([m.predict(X_test) for m in models])
    y_pred = majority_vote(preds)
    return y_pred, models


def ada_boost_from_scratch(X_train, y_train, X_test, n_estimators=50):
    # 仅二分类实现，要求 y in {0,1}
    classes = np.unique(y_train)
    if len(classes) != 2:
        raise ValueError('AdaBoost-from-scratch 仅支持二分类（y 需为 0/1）')
    n = X_train.shape[0]
    # map labels to {-1, +1}
    y_signed = np.where(y_train == classes[0], -1, 1)
    w = np.ones(n) / n
    models = []
    alphas = []
    for t in range(n_estimators):
        stump = DecisionTreeClassifier(max_depth=1, random_state=42)
        stump.fit(X_train, y_train, sample_weight=w)
        pred = stump.predict(X_train)
        pred_signed = np.where(pred == classes[0], -1, 1)
        incorrect = (pred_signed != y_signed).astype(float)
        err = np.dot(w, incorrect) / w.sum()
        if err <= 0 or err >= 0.5:
            # 停止条件
            break
        alpha = 0.5 * np.log((1 - err) / err)
        # 更新权重
        w = w * np.exp(-alpha * y_signed * pred_signed)
        w = w / w.sum()
        models.append(stump)
        alphas.append(alpha)

    # 预测
    if len(models) == 0:
        return np.zeros(X_test.shape[0], dtype=int), models, alphas
    preds = np.array([np.where(m.predict(X_test) == classes[0], -1, 1) for m in models])
    agg = np.tensordot(alphas, preds, axes=(0, 0))
    y_pred_signed = np.sign(agg)
    y_pred = np.where(y_pred_signed == -1, classes[0], classes[1])
    return y_pred, models, alphas


def stacking_manual(base_models, meta_model, X_train, y_train, X_test, n_folds=5):
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    n_train = X_train.shape[0]
    n_test = X_test.shape[0]
    n_classes = len(np.unique(y_train))
    meta_train = np.zeros((n_train, len(base_models) * n_classes))
    meta_test = np.zeros((n_test, len(base_models) * n_classes))

    for i, model in enumerate(base_models):
        meta_test_fold = np.zeros((n_test, n_folds * n_classes))
        meta_val = np.zeros((n_train, n_classes))
        for j, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
            clone_m = clone(model)
            clone_m.fit(X_train[train_idx], y_train[train_idx])
            if hasattr(clone_m, 'predict_proba'):
                proba = clone_m.predict_proba(X_train[val_idx])
            else:
                # 用 one-hot 形式的 predict
                preds = clone_m.predict(X_train[val_idx])
                proba = np.zeros((len(preds), n_classes))
                for k, p in enumerate(preds):
                    proba[k, p] = 1
            meta_train[val_idx, i * n_classes:(i + 1) * n_classes] = proba
            # 对测试集，使用该折训练的模型预测，作为该折的测试预测
            if hasattr(clone_m, 'predict_proba'):
                meta_test_fold[:, j * n_classes:(j + 1) * n_classes] = clone_m.predict_proba(X_test)
            else:
                preds = clone_m.predict(X_test)
                tmp = np.zeros((n_test, n_classes))
                for k, p in enumerate(preds):
                    tmp[k, p] = 1
                meta_test_fold[:, j * n_classes:(j + 1) * n_classes] = tmp

        # 折合并：对测试集的每个折预测做平均
        # meta_test shape accumulation: n_test x (n_folds*n_classes) -> 平均每 n_classes 列
        meta_test[:, i * n_classes:(i + 1) * n_classes] = meta_test_fold.reshape(n_test, n_folds, n_classes).mean(axis=1)

    # 训练元模型
    meta_model.fit(meta_train, y_train)
    y_pred = meta_model.predict(meta_test)
    return y_pred


def evaluate(name, y_true, y_pred):
    print('\n' + '=' * 40)
    print(name)
    print('Accuracy:', accuracy_score(y_true, y_pred))
    print('Confusion matrix:\n', confusion_matrix(y_true, y_pred))
    print('Classification report:\n', classification_report(y_true, y_pred, zero_division=0))


def main():
    X, y, features = load_dataset()

    # 简化：对含有 >2 类的数据保留全部用于 Bagging/RandomForest/Stacking，但 AdaBoost-from-scratch 将跳过

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 基线：单棵树
    base = DecisionTreeClassifier(max_depth=5, random_state=42)
    base.fit(X_train, y_train)
    y_base = base.predict(X_test)
    evaluate('Baseline DecisionTree', y_test, y_base)

    # 手写 Bagging
    y_bag, bag_models = bagging_from_scratch(X_train, y_train, X_test, base_estimator=DecisionTreeClassifier(max_depth=5), n_estimators=25)
    evaluate('Bagging-from-scratch (DecisionTree)', y_test, y_bag)


    try:
        bag_sk = BaggingClassifier(estimator=DecisionTreeClassifier(max_depth=5), n_estimators=25, random_state=42)
    except TypeError:
        bag_sk = BaggingClassifier(base_estimator=DecisionTreeClassifier(max_depth=5), n_estimators=25, random_state=42)
    bag_sk.fit(X_train, y_train)
    y_bag_sk = bag_sk.predict(X_test)
    evaluate('sklearn BaggingClassifier', y_test, y_bag_sk)

    # RandomForest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_rf = rf.predict(X_test)
    evaluate('RandomForest (sklearn)', y_test, y_rf)

    # AdaBoost-from-scratch: 仅在二分类时运行
    if len(np.unique(y_train)) == 2:
        y_ada, ada_models, alphas = ada_boost_from_scratch(X_train, y_train, X_test, n_estimators=50)
        evaluate('AdaBoost-from-scratch', y_test, y_ada)
        # sklearn AdaBoost
        ada_sk = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=50, random_state=42)
        ada_sk.fit(X_train, y_train)
        y_ada_sk = ada_sk.predict(X_test)
        evaluate('sklearn AdaBoost', y_test, y_ada_sk)
    else:
        print('\nAdaBoost-from-scratch 跳过（非二分类数据）')

    # Stacking
    base_models = [LogisticRegression(max_iter=1000), RandomForestClassifier(n_estimators=50, random_state=42), DecisionTreeClassifier(max_depth=5)]
    meta_model = LogisticRegression(max_iter=1000)
    y_stack = stacking_manual(base_models, meta_model, X_train, y_train, X_test, n_folds=5)
    evaluate('Stacking (manual)', y_test, y_stack)


if __name__ == '__main__':
    main()
