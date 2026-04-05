#!/usr/bin/env python3

import os
import io
import sys
import re
import zipfile
import urllib.request
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB


def find_local_sms_file():
    candidates = {'SMSSpamCollection', 'smsspamcollection', 'spam.csv', 'SMSSpamCollection.tsv', 'sms_spam.csv'}
    for root, _, files in os.walk(os.getcwd()):
        for f in files:
            name = f.lower()
            if f in candidates or ('sms' in name and 'spam' in name) or name == 'spam.csv':
                return os.path.join(root, f)
    return None


def download_uci_sms(dest_path='SMSSpamCollection'):
    url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip'
    print('尝试下载 UCI SMS Spam 数据集...')
    try:
        with urllib.request.urlopen(url, timeout=20) as resp:
            data = resp.read()
        z = zipfile.ZipFile(io.BytesIO(data))
        
        members = z.namelist()
        target = None
        for m in members:
            if 'SMSSpamCollection' in m:
                target = m
                break
        if target is None:
            print('ZIP 内未找到 SMSSpamCollection 文件，列出成员:', members)
            return None
        raw = z.read(target)
        with open(dest_path, 'wb') as f:
            f.write(raw)
        print('下载并解压到', dest_path)
        return dest_path
    except Exception as e:
        print('下载失败：', e)
        return None


def load_sms_dataframe(path=None):
    if path is None:
        path = find_local_sms_file()
    if path and os.path.exists(path):
        try:
            df = pd.read_csv(path, sep='\t', header=None, names=['label', 'text'], encoding='latin-1')
            return df
        except Exception:
            try:
                df = pd.read_csv(path, encoding='latin-1')
                return df
            except Exception:
                raise
    # 尝试下载
    down = download_uci_sms()
    if down and os.path.exists(down):
        return load_sms_dataframe(down)
    return None


_token_regex = re.compile(r"\b[a-z0-9]+\b")


def tokenize(text):
    if not isinstance(text, str):
        return []
    text = text.lower()
    # 替换常见分隔符，保留字母和数字
    tokens = _token_regex.findall(text)
    return tokens


def build_vocab(docs, min_freq=1):
    freq = Counter()
    for doc in docs:
        freq.update(set(tokenize(doc)))
    vocab = {w: i for i, (w, c) in enumerate(freq.items()) if c >= min_freq}
    return vocab


def vectorize_counts(docs, vocab):
    V = len(vocab)
    rows = []
    for doc in docs:
        cnt = Counter(tokenize(doc))
        vec = np.zeros(V, dtype=np.int64)
        for w, c in cnt.items():
            if w in vocab:
                vec[vocab[w]] = c
        rows.append(vec)
    return np.array(rows)


class MultinomialNBFromScratch:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.class_log_prior_ = None
        self.feature_log_prob_ = None
        self.classes_ = None
        self.vocab_ = None

    def fit(self, X_counts, y):
        
        self.classes_, counts = np.unique(y, return_counts=True)
        n_classes = len(self.classes_)
        V = X_counts.shape[1]
        class_count = counts
        self.class_log_prior_ = np.log(class_count / class_count.sum())
        feature_count = np.zeros((n_classes, V), dtype=np.float64)
        total_count = np.zeros(n_classes, dtype=np.float64)
        for i, c in enumerate(self.classes_):
            Xc = X_counts[y == c]
            s = Xc.sum(axis=0)
            feature_count[i, :] = s
            total_count[i] = s.sum()

        
        smoothed = feature_count + self.alpha
        smoothed_total = total_count + self.alpha * V
        self.feature_log_prob_ = np.log(smoothed / smoothed_total[:, None])

    def predict(self, X_counts):
        
        jll = (X_counts @ self.feature_log_prob_.T) + self.class_log_prior_
        return self.classes_[np.argmax(jll, axis=1)]


def prepare_data_and_train(df):
    
    df = df.copy()
    if 'label' not in df.columns or 'text' not in df.columns:
        
        candidates = [('v1','v2'), ('type','text'), ('label','message'), ('label','text')]
        for a, b in candidates:
            if a in df.columns and b in df.columns:
                df = df.rename(columns={a: 'label', b: 'text'})
                break

    df = df[['label', 'text']].dropna()
    df['label'] = df['label'].str.strip().str.lower()
    label_map = {v: i for i, v in enumerate(sorted(df['label'].unique()))}
    y = df['label'].map(label_map).values

    X_train_text, X_test_text, y_train, y_test = train_test_split(df['text'].values, y, test_size=0.2, random_state=42, stratify=y)

    # 构建词表
    vocab = build_vocab(X_train_text, min_freq=1)
    print(f"词表大小: {len(vocab)}")
    X_train_counts = vectorize_counts(X_train_text, vocab)
    X_test_counts = vectorize_counts(X_test_text, vocab)

    # 训练手写 Multinomial NB
    nb = MultinomialNBFromScratch(alpha=1.0)
    nb.fit(X_train_counts, y_train)
    y_pred = nb.predict(X_test_counts)

    print('\nFrom-scratch MultinomialNB 评估：')
    print('Accuracy:', accuracy_score(y_test, y_pred))
    print('Confusion matrix:\n', confusion_matrix(y_test, y_pred))
    print('Classification report:\n', classification_report(y_test, y_pred, zero_division=0))

    
    cv = CountVectorizer(lowercase=True, token_pattern=r"\b[a-z0-9]+\b")
    X_train_cv = cv.fit_transform(X_train_text)
    X_test_cv = cv.transform(X_test_text)
    mnb = MultinomialNB(alpha=1.0)
    mnb.fit(X_train_cv, y_train)
    y_pred_sk = mnb.predict(X_test_cv)
    print('\nsklearn MultinomialNB 评估：')
    print('Accuracy:', accuracy_score(y_test, y_pred_sk))
    print('Confusion matrix:\n', confusion_matrix(y_test, y_pred_sk))
    print('Classification report:\n', classification_report(y_test, y_pred_sk, zero_division=0))


def fallback_demo():
    # 如果无法获取 SMS 数据集，使用 sklearn 的 20newsgroups 做二分类演示
    print('无法获取 SMS 数据集，使用 sklearn 的示例文本数据作为回退。')
    from sklearn.datasets import fetch_20newsgroups
    cats = ['sci.space', 'rec.sport.hockey']
    data = fetch_20newsgroups(subset='all', categories=cats, remove=('headers','footers','quotes'))
    df = pd.DataFrame({'label': [data.target_names[i] for i in data.target], 'text': data.data})
    prepare_data_and_train(df)


def main():
    print('查找本地 SMS Spam 数据集...')
    local = find_local_sms_file()
    df = None
    if local:
        print('找到本地文件:', local)
        try:
            df = load_sms_dataframe(local)
        except Exception as e:
            print('读取本地文件出错:', e)

    if df is None:
        df = load_sms_dataframe()

    if df is None:
        fallback_demo()
        return

    print('载入数据条数:', len(df))
    # 规范列名
    if 'label' not in df.columns or 'text' not in df.columns:
        # 尝试以第一列为 label, 第二列为 text
        df = df.rename(columns={df.columns[0]: 'label', df.columns[1]: 'text'})

    prepare_data_and_train(df)


if __name__ == '__main__':
    main()
