from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, VarianceThreshold, chi2
from sklearn.linear_model import RidgeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.svm import LinearSVC, SVC



MODEL_WEIGHTS = {
    "svc": 2.0,
    "ridge": 1.0,
    "chi2_lsvc": 1.0,
}
DECISION_THRESHOLD = 0.01


def build_models() -> dict[str, Pipeline]:
    return {
        "svc": Pipeline(
            [
                ("variance", VarianceThreshold()),
                ("scale", MaxAbsScaler()),
                ("clf", SVC(C=0.1, kernel="linear")),
            ]
        ),
        "ridge": Pipeline(
            [
                ("variance", VarianceThreshold()),
                ("scale", MaxAbsScaler()),
                ("clf", RidgeClassifier(alpha=1.0)),
            ]
        ),
        "chi2_lsvc": Pipeline(
            [
                ("variance", VarianceThreshold()),
                ("select", SelectKBest(score_func=chi2, k=3000)),
                ("scale", MaxAbsScaler()),
                ("clf", LinearSVC(C=0.1, dual="auto", max_iter=20000)),
            ]
        ),
    }


def standardized_decision_score(model: Pipeline, x_train: pd.DataFrame, x_test: pd.DataFrame) -> np.ndarray:
    train_score = model.decision_function(x_train)
    test_score = model.decision_function(x_test)

    mean = float(np.mean(train_score))
    std = float(np.std(train_score))
    if std < 1e-8:
        std = 1.0

    return (test_score - mean) / std


def main() -> None:
    train = pd.read_csv("train.csv")
    test = pd.read_csv("test_features.csv")

    x_train = train.drop(columns=["target"])
    y_train = train["target"]

    weighted_scores = []
    weights = []

    for name, model in build_models().items():
        model.fit(x_train, y_train)
        weighted_scores.append(standardized_decision_score(model, x_train, test))
        weights.append(MODEL_WEIGHTS[name])

    ensemble_score = np.average(weighted_scores, axis=0, weights=np.asarray(weights, dtype=float))
    label = np.where(ensemble_score >= DECISION_THRESHOLD, 1, -1)

    submission = pd.DataFrame(
        {
            "id": np.arange(1, len(test) + 1),
            "label": label.astype(int),
        }
    )
    submission.to_csv("submission.csv", index=False)


if __name__ == "__main__":
    main()
