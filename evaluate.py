"""Compare the transformer checkpoint against simple baselines.

Usage: .venv/bin/python evaluate.py

Metrics are computed on log1p(likes):
  MAE   - mean absolute error in log space (lower is better; 0.69 ~ "off by 2x")
  R2    - share of variance explained (higher is better; 0 = predicting the mean)
  rho   - Spearman rank correlation (does it order posts correctly?)
Baselines use 5-fold cross-validation, so their scores are on unseen posts.
The transformer was trained on every post, so its score is in-sample (flattering).
"""

import json
import os

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from engagement_features import feature_matrix
from features import normalize_numeric_features
from train import load_checkpoint

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_posts():
    with open(os.path.join(PROJECT_DIR, "posts.json"), encoding="utf-8") as f:
        posts = json.load(f)["posts"]
    seen, unique = set(), []
    for post in posts:
        key = (post.get("content") or "").strip()
        if key and key not in seen and post.get("likes") is not None:
            seen.add(key)
            unique.append(post)
    return unique


def score(name, y, pred):
    mae = np.mean(np.abs(y - pred))
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    rho = spearmanr(y, pred).statistic
    print(f"{name:<44} MAE {mae:5.3f}   R2 {r2:6.3f}   rho {rho:5.3f}")


def transformer_predictions(posts):
    model, tokenizer = load_checkpoint("checkpoint_pro.pt")
    model.eval()
    preds = []
    blank = torch.zeros((1, 3, 128, 128))
    with torch.no_grad():
        for post in posts:
            ids = torch.tensor([tokenizer.encode(post["content"], max_len=model.max_len)])
            values, mask = normalize_numeric_features(post)
            _, likes, _, _ = model(
                ids,
                image_tensor=blank,
                numeric_tensor=torch.tensor([values]),
                numeric_mask=torch.tensor([mask]),
            )
            preds.append(likes.item())
    return np.array(preds)


def cross_validated(make_model, X, y, folds=5, seed=0):
    pred = np.zeros_like(y)
    for train_idx, test_idx in KFold(folds, shuffle=True, random_state=seed).split(X):
        model = make_model()
        model.fit(X[train_idx], y[train_idx])
        pred[test_idx] = model.predict(X[test_idx])
    return pred


def main():
    posts = load_posts()
    y = np.log1p(np.array([p["likes"] for p in posts], dtype=float))
    print(f"{len(posts)} unique posts, median likes {np.expm1(np.median(y)):.0f}\n")

    score("Baseline: always predict median", y, np.full_like(y, np.median(y)))

    followers = np.array([p.get("followers") or 0 for p in posts], dtype=float)
    X_f = np.column_stack([np.log1p(followers), followers == 0])
    score("Baseline: followers only (linear, CV)", y, cross_validated(lambda: Ridge(1.0), X_f, y))

    X, names = feature_matrix(posts, include_days_ago=True)
    gbm = lambda: HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=20,
        l2_regularization=1.0, random_state=0,
    )
    score("Gradient boosting, all features (CV)", y, cross_validated(gbm, X, y))

    X_nd, names_nd = feature_matrix(posts, include_days_ago=False)
    score("Gradient boosting, no post age (CV)", y, cross_validated(gbm, X_nd, y))

    X_text = X_nd[:, [i for i, n in enumerate(names_nd) if n not in ("log_followers", "followers_missing", "log_days_ago", "days_missing", "log_user_posts", "log_user_articles")]]
    score("Gradient boosting, text style only (CV)", y, cross_validated(gbm, X_text, y))

    score("Transformer checkpoint (IN-SAMPLE)", y, transformer_predictions(posts))


if __name__ == "__main__":
    main()
