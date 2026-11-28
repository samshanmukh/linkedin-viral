"""Gradient-boosting engagement model (replaces the from-scratch transformer).

Train:   .venv/bin/python engagement_model.py      -> writes engagement_model.pkl
Predict: from engagement_model import predict

Why this model: with ~940 unique posts, a 20M-parameter transformer memorizes
the training set (in-sample R2 0.99) and does not generalize. Gradient boosting
on follower count plus writing-style features scores better on unseen posts
(see evaluate.py).

Post age is left out on purpose: a draft has no age, and the scraped posts are
all months old, so predictions mean "engagement once the post has settled".
"""

import json
import math
import os
import pickle

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from engagement_features import feature_matrix, post_features

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(PROJECT_DIR, "engagement_model.pkl")
MODEL_VERSION = 1


def _regressor(loss="squared_error", quantile=None):
    kwargs = dict(
        max_iter=300, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=20,
        l2_regularization=1.0, random_state=0, loss=loss,
    )
    if quantile is not None:
        kwargs["quantile"] = quantile
    return HistGradientBoostingRegressor(**kwargs)


def load_training_posts(path=None):
    path = path or default_training_path()
    with open(path, encoding="utf-8") as f:
        posts = json.load(f)["posts"]
    seen, unique = set(), []
    for post in posts:
        key = (post.get("content") or "").strip()
        if key and key not in seen and post.get("likes") is not None:
            seen.add(key)
            unique.append(post)
    return unique


def default_training_path():
    """posts_all.json (original + Bright Data posts) when present, else posts.json."""
    combined = os.path.join(PROJECT_DIR, "posts_all.json")
    return combined if os.path.exists(combined) else os.path.join(PROJECT_DIR, "posts.json")


def train(path=None):
    path = path or default_training_path()
    posts = load_training_posts(path)
    X, names = feature_matrix(posts, include_days_ago=False)
    likes = np.log1p(np.array([max(0, p["likes"]) for p in posts], float))
    has_comments = np.array([p.get("comments") is not None for p in posts])
    comments = np.log1p(np.array([max(0, p.get("comments") or 0) for p in posts], float))

    bundle = {
        "version": MODEL_VERSION,
        "feature_names": names,
        "likes": _regressor().fit(X, likes),
        "likes_low": _regressor("quantile", 0.2).fit(X, likes),
        "likes_high": _regressor("quantile", 0.8).fit(X, likes),
        "comments": _regressor().fit(X[has_comments], comments[has_comments]),
        "training_posts": len(posts),
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)
    print(f"Trained on {len(posts)} unique posts -> {MODEL_PATH}")
    return bundle


_cached = None


def _load():
    global _cached
    if _cached is None:
        if not os.path.exists(MODEL_PATH):
            raise RuntimeError("No engagement model found. Run 'python engagement_model.py' first.")
        with open(MODEL_PATH, "rb") as f:
            bundle = pickle.load(f)
        if bundle.get("version") != MODEL_VERSION:
            raise RuntimeError("Engagement model is outdated. Run 'python engagement_model.py'.")
        _cached = bundle
    return _cached


def predict(post_text, followers=None, has_image=False, metadata=None):
    bundle = _load()
    post = dict(metadata or {})
    post.update({"content": post_text, "followers": followers, "has_image": int(bool(has_image))})
    features = post_features(post, include_days_ago=False)
    row = np.array([[features[n] for n in bundle["feature_names"]]], dtype=float)

    def decode(name):
        return max(0.0, math.expm1(float(bundle[name].predict(row)[0])))

    likes, low, high = decode("likes"), decode("likes_low"), decode("likes_high")
    return {
        "likes": likes,
        "likes_low": min(low, likes),
        "likes_high": max(high, likes),
        "comments": decode("comments"),
        "followers_used": bool(followers),
    }


if __name__ == "__main__":
    train()
