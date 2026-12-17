"""Stage 2b: scoring models.

All rankers share one interface: `score(X) -> np.ndarray` over the feature
matrix from FeatureExtractor. Higher is better.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .features import FEATURE_NAMES, IDX, N_FEATURES


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


class LogisticRanker:
    """P(engage | features), trained with L2-regularized logistic regression."""

    name = "learned"

    def __init__(self) -> None:
        self.w = np.zeros(N_FEATURES)
        self.b = 0.0
        self.mu = np.zeros(N_FEATURES)
        self.sd = np.ones(N_FEATURES)
        self.fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 600, lr: float = 0.5, l2: float = 1e-3) -> "LogisticRanker":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != N_FEATURES or len(X) != len(y):
            raise ValueError(f"expected X of shape (n, {N_FEATURES}) and y of length n")
        if len(y) == 0 or y.min() == y.max():
            raise ValueError("training data needs both positive and negative labels")
        self.mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd[sd < 1e-9] = 1.0
        self.sd = sd
        Z = (X - self.mu) / self.sd
        n = len(y)
        rate = y.mean()
        w = np.zeros(N_FEATURES)
        b = float(np.log(rate / (1 - rate)))
        for _ in range(epochs):
            g = sigmoid(Z @ w + b) - y
            w -= lr * (Z.T @ g / n + l2 * w)
            b -= lr * g.mean()
        self.w, self.b, self.fitted = w, b, True
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(((np.asarray(X) - self.mu) / self.sd) @ self.w + self.b)

    def contributions(self, x: np.ndarray) -> np.ndarray:
        """Per-feature contribution to the logit for one row (for explanations)."""
        return (np.asarray(x) - self.mu) / self.sd * self.w

    def weights(self) -> dict[str, float]:
        return {n: float(v) for n, v in zip(FEATURE_NAMES, self.w)}

    def to_dict(self) -> dict:
        return {"features": list(FEATURE_NAMES), "w": self.w.tolist(), "b": self.b,
                "mu": self.mu.tolist(), "sd": self.sd.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "LogisticRanker":
        if tuple(d["features"]) != FEATURE_NAMES:
            raise ValueError("model was trained with a different feature set")
        r = cls()
        r.w, r.b = np.array(d["w"]), float(d["b"])
        r.mu, r.sd = np.array(d["mu"]), np.array(d["sd"])
        r.fitted = True
        return r

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "LogisticRanker":
        return cls.from_dict(json.loads(Path(path).read_text()))


TASKS: tuple[str, ...] = ("like", "comment", "share", "hide")
DEFAULT_VALUE_WEIGHTS: dict[str, float] = {"like": 1.0, "comment": 2.0, "share": 3.0, "hide": -10.0}
MAX_ABS_WEIGHT = 100.0


class ValueModel:
    """Multi-task ranker: one P(action) head per task, combined by a value formula

        value = sum_t  weight_t * P(t | user, post)

    The heads are learned; the weights are a product decision (how much is a
    share worth vs a like? how bad is a hide?) and can change without retraining.
    """

    name = "learned"

    def __init__(self, heads: dict[str, LogisticRanker] | None = None,
                 weights: dict[str, float] | None = None) -> None:
        self.heads: dict[str, LogisticRanker] = heads or {}
        self.weights: dict[str, float] = dict(DEFAULT_VALUE_WEIGHTS)
        if weights:
            self.set_weights(weights)

    def fit(self, X: np.ndarray, Y: dict[str, np.ndarray], **kw) -> "ValueModel":
        missing = [t for t in TASKS if t not in Y]
        if missing:
            raise ValueError(f"missing labels for tasks: {missing}")
        self.heads = {t: LogisticRanker().fit(X, Y[t], **kw) for t in TASKS}
        return self

    def set_weights(self, weights: dict[str, float]) -> None:
        new = dict(self.weights)
        for t, w in weights.items():
            if t not in TASKS:
                raise ValueError(f"unknown task {t!r}; expected one of {list(TASKS)}")
            w = float(w)
            if not np.isfinite(w) or abs(w) > MAX_ABS_WEIGHT:
                raise ValueError(f"weight for {t!r} must be a finite number within ±{MAX_ABS_WEIGHT:g}")
            new[t] = w
        self.weights = new

    def predict_all(self, X: np.ndarray) -> dict[str, np.ndarray]:
        return {t: h.score(X) for t, h in self.heads.items()}

    def score(self, X: np.ndarray) -> np.ndarray:
        preds = self.predict_all(X)
        return sum(self.weights[t] * preds[t] for t in TASKS)

    def contributions(self, x: np.ndarray) -> np.ndarray:
        """Per-feature contribution to the value, linearized around this row:
        d(value) ≈ sum_t w_t * p_t * (1 - p_t) * d(logit_t)."""
        x = np.asarray(x, dtype=np.float64)
        total = np.zeros(N_FEATURES)
        for t, h in self.heads.items():
            p = float(h.score(x[None, :])[0])
            total += self.weights[t] * p * (1 - p) * h.contributions(x)
        return total

    def to_dict(self) -> dict:
        return {"weights": self.weights, "heads": {t: h.to_dict() for t, h in self.heads.items()}}

    @classmethod
    def from_dict(cls, d: dict) -> "ValueModel":
        return cls({t: LogisticRanker.from_dict(h) for t, h in d["heads"].items()}, d.get("weights"))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "ValueModel":
        return cls.from_dict(json.loads(Path(path).read_text()))


class HeuristicRanker:
    """Hand-tuned linear score; a reasonable cold-start ranker before any training data."""

    name = "heuristic"
    DEFAULT_WEIGHTS = {
        "recency": 1.0, "followed": 1.0, "author_affinity": 0.5, "topic_affinity": 2.0,
        "engagement_rate": 3.0, "velocity": 0.3, "popularity": 0.1, "author_quality": 2.0,
        "hide_rate": -5.0,
    }

    def __init__(self, weights: dict[str, float] | None = None) -> None:
        w = weights or self.DEFAULT_WEIGHTS
        self.w = np.array([w.get(n, 0.0) for n in FEATURE_NAMES])

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X) @ self.w


class ColumnRanker:
    """Ranks by a single feature, e.g. 'recency' = reverse-chronological feed."""

    def __init__(self, name: str, feature: str) -> None:
        self.name = name
        self.col = IDX[feature]

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X)[:, self.col].copy()


class RandomRanker:
    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.rng.random(len(X))
