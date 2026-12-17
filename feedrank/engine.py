"""The full pipeline: candidates -> features -> score -> re-rank -> explain."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .candidates import CandidateConfig, CandidateGenerator
from .features import FEATURE_NAMES, FeatureExtractor
from .models import FeedItem, Post
from .rerank import diversify
from .store import Store


@dataclass
class FeedConfig:
    k: int = 20
    diversity_lambda: float = 0.3
    max_per_author: int = 2
    candidates: CandidateConfig = field(default_factory=CandidateConfig)


class FeedEngine:
    def __init__(self, store: Store, ranker, config: FeedConfig | None = None, seed: int = 0) -> None:
        self.store = store
        self.ranker = ranker
        self.config = config or FeedConfig()
        self.extractor = FeatureExtractor(store)
        self.candidates = CandidateGenerator(store, self.config.candidates, seed=seed)

    def get_feed(self, user_id: str, now: float | None = None, k: int | None = None,
                 diversify_results: bool = True, ranker=None) -> list[FeedItem]:
        """Rank a feed. `ranker` overrides the engine's ranker for this call
        (e.g. a chronological ranker for a "Most Recent" view)."""
        if user_id not in self.store.users:
            raise KeyError(f"unknown user {user_id!r}")
        ranker = ranker or self.ranker
        now = self.store.clock if now is None else now
        k = self.config.k if k is None else k
        posts = self.candidates.generate(user_id, now)
        if not posts:
            return []
        X = self.extractor.extract(user_id, posts, now)
        scores = ranker.score(X)
        order = np.argsort(-scores, kind="stable")
        ranked = [(posts[i], float(scores[i]), int(i)) for i in order]
        if diversify_results:
            ranked = diversify(ranked, k, self.config.diversity_lambda, self.config.max_per_author)
        else:
            ranked = ranked[:k]
        rows = np.array([i for _, _, i in ranked], dtype=int)
        preds = ranker.predict_all(X[rows]) if hasattr(ranker, "predict_all") and len(rows) else None
        profile = self.store.topic_profile(user_id)
        items = []
        for n, (post, score, i) in enumerate(ranked):
            contrib = ranker.contributions(X[i]) if hasattr(ranker, "contributions") else None
            items.append(FeedItem(
                post, score,
                reasons=_reasons(contrib, post, profile) if contrib is not None else [],
                predictions={t: float(p[n]) for t, p in preds.items()} if preds else None,
                breakdown=_breakdown(contrib) if contrib is not None else None,
            ))
        return items


def _breakdown(c: np.ndarray) -> list[tuple[str, float]]:
    return [(FEATURE_NAMES[j], float(c[j])) for j in np.argsort(-np.abs(c))]


def _reasons(c: np.ndarray, post: Post, profile: dict[str, float]) -> list[str]:
    """Human-readable reasons from the features that pushed this post up the most."""
    top = float(np.max(np.abs(c))) if len(c) else 0.0
    reasons = []
    for j in np.argsort(-c)[:3]:
        if c[j] <= 0 or c[j] < 0.15 * top:
            break
        text = _reason(FEATURE_NAMES[j], post, profile)
        if text and text not in reasons:
            reasons.append(text)
    return reasons


def _reason(feature: str, post: Post, profile: dict[str, float]) -> str | None:
    if feature == "followed":
        return f"You follow {post.author_id}"
    if feature == "author_affinity":
        return f"You often engage with {post.author_id}"
    if feature == "topic_affinity":
        best = max(post.topics, key=lambda t: profile.get(t, 0.0), default=None)
        return f"Matches your interest in {best}" if best else None
    if feature == "velocity":
        return "Trending right now"
    if feature == "recency":
        return "Fresh post"
    if feature in ("engagement_rate", "popularity"):
        return "Popular with readers"
    if feature == "author_quality":
        return f"{post.author_id}'s posts get strong engagement"
    return None
