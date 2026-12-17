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
                 diversify_results: bool = True) -> list[FeedItem]:
        if user_id not in self.store.users:
            raise KeyError(f"unknown user {user_id!r}")
        now = self.store.clock if now is None else now
        k = self.config.k if k is None else k
        posts = self.candidates.generate(user_id, now)
        if not posts:
            return []
        X = self.extractor.extract(user_id, posts, now)
        scores = self.ranker.score(X)
        order = np.argsort(-scores, kind="stable")
        ranked = [(posts[i], float(scores[i]), int(i)) for i in order]
        if diversify_results:
            ranked = diversify(ranked, k, self.config.diversity_lambda, self.config.max_per_author)
        else:
            ranked = ranked[:k]
        return [FeedItem(post, score, self._explain(user_id, post, X[i])) for post, score, i in ranked]

    def _explain(self, user_id: str, post: Post, x: np.ndarray) -> list[str]:
        contrib = getattr(self.ranker, "contributions", None)
        if contrib is None:
            return []
        c = contrib(x)
        reasons = []
        for j in np.argsort(-c)[:3]:
            if c[j] <= 0.05:
                break
            text = _reason(FEATURE_NAMES[j], post, self.store.topic_profile(user_id))
            if text:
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
