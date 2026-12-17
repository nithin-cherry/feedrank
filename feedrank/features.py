"""Stage 2a: feature extraction for (user, post, now) triples.

The same extractor is used when logging training data and when serving,
which keeps training and serving features consistent.
"""
from __future__ import annotations

import math

import numpy as np

from .models import Post
from .store import Store

FEATURE_NAMES: tuple[str, ...] = (
    "recency",          # exp(-age / tau)
    "followed",         # 1 if user follows the author
    "author_affinity",  # signed log of the user's past engagement with the author
    "topic_affinity",   # cosine(user topic profile, post topics)
    "engagement_rate",  # smoothed weighted engagement per view
    "velocity",         # log1p(decayed recent engagement)
    "popularity",       # log1p(total weighted engagement)
    "author_quality",   # smoothed engagement per view across the author's posts
    "hide_rate",        # smoothed hides per view
)
N_FEATURES = len(FEATURE_NAMES)
IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}

# Bayesian smoothing: pretend every post/author starts with this many views
# at the global prior rate, so a 1/1 post doesn't outrank a 300/1000 post.
PRIOR_VIEWS = 20.0
PRIOR_RATE = 0.1


class FeatureExtractor:
    def __init__(self, store: Store, recency_tau_h: float = 24.0) -> None:
        self.store = store
        self.tau = recency_tau_h

    def extract(self, user_id: str, posts: list[Post], now: float) -> np.ndarray:
        s = self.store
        user = s.users[user_id]
        affinity = s.user_author.get(user_id, {})
        profile = s.topic_profile(user_id)
        pnorm = math.sqrt(sum(v * v for v in profile.values())) or 1.0

        X = np.zeros((len(posts), N_FEATURES), dtype=np.float64)
        for i, post in enumerate(posts):
            st = s.post_stats[post.id]
            age = max(now - post.created_at, 0.0)
            aff = affinity.get(post.author_id, 0.0)
            topic_dot = sum(profile.get(t, 0.0) for t in post.topics)
            a_views = s.author_views.get(post.author_id, 0)
            a_eng = s.author_engagement.get(post.author_id, 0.0)
            X[i] = (
                math.exp(-age / self.tau),
                1.0 if post.author_id in user.follows else 0.0,
                math.copysign(math.log1p(abs(aff)), aff),
                topic_dot / (pnorm * math.sqrt(len(post.topics))) if post.topics else 0.0,
                (st.engagement + PRIOR_RATE * PRIOR_VIEWS) / (st.views + PRIOR_VIEWS),
                math.log1p(st.velocity(now)),
                math.log1p(st.engagement),
                (a_eng + PRIOR_RATE * PRIOR_VIEWS) / (a_views + PRIOR_VIEWS),
                (st.hides + 0.01 * PRIOR_VIEWS) / (st.views + PRIOR_VIEWS),
            )
        return X
