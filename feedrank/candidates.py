"""Stage 1: candidate generation.

Pulls a few hundred posts from cheap, independent sources so the (more
expensive) ranker only scores a small pool:
  - following : recent posts from authors the user follows
  - interests : recent posts in the user's top topics
  - trending  : posts with the highest decayed engagement velocity
  - explore   : a small random sample of fresh posts (fights filter bubbles,
                and gives new authors a chance to collect signal)
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .models import Post
from .store import Store


@dataclass
class CandidateConfig:
    max_age_h: float = 72.0
    per_source: int = 120
    explore: int = 20
    top_topics: int = 3


class CandidateGenerator:
    def __init__(self, store: Store, config: CandidateConfig | None = None, seed: int = 0) -> None:
        self.store = store
        self.config = config or CandidateConfig()
        self.rng = random.Random(seed)
        self._trend_key: tuple[int, int] | None = None
        self._trend: list[str] = []

    def generate(self, user_id: str, now: float) -> list[Post]:
        store, cfg = self.store, self.config
        user = store.users[user_id]
        seen = store.seen.get(user_id, set())
        hidden = store.hidden_authors.get(user_id, set())
        out: dict[str, Post] = {}

        def add(pid: str) -> bool:
            if pid in out or pid in seen:
                return False
            post = store.posts[pid]
            if post.author_id == user_id or post.author_id in hidden:
                return False
            if not 0.0 <= now - post.created_at <= cfg.max_age_h:
                return False
            out[pid] = post
            return True

        # following: newest first across all followed authors
        followed: list[str] = []
        for a in sorted(user.follows):
            followed.extend(store.posts_by_author.get(a, [])[-cfg.per_source:])
        followed.sort(key=lambda p: store.posts[p].created_at, reverse=True)
        _take(followed, add, cfg.per_source)

        # interests
        profile = store.topic_profile(user_id)
        top = sorted(profile, key=profile.get, reverse=True)[: cfg.top_topics]
        for t in top:
            ids = store.posts_by_topic.get(t, [])
            _take(reversed(ids[-cfg.per_source * 2:]), add, cfg.per_source // max(len(top), 1))

        # trending
        _take(self.trending(now), add, cfg.per_source // 2)

        # explore
        recent = store.recent_posts(now, cfg.max_age_h)
        if recent:
            sample = self.rng.sample(recent, min(len(recent), cfg.explore * 3))
            _take(sample, add, cfg.explore)

        return list(out.values())

    def trending(self, now: float) -> list[str]:
        """Post ids sorted by velocity; cached per 15-minute bucket."""
        key = (int(now * 4), len(self.store.posts))
        if key != self._trend_key:
            recent = self.store.recent_posts(now, self.config.max_age_h)
            stats = self.store.post_stats
            scored = [(stats[p].velocity(now), p) for p in recent]
            scored = [s for s in scored if s[0] > 0]
            scored.sort(reverse=True)
            self._trend = [p for _, p in scored]
            self._trend_key = key
        return self._trend


def _take(ids, add, budget: int) -> None:
    taken = 0
    for pid in ids:
        if taken >= budget:
            return
        if add(pid):
            taken += 1
