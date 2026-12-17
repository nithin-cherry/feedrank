"""In-memory store: posts, users, and the running aggregates the ranker reads.

Aggregates are updated incrementally on every interaction, so feature
extraction at serve time is a cheap lookup rather than a log scan.
"""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict

from .models import ENGAGEMENT_WEIGHTS, Interaction, Post, User

VELOCITY_HALF_LIFE_H = 6.0
_DECAY = math.log(2) / VELOCITY_HALF_LIFE_H


class PostStats:
    __slots__ = ("views", "engagement", "hides", "events")

    def __init__(self) -> None:
        self.views = 0
        self.engagement = 0.0  # weighted sum of like/comment/share
        self.hides = 0
        self.events: list[tuple[float, float]] = []  # (ts, weight)

    def velocity(self, now: float) -> float:
        """Exponentially time-decayed engagement as of `now`."""
        return sum(w * math.exp(-_DECAY * (now - ts)) for ts, w in self.events if ts <= now)


class Store:
    def __init__(self) -> None:
        self.users: dict[str, User] = {}
        self.posts: dict[str, Post] = {}
        self.post_stats: dict[str, PostStats] = {}
        self.posts_by_author: dict[str, list[str]] = defaultdict(list)
        self.posts_by_topic: dict[str, list[str]] = defaultdict(list)
        self._times: list[float] = []  # sorted creation times, parallel to _timeline
        self._timeline: list[str] = []
        self.user_author: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.user_topic: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.author_views: dict[str, int] = defaultdict(int)
        self.author_engagement: dict[str, float] = defaultdict(float)
        self.seen: dict[str, set[str]] = defaultdict(set)
        self.hidden_authors: dict[str, set[str]] = defaultdict(set)
        self.clock = 0.0  # latest timestamp observed

    # -- writes -----------------------------------------------------------
    def add_user(self, user: User) -> None:
        self.users[user.id] = user

    def add_post(self, post: Post) -> None:
        if post.id in self.posts:
            raise ValueError(f"duplicate post id {post.id!r}")
        if post.author_id not in self.users:
            raise KeyError(f"unknown author {post.author_id!r}")
        self.posts[post.id] = post
        self.post_stats[post.id] = PostStats()
        self.posts_by_author[post.author_id].append(post.id)
        for t in post.topics:
            self.posts_by_topic[t].append(post.id)
        i = bisect_right(self._times, post.created_at)
        self._times.insert(i, post.created_at)
        self._timeline.insert(i, post.id)
        self.clock = max(self.clock, post.created_at)

    def record(self, it: Interaction) -> None:
        if it.user_id not in self.users:
            raise KeyError(f"unknown user {it.user_id!r}")
        post = self.posts.get(it.post_id)
        if post is None:
            raise KeyError(f"unknown post {it.post_id!r}")
        stats = self.post_stats[post.id]
        author = post.author_id
        if it.kind == "view":
            stats.views += 1
            self.author_views[author] += 1
            self.seen[it.user_id].add(post.id)
        elif it.kind == "hide":
            stats.hides += 1
            self.seen[it.user_id].add(post.id)
            self.hidden_authors[it.user_id].add(author)
            self.user_author[it.user_id][author] -= 2.0
        else:
            w = ENGAGEMENT_WEIGHTS[it.kind]
            stats.engagement += w
            stats.events.append((it.ts, w))
            self.author_engagement[author] += w
            self.user_author[it.user_id][author] += w
            for t in post.topics:
                self.user_topic[it.user_id][t] += w / len(post.topics)
        self.clock = max(self.clock, it.ts)

    # -- reads ------------------------------------------------------------
    def recent_posts(self, now: float, max_age_h: float) -> list[str]:
        i = bisect_left(self._times, now - max_age_h)
        j = bisect_right(self._times, now)
        return self._timeline[i:j]

    def topic_profile(self, user_id: str) -> dict[str, float]:
        """Blend declared interests with learned ones; learned wins as evidence grows."""
        user = self.users[user_id]
        declared = _normalize(user.interests)
        learned_raw = self.user_topic.get(user_id, {})
        learned = _normalize(learned_raw)
        n = sum(learned_raw.values())
        mix = n / (n + 10.0)
        topics = sorted(set(declared) | set(learned))
        return {t: (1 - mix) * declared.get(t, 0.0) + mix * learned.get(t, 0.0) for t in topics}


def _normalize(d: dict[str, float]) -> dict[str, float]:
    total = sum(v for v in d.values() if v > 0)
    if total <= 0:
        return {}
    return {k: v / total for k, v in d.items() if v > 0}
