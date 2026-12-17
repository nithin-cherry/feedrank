"""Synthetic social network with a hidden ground-truth engagement model.

Each user has a latent topic taste; each author a latent quality. The true
P(engage) is a function of those (unknown to the ranker). The simulation
runs hour by hour: new posts appear, active users are served a few random
candidates (uniform exploration => unbiased training logs), features are
logged *before* the outcome is recorded (no leakage), then the outcome is
written to the store.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .candidates import CandidateGenerator
from .features import FeatureExtractor
from .models import Interaction, Post, User
from .ranker import TASKS
from .store import Store

TOPICS = ("ai", "sports", "music", "cooking", "travel", "finance",
          "gaming", "science", "fashion", "politics", "movies", "fitness")


@dataclass
class WorldConfig:
    n_users: int = 150
    hours: int = 96
    posts_per_hour: float = 12.0
    active_prob: float = 0.25
    impressions_per_session: int = 8
    follows_per_user: int = 10
    seed: int = 7


def _sig(z: float) -> float:
    return float(1.0 / (1.0 + np.exp(-z)))


@dataclass
class TrainingLog:
    X: np.ndarray
    Y: dict[str, np.ndarray]  # task -> 0/1 labels, one per impression
    ts: np.ndarray
    user_ids: list[str]

    @property
    def y(self) -> np.ndarray:
        """1 if the impression got any positive engagement (like, comment or share)."""
        return np.maximum.reduce([self.Y["like"], self.Y["comment"], self.Y["share"]])


class World:
    def __init__(self, config: WorldConfig | None = None) -> None:
        self.cfg = config or WorldConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.store = Store()
        self.taste: dict[str, np.ndarray] = {}
        self.quality: dict[str, float] = {}
        self.activity: np.ndarray
        self._post_seq = 0
        self._build_users()

    # -- ground truth -----------------------------------------------------
    def true_probs(self, user_id: str, post: Post, now: float) -> dict[str, float]:
        """Hidden ground truth P(action) for each task.

        Each action has its own drivers, so a single engagement model can't
        capture them all: people comment on friends' posts, share
        high-quality posts, and hide posts far from their tastes.
        """
        taste = self.taste[user_id]
        match = sum(taste[TOPICS.index(t)] for t in post.topics) / len(post.topics)
        follows = float(post.author_id in self.store.users[user_id].follows)
        q = self.quality[post.author_id]
        age = max(now - post.created_at, 0.0)
        base = -3.4 + 5.0 * match + 1.0 * q + 0.8 * follows - 0.03 * age
        return {
            "like": _sig(base),
            "comment": _sig(base - 1.8 + 1.4 * follows),
            "share": _sig(base - 2.4 + 0.9 * q),
            "hide": _sig(-3.0 - 9.0 * match - 0.6 * q),
        }

    def true_prob(self, user_id: str, post: Post, now: float) -> float:
        """P(like): kept for callers that want a single engagement probability."""
        return self.true_probs(user_id, post, now)["like"]

    # -- setup ------------------------------------------------------------
    def _build_users(self) -> None:
        cfg, rng = self.cfg, self.rng
        ids = [f"u{i}" for i in range(cfg.n_users)]
        T = rng.dirichlet(np.full(len(TOPICS), 0.3), size=cfg.n_users)
        for uid, t in zip(ids, T):
            self.taste[uid] = t
            self.quality[uid] = float(rng.normal(0, 1))
            noisy = t + rng.dirichlet(np.ones(len(TOPICS))) * 0.3
            top = np.argsort(-noisy)[:3]
            interests = {TOPICS[j]: float(noisy[j]) for j in top}
            self.store.add_user(User(uid, interests=interests))
        sim = T @ T.T
        for i, uid in enumerate(ids):
            p = sim[i] + 0.05
            p[i] = 0
            p /= p.sum()
            n = min(cfg.follows_per_user, cfg.n_users - 1)
            follows = rng.choice(cfg.n_users, size=n, replace=False, p=p)
            self.store.users[uid].follows = {ids[j] for j in follows}
        act = rng.lognormal(0, 1, size=cfg.n_users)
        self.activity = act / act.sum()
        self._ids = ids

    def new_post(self, at: float) -> Post:
        rng = self.rng
        author = self._ids[rng.choice(len(self._ids), p=self.activity)]
        taste = self.taste[author]
        n_topics = 2 if rng.random() < 0.4 else 1
        idx = rng.choice(len(TOPICS), size=n_topics, replace=False, p=taste)
        topics = tuple(TOPICS[j] for j in idx)
        self._post_seq += 1
        post = Post(f"p{self._post_seq}", author, topics, at, text=f"A post about {' & '.join(topics)}")
        self.store.add_post(post)
        return post

    # -- simulation -------------------------------------------------------
    def run(self) -> TrainingLog:
        cfg, rng, store = self.cfg, self.rng, self.store
        gen = CandidateGenerator(store, seed=cfg.seed)
        fx = FeatureExtractor(store)
        rows, times, users = [], [], []
        labels: dict[str, list[float]] = {t: [] for t in TASKS}
        for h in range(1, cfg.hours + 1):
            now = float(h)
            for _ in range(rng.poisson(cfg.posts_per_hour)):
                self.new_post(now - rng.random())
            for uid in self._ids:
                if rng.random() >= cfg.active_prob:
                    continue
                cands = gen.generate(uid, now)
                if not cands:
                    continue
                n = min(cfg.impressions_per_session, len(cands))
                shown = [cands[j] for j in rng.choice(len(cands), size=n, replace=False)]
                X = fx.extract(uid, shown, now)  # log features BEFORE outcomes
                for post, x in zip(shown, X):
                    probs = self.true_probs(uid, post, now)
                    out = {t: bool(rng.random() < probs[t]) for t in TASKS}
                    if out["like"] or out["comment"] or out["share"]:
                        out["hide"] = False  # you don't hide a post you just engaged with
                    store.record(Interaction(uid, post.id, "view", now))
                    for t in TASKS:
                        if out[t]:
                            store.record(Interaction(uid, post.id, t, now))
                        labels[t].append(1.0 if out[t] else 0.0)
                    rows.append(x)
                    times.append(now)
                    users.append(uid)
        Y = {t: np.array(v) for t, v in labels.items()}
        return TrainingLog(np.array(rows), Y, np.array(times), users)
