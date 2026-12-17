"""Offline evaluation.

Two views:
  * holdout AUC on the last slice of logged impressions (time split), and
  * counterfactual feed quality: for fresh users at the end of the sim, rank
    their candidates with each policy and measure, using the simulator's
    *true* engagement probabilities, the expected engagements in the top k
    and NDCG@k (gain = true probability).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .features import FeatureExtractor
from .models import Post
from .ranker import DEFAULT_VALUE_WEIGHTS, TASKS
from .rerank import diversify
from .simulate import TrainingLog, World

Policy = Callable[[list[Post], np.ndarray], list[int]]


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """Probability a random positive outranks a random negative (ties count half)."""
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    allv = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(allv))
    i = 0
    while i < len(allv):  # average ranks over ties
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(allv))
    r[order] = ranks
    pos_rank_sum = r[: len(pos)].sum()
    return float((pos_rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def ndcg_at_k(ranked_gains: np.ndarray, all_gains: np.ndarray, k: int) -> float:
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(np.asarray(ranked_gains)[:k] * disc[: min(k, len(ranked_gains))]))
    ideal = np.sort(np.asarray(all_gains))[::-1][:k]
    idcg = float(np.sum(ideal * disc[: len(ideal)]))
    return dcg / idcg if idcg > 0 else 0.0


def time_split(log: TrainingLog, holdout_frac: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    cutoff = np.quantile(log.ts, 1 - holdout_frac)
    return log.ts < cutoff, log.ts >= cutoff


def score_policy(ranker) -> Policy:
    def policy(posts: list[Post], X: np.ndarray) -> list[int]:
        return list(np.argsort(-ranker.score(X), kind="stable"))
    return policy


def diversified_policy(ranker, k: int, diversity_lambda: float = 0.3, max_per_author: int = 2) -> Policy:
    def policy(posts: list[Post], X: np.ndarray) -> list[int]:
        s = ranker.score(X)
        ranked = [(posts[i], float(s[i]), int(i)) for i in np.argsort(-s, kind="stable")]
        return [i for _, _, i in diversify(ranked, k, diversity_lambda, max_per_author)]
    return policy


@dataclass
class PolicyResult:
    name: str
    value: float          # mean over users of sum(true value) in top k (default weights, hide penalty included)
    engagements: float    # mean expected likes + comments + shares in top k
    hides: float          # mean expected hides in top k
    ndcg: float           # NDCG@k with gain = true P(like) + P(comment) + P(share)
    author_diversity: float
    topic_diversity: float


def evaluate_policies(world: World, policies: dict[str, Policy], n_users: int = 100,
                      k: int = 10, seed: int = 123) -> list[PolicyResult]:
    from .candidates import CandidateGenerator

    store = world.store
    now = store.clock
    rng = np.random.default_rng(seed)
    users = list(rng.choice(sorted(store.users), size=min(n_users, len(store.users)), replace=False))
    gen = CandidateGenerator(store, seed=seed)
    fx = FeatureExtractor(store)
    acc: dict[str, list[list[float]]] = {name: [[] for _ in range(6)] for name in policies}
    for uid in users:
        posts = gen.generate(uid, now)
        if len(posts) < k:
            continue
        X = fx.extract(uid, posts, now)
        truth = [world.true_probs(uid, p, now) for p in posts]
        value = np.array([sum(DEFAULT_VALUE_WEIGHTS[t] * d[t] for t in TASKS) for d in truth])
        eng = np.array([d["like"] + d["comment"] + d["share"] for d in truth])
        hide = np.array([d["hide"] for d in truth])
        for name, policy in policies.items():
            top = policy(posts, X)[:k]
            a = acc[name]
            a[0].append(value[top].sum())
            a[1].append(eng[top].sum())
            a[2].append(hide[top].sum())
            a[3].append(ndcg_at_k(eng[top], eng, k))
            a[4].append(len({posts[i].author_id for i in top}))
            a[5].append(len({t for i in top for t in posts[i].topics}))
    return [PolicyResult(name, *(float(np.mean(v)) for v in vals)) for name, vals in acc.items()]
