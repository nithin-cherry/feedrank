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
    expected_engagements: float  # mean over users of sum(true p) in top k
    ndcg: float
    author_diversity: float      # mean distinct authors in top k
    topic_diversity: float       # mean distinct topics in top k


def evaluate_policies(world: World, policies: dict[str, Policy], n_users: int = 100,
                      k: int = 10, seed: int = 123) -> list[PolicyResult]:
    from .candidates import CandidateGenerator

    store = world.store
    now = store.clock
    rng = np.random.default_rng(seed)
    users = list(rng.choice(sorted(store.users), size=min(n_users, len(store.users)), replace=False))
    gen = CandidateGenerator(store, seed=seed)
    fx = FeatureExtractor(store)
    acc = {name: [[], [], [], []] for name in policies}
    for uid in users:
        posts = gen.generate(uid, now)
        if len(posts) < k:
            continue
        X = fx.extract(uid, posts, now)
        gains = np.array([world.true_prob(uid, p, now) for p in posts])
        for name, policy in policies.items():
            top = policy(posts, X)[:k]
            g = gains[top]
            acc[name][0].append(g.sum())
            acc[name][1].append(ndcg_at_k(g, gains, k))
            acc[name][2].append(len({posts[i].author_id for i in top}))
            acc[name][3].append(len({t for i in top for t in posts[i].topics}))
    return [PolicyResult(name, *(float(np.mean(v)) for v in vals)) for name, vals in acc.items()]
