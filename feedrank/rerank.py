"""Stage 3: re-ranking for feed quality beyond per-item score.

Greedy MMR-style selection: at each slot pick the item maximizing
    normalized_score - lambda * max_topic_similarity(item, already_picked)
subject to a per-author cap, so one prolific author or one topic can't
take over the top of the feed.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

from .models import Post


def jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def diversify(
    ranked: list[tuple[Post, float, Any]],
    k: int,
    diversity_lambda: float = 0.3,
    max_per_author: int = 2,
    window: int = 200,
) -> list[tuple[Post, float, Any]]:
    """`ranked` is (post, score, payload) sorted by score desc. Returns up to k items."""
    pool = list(ranked[:window])
    if not pool or k <= 0:
        return []
    top = max(s for _, s, _ in pool)
    low = min(s for _, s, _ in pool)
    span = (top - low) or 1.0
    picked: list[tuple[Post, float, Any]] = []
    per_author: Counter[str] = Counter()

    while pool and len(picked) < k:
        best_i, best_val = -1, float("-inf")
        for i, (post, score, _) in enumerate(pool):
            if per_author[post.author_id] >= max_per_author:
                continue
            sim = max((jaccard(post.topics, p.topics) for p, _, _ in picked), default=0.0)
            val = (score - low) / span - diversity_lambda * sim
            if val > best_val:
                best_i, best_val = i, val
        if best_i < 0:
            break  # only capped authors remain; return a shorter feed rather than violate the cap
        item = pool.pop(best_i)
        picked.append(item)
        per_author[item[0].author_id] += 1
    return picked
