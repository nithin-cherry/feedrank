"""Core data types. Time is measured in hours (float) everywhere."""
from __future__ import annotations

from dataclasses import dataclass, field

# How much each engagement type counts toward affinity and popularity signals.
ENGAGEMENT_WEIGHTS: dict[str, float] = {"like": 1.0, "comment": 2.0, "share": 3.0}
INTERACTION_KINDS = frozenset({"view", "hide", *ENGAGEMENT_WEIGHTS})


@dataclass(frozen=True)
class Post:
    id: str
    author_id: str
    topics: tuple[str, ...]
    created_at: float
    text: str = ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "author_id": self.author_id,
            "topics": list(self.topics),
            "created_at": round(self.created_at, 3),
            "text": self.text,
        }


@dataclass
class User:
    id: str
    follows: set[str] = field(default_factory=set)
    # Declared (onboarding) interests: topic -> weight.
    interests: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Interaction:
    user_id: str
    post_id: str
    kind: str
    ts: float

    def __post_init__(self) -> None:
        if self.kind not in INTERACTION_KINDS:
            raise ValueError(f"unknown interaction kind {self.kind!r}; expected one of {sorted(INTERACTION_KINDS)}")


@dataclass
class FeedItem:
    post: Post
    score: float
    reasons: list[str]
    # P(action) per task, when the ranker is a multi-task model.
    predictions: dict[str, float] | None = None
    # (feature, contribution to score), largest magnitude first.
    breakdown: list[tuple[str, float]] | None = None

    def to_dict(self) -> dict:
        d = {"post": self.post.to_dict(), "score": round(self.score, 5), "reasons": self.reasons}
        if self.predictions is not None:
            d["predictions"] = {k: round(v, 5) for k, v in self.predictions.items()}
        if self.breakdown is not None:
            d["breakdown"] = [[name, round(v, 5)] for name, v in self.breakdown]
        return d
