"""Glue: simulate history, train, evaluate. Used by the CLI, server and tests."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from .evaluate import PolicyResult, auc, diversified_policy, evaluate_policies, score_policy, time_split
from .features import FEATURE_NAMES
from .ranker import TASKS, ColumnRanker, HeuristicRanker, RandomRanker, ValueModel
from .simulate import TrainingLog, World, WorldConfig


@dataclass
class TrainResult:
    world: World
    log: TrainingLog
    model: ValueModel
    head_auc: dict[str, float]      # holdout AUC of each P(action) head on its own label
    holdout_auc: dict[str, float]   # holdout AUC on "engaged" label: learned value vs baselines


def simulate_and_train(config: WorldConfig | None = None) -> TrainResult:
    world = World(config)
    log = world.run()
    train, test = time_split(log)
    model = ValueModel().fit(log.X[train], {t: log.Y[t][train] for t in TASKS})
    head_auc = {t: auc(log.Y[t][test], model.heads[t].score(log.X[test])) for t in TASKS}
    rankers = {
        "learned": model,
        "heuristic": HeuristicRanker(),
        "popularity": ColumnRanker("popularity", "popularity"),
        "chronological": ColumnRanker("chronological", "recency"),
    }
    y = log.y[test]
    holdout = {name: auc(y, r.score(log.X[test])) for name, r in rankers.items()}
    return TrainResult(world, log, model, head_auc, holdout)


def compare_policies(result: TrainResult, k: int = 10, n_users: int = 100) -> list[PolicyResult]:
    engagement_only = ValueModel(result.model.heads, {"hide": 0.0})
    policies = {
        "random": score_policy(RandomRanker(1)),
        "chronological": score_policy(ColumnRanker("chronological", "recency")),
        "popularity": score_policy(ColumnRanker("popularity", "popularity")),
        "heuristic": score_policy(HeuristicRanker()),
        "learned, no hide penalty": score_policy(engagement_only),
        "learned value model": score_policy(result.model),
        "learned value + diversity": diversified_policy(result.model, k),
    }
    return evaluate_policies(result.world, policies, n_users=n_users, k=k)


def stats(result: TrainResult, policies: list[PolicyResult]) -> dict:
    """Everything the Model Stats page shows, as plain JSON-able data."""
    log = result.log
    return {
        "data": {
            "users": len(result.world.store.users),
            "posts": len(result.world.store.posts),
            "impressions": int(len(log.ts)),
            "hours": result.world.cfg.hours,
            "positive_rate": {t: float(log.Y[t].mean()) for t in TASKS},
        },
        "head_auc": result.head_auc,
        "holdout_auc": result.holdout_auc,
        "feature_weights": {t: {f: float(w) for f, w in zip(FEATURE_NAMES, h.w)}
                            for t, h in result.model.heads.items()},
        "policies": [asdict(p) for p in policies],
    }
