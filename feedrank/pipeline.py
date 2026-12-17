"""Glue: simulate history, train, evaluate. Used by the CLI and tests."""
from __future__ import annotations

from dataclasses import dataclass

from .evaluate import PolicyResult, auc, diversified_policy, evaluate_policies, score_policy, time_split
from .ranker import ColumnRanker, HeuristicRanker, LogisticRanker, RandomRanker
from .simulate import TrainingLog, World, WorldConfig


@dataclass
class TrainResult:
    world: World
    log: TrainingLog
    model: LogisticRanker
    holdout_auc: dict[str, float]


def simulate_and_train(config: WorldConfig | None = None) -> TrainResult:
    world = World(config)
    log = world.run()
    train, test = time_split(log)
    model = LogisticRanker().fit(log.X[train], log.y[train])
    rankers = {
        "learned": model,
        "heuristic": HeuristicRanker(),
        "popularity": ColumnRanker("popularity", "popularity"),
        "chronological": ColumnRanker("chronological", "recency"),
    }
    aucs = {name: auc(log.y[test], r.score(log.X[test])) for name, r in rankers.items()}
    return TrainResult(world, log, model, aucs)


def compare_policies(result: TrainResult, k: int = 10, n_users: int = 100) -> list[PolicyResult]:
    policies = {
        "random": score_policy(RandomRanker(1)),
        "chronological": score_policy(ColumnRanker("chronological", "recency")),
        "popularity": score_policy(ColumnRanker("popularity", "popularity")),
        "heuristic": score_policy(HeuristicRanker()),
        "learned": score_policy(result.model),
        "learned+diversity": diversified_policy(result.model, k),
    }
    return evaluate_policies(result.world, policies, n_users=n_users, k=k)
