"""CLI.

  python -m feedrank demo                 simulate, train, evaluate, show a sample feed
  python -m feedrank train --out model.json
  python -m feedrank serve [--port 8000] [--model model.json]
"""
from __future__ import annotations

import argparse
import time

from .engine import FeedEngine
from .pipeline import compare_policies, simulate_and_train
from .ranker import LogisticRanker
from .simulate import WorldConfig


def _world_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--users", type=int, default=150)
    p.add_argument("--hours", type=int, default=96)
    p.add_argument("--seed", type=int, default=7)


def _config(a) -> WorldConfig:
    return WorldConfig(n_users=a.users, hours=a.hours, seed=a.seed)


def cmd_demo(a) -> None:
    t = time.perf_counter()
    r = simulate_and_train(_config(a))
    print(f"Simulated {len(r.world.store.posts)} posts, {len(r.log.y)} impressions "
          f"({r.log.y.mean():.1%} engaged) in {time.perf_counter() - t:.1f}s\n")

    print("Holdout AUC (last 20% of impressions, time split)")
    for name, v in r.holdout_auc.items():
        print(f"  {name:<14} {v:.3f}")

    print("\nLearned weights (standardized features)")
    for name, w in sorted(r.model.weights().items(), key=lambda kv: -abs(kv[1])):
        print(f"  {name:<16} {w:+.3f}")

    print(f"\nCounterfactual feed quality, top {a.k} (scored with the simulator's true engagement probabilities)")
    print(f"  {'policy':<18} {'E[engagements]':>15} {'NDCG':>7} {'authors':>8} {'topics':>7}")
    for p in compare_policies(r, k=a.k):
        print(f"  {p.name:<18} {p.expected_engagements:>15.3f} {p.ndcg:>7.3f} "
              f"{p.author_diversity:>8.1f} {p.topic_diversity:>7.1f}")

    engine = FeedEngine(r.world.store, r.model)
    uid = "u1"
    user = r.world.store.users[uid]
    print(f"\nSample feed for {uid} (declared interests: {', '.join(user.interests)})")
    for i, item in enumerate(engine.get_feed(uid, k=8), 1):
        p = item.post
        print(f"  {i}. {p.id:<6} by {p.author_id:<5} [{', '.join(p.topics)}] "
              f"score={item.score:.3f}  - {'; '.join(item.reasons) or '-'}")


def cmd_train(a) -> None:
    r = simulate_and_train(_config(a))
    r.model.save(a.out)
    print(f"saved model to {a.out} (holdout AUC {r.holdout_auc['learned']:.3f})")


def cmd_serve(a) -> None:
    from .server import serve

    r = simulate_and_train(_config(a))
    model = LogisticRanker.load(a.model) if a.model else r.model
    serve(FeedEngine(r.world.store, model), a.host, a.port)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="feedrank", description="Feed ranking engine")
    sub = ap.add_subparsers(dest="cmd")
    d = sub.add_parser("demo")
    _world_args(d)
    d.add_argument("--k", type=int, default=10)
    t = sub.add_parser("train")
    _world_args(t)
    t.add_argument("--out", default="model.json")
    s = sub.add_parser("serve")
    _world_args(s)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--model", help="load a saved model instead of the freshly trained one")
    a = ap.parse_args(argv)
    if a.cmd is None:
        a = ap.parse_args(["demo", *(argv or [])])
    {"demo": cmd_demo, "train": cmd_train, "serve": cmd_serve}[a.cmd](a)


if __name__ == "__main__":
    main()
