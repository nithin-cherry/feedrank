"""CLI.

  python -m feedrank demo                 simulate, train, evaluate, show a sample feed
  python -m feedrank train --out model.json
  python -m feedrank serve [--port 8000] [--model model.json]
"""
from __future__ import annotations

import argparse
import time

from .engine import FeedEngine
from .pipeline import compare_policies, simulate_and_train, stats
from .ranker import TASKS, ValueModel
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
    rates = ", ".join(f"{t_} {r.log.Y[t_].mean():.1%}" for t_ in TASKS)
    print(f"Simulated {len(r.world.store.posts)} posts, {len(r.log.ts)} impressions "
          f"({rates}) in {time.perf_counter() - t:.1f}s\n")

    print("Holdout AUC per prediction head (last 20% of impressions, time split)")
    for name, v in r.head_auc.items():
        print(f"  P({name}){'':<{9 - len(name)}} {v:.3f}")

    print("\nHoldout AUC on 'engaged' (like, comment or share)")
    for name, v in r.holdout_auc.items():
        print(f"  {name:<14} {v:.3f}")

    print(f"\nValue weights: {r.model.weights}")
    print(f"\nCounterfactual feed quality, top {a.k} (scored with the simulator's true probabilities)")
    print(f"  {'policy':<26} {'value':>7} {'engage':>7} {'hides':>6} {'NDCG':>6} {'authors':>8} {'topics':>7}")
    for p in compare_policies(r, k=a.k):
        print(f"  {p.name:<26} {p.value:>7.3f} {p.engagements:>7.3f} {p.hides:>6.3f} {p.ndcg:>6.3f} "
              f"{p.author_diversity:>8.1f} {p.topic_diversity:>7.1f}")

    engine = FeedEngine(r.world.store, r.model)
    uid = "u1"
    user = r.world.store.users[uid]
    print(f"\nSample feed for {uid} (declared interests: {', '.join(user.interests)})")
    for i, item in enumerate(engine.get_feed(uid, k=8), 1):
        p = item.post
        print(f"  {i}. {p.id:<6} by {p.author_id:<5} [{', '.join(p.topics)}] "
              f"value={item.score:.3f}  - {'; '.join(item.reasons) or '-'}")


def cmd_train(a) -> None:
    r = simulate_and_train(_config(a))
    r.model.save(a.out)
    aucs = ", ".join(f"{t}={v:.3f}" for t, v in r.head_auc.items())
    print(f"saved model to {a.out} (holdout AUC {aucs})")


def cmd_serve(a) -> None:
    from .server import serve

    r = simulate_and_train(_config(a))
    model = ValueModel.load(a.model) if a.model else r.model
    st = stats(r, compare_policies(r))
    serve(FeedEngine(r.world.store, model), a.host, a.port, st)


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
