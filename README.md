# feedrank — a feed ranking engine

A small but complete social-feed ranker in Python (only dependency: `numpy`).
It follows the same staged design as production feeds:

```
candidates ──▶ features ──▶ score (learned model) ──▶ re-rank (diversity) ──▶ explain
 following       recency       logistic regression     MMR topic spread        "You follow u8"
 interests       affinity      (or heuristic for       per-author cap          "Matches your
 trending        engagement     cold start)                                      interest in ai"
 explore         velocity ...
```

## Run

```powershell
pip install numpy
python -m feedrank demo                 # simulate, train, evaluate, print a sample feed
python -m feedrank train --out model.json
python -m feedrank serve --port 8000    # JSON API + demo page at http://127.0.0.1:8000/
python -m unittest discover -s tests -t .
```

API:

| Method | Path | Body / query |
|---|---|---|
| GET | `/` | demo web page: pick a user, like/share/hide, watch the feed re-rank |
| GET | `/health` | |
| GET | `/user?user_id=u1` | follows, interests, live topic profile |
| GET | `/users?limit=20` | |
| GET | `/feed?user_id=u1&k=20` | `diversify=0` to turn re-ranking off |
| POST | `/interactions` | `{"user_id","post_id","kind"}` (`view`/`like`/`comment`/`share`/`hide`) |
| POST | `/posts` | `{"author_id","topics":[...],"text"}` |

## How it's evaluated

There's no real traffic, so `simulate.py` builds a synthetic network with a
**hidden ground-truth** engagement model (user topic taste × author quality ×
follow × freshness). Users are shown random candidates (uniform exploration →
unbiased logs); features are logged *before* outcomes are written, so there's
no leakage. The model trains on the first 80% of impressions by time.

Sample `demo` output (150 users, 96 simulated hours, ~29k impressions):

| policy | E[engagements] in top 10 | NDCG@10 | distinct authors |
|---|---|---|---|
| random | 0.58 | 0.17 | 9.3 |
| chronological | 1.35 | 0.42 | 9.3 |
| popularity | 0.73 | 0.21 | 5.6 |
| heuristic | 2.22 | 0.68 | 5.3 |
| **learned** | **2.70** | **0.85** | 6.2 |
| learned + diversity | 2.35 | 0.78 | 7.6 |

Holdout AUC: learned 0.739, heuristic 0.721. Runs are deterministic for a given
`--seed`. Diversity trades ~13% expected engagement for ~23% more distinct authors; tune with `FeedConfig.diversity_lambda`
and `max_per_author`.

## Layout

| File | Role |
|---|---|
| `feedrank/models.py` | `Post`, `User`, `Interaction`, `FeedItem` |
| `feedrank/store.py` | in-memory store with incrementally updated aggregates |
| `feedrank/candidates.py` | candidate sources + dedupe/filter (seen, hidden, own, too old) |
| `feedrank/features.py` | 9 features, Bayesian-smoothed rates |
| `feedrank/ranker.py` | logistic, heuristic, single-column and random rankers |
| `feedrank/rerank.py` | MMR diversity + author cap |
| `feedrank/engine.py` | full pipeline + explanations |
| `feedrank/simulate.py` | synthetic world with ground truth |
| `feedrank/evaluate.py` | AUC, NDCG, counterfactual policy comparison |
| `feedrank/server.py` | stdlib HTTP API |

## Next steps

- Swap logistic regression for gradient-boosted trees or a two-tower model.
- Multi-objective scoring (P(like), P(comment), P(hide)) with tunable weights.
- Persist the store (SQLite/Redis) and batch-recompute aggregates.
- Online A/B harness: replay logged sessions with inverse-propensity weighting.
