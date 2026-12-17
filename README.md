# feedrank — a feed ranking engine

A small but complete social-feed ranker in Python (only dependency: `numpy`).
It follows the same staged design as production feeds:

```
candidates ──▶ features ──▶ P(like) P(comment) P(share) P(hide) ──▶ value ──▶ re-rank ──▶ explain
 following      recency       one logistic-regression head            Σ w·P     MMR topic   "You follow u8"
 interests      affinity      per action                              tunable   spread,     score breakdown
 trending       engagement                                            live      author cap  per feature
 explore        velocity ...
```

**Multi-task value model.** Each action gets its own prediction head, because
each has different drivers: people comment on friends' posts, share
high-quality posts, and hide posts far from their tastes. The heads are
combined as `value = Σ weight × P(action)`. The weights are a product decision
(how much is a share worth vs a like? how bad is a hide?), so they can be
changed live without retraining.

## Run

```powershell
pip install numpy
python -m feedrank demo                 # simulate, train, evaluate, print a sample feed
python -m feedrank train --out model.json
python -m feedrank serve --port 8000    # JSON API + demo page at http://127.0.0.1:8000/
python -m unittest discover -s tests -t .
```

The demo page has a classic news-feed layout:

- **Top Stories / Most Recent**: the ranked feed vs. plain reverse-chronological.
- **Ranking weights**: edit the value weights and the feed re-ranks immediately.
- **Score breakdown** on every story: each P(action), weight and value, plus
  which features pushed the score up or down.
- **Like / Comment / Share / Hide** update the user's affinities and re-rank.
- **Model Stats**: training data, per-head holdout AUC, the offline policy
  comparison below, and what each head learned.

API:

| Method | Path | Body / query |
|---|---|---|
| GET | `/` | demo web page |
| GET | `/health` | |
| GET | `/users?limit=20` | |
| GET | `/user?user_id=u1` | follows, interests, live topic profile |
| GET | `/feed?user_id=u1&k=20` | `diversify=0` turns re-ranking off; `mode=recent` for chronological. Items include `predictions` and `breakdown` |
| GET | `/model` | value weights, defaults, offline stats |
| POST | `/model/weights` | `{"like":1,"comment":2,"share":3,"hide":-10}` (any subset) |
| POST | `/interactions` | `{"user_id","post_id","kind"}` (`view`/`like`/`comment`/`share`/`hide`) |
| POST | `/posts` | `{"author_id","topics":[...],"text"}` |

## How it's evaluated

There's no real traffic, so `simulate.py` builds a synthetic network with a
**hidden ground truth** for every action (driven by user topic taste, author
quality, follows and freshness). Users are shown random candidates (uniform
exploration, so the logs are unbiased); features are logged *before* outcomes
are written, so there's no leakage. Models train on the first 80% of
impressions by time and are tested on the last 20%.

Sample `demo` output (150 users, 96 simulated hours, ~29k impressions).
Holdout AUC per head: like 0.726, comment 0.835, share 0.816, hide 0.701.

Top 10 for 100 users, scored with the simulator's true probabilities:

| policy | value | engagements | hides | NDCG@10 | distinct authors |
|---|---|---|---|---|---|
| random | -1.38 | 0.78 | 0.254 | 0.14 | 9.3 |
| chronological | -0.77 | 1.32 | 0.277 | 0.22 | 9.7 |
| popularity | 1.24 | 1.38 | 0.112 | 0.24 | 3.8 |
| heuristic | 5.48 | 3.61 | 0.067 | 0.66 | 4.1 |
| learned, no hide penalty | 7.39 | 4.70 | 0.048 | 0.86 | 6.0 |
| **learned value model** | **7.35** | **4.64** | **0.043** | **0.85** | 5.7 |
| learned value + diversity | 6.04 | 4.03 | 0.069 | 0.78 | 7.5 |

The learned value model gets about 6× the engagements of chronological with
about 6× fewer hides. In this simulation the hide penalty barely matters,
because posts likely to be hidden are already unlikely to be liked. Diversity
trades some value for more distinct authors and topics. Runs are deterministic
for a given `--seed`.

## Layout

| File | Role |
|---|---|
| `feedrank/models.py` | `Post`, `User`, `Interaction`, `FeedItem` |
| `feedrank/store.py` | in-memory store with incrementally updated aggregates |
| `feedrank/candidates.py` | candidate sources + dedupe/filter (seen, hidden, own, too old) |
| `feedrank/features.py` | 9 features, Bayesian-smoothed rates |
| `feedrank/ranker.py` | multi-task value model, logistic heads, heuristic and baseline rankers |
| `feedrank/rerank.py` | MMR diversity + author cap |
| `feedrank/engine.py` | full pipeline, explanations and score breakdowns |
| `feedrank/simulate.py` | synthetic world with per-action ground truth |
| `feedrank/evaluate.py` | AUC, NDCG, counterfactual policy comparison |
| `feedrank/pipeline.py` | simulate → train → evaluate → stats |
| `feedrank/server.py` | stdlib HTTP API |
| `feedrank/web/index.html` | demo page (plain HTML, CSS and JavaScript) |

## Next steps

- Swap logistic regression for gradient-boosted trees or a two-tower model.
- Persist the store (SQLite/Redis) and batch-recompute aggregates.
- Online A/B harness: replay logged sessions with inverse-propensity weighting.
