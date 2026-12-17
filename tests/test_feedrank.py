import json
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

from feedrank import FeedEngine, HeuristicRanker, Interaction, LogisticRanker, Post, Store, User
from feedrank.ranker import TASKS, ValueModel
from feedrank.evaluate import auc, ndcg_at_k
from feedrank.features import FEATURE_NAMES, IDX, FeatureExtractor
from feedrank.pipeline import compare_policies, simulate_and_train
from feedrank.rerank import diversify
from feedrank.server import Clock, make_handler
from feedrank.simulate import WorldConfig


def small_store() -> Store:
    s = Store()
    s.add_user(User("alice", follows={"bob"}, interests={"ai": 1.0}))
    s.add_user(User("bob"))
    s.add_user(User("carol"))
    s.add_post(Post("p1", "bob", ("ai",), 1.0))
    s.add_post(Post("p2", "carol", ("cooking",), 2.0))
    s.add_post(Post("p3", "carol", ("ai", "science"), 3.0))
    return s


class StoreTests(unittest.TestCase):
    def test_record_updates_aggregates(self):
        s = small_store()
        s.record(Interaction("alice", "p3", "view", 4.0))
        s.record(Interaction("alice", "p3", "share", 4.0))
        self.assertIn("p3", s.seen["alice"])
        self.assertEqual(s.post_stats["p3"].views, 1)
        self.assertEqual(s.post_stats["p3"].engagement, 3.0)
        self.assertEqual(s.user_author["alice"]["carol"], 3.0)
        self.assertAlmostEqual(s.user_topic["alice"]["ai"], 1.5)

    def test_hide_marks_author(self):
        s = small_store()
        s.record(Interaction("alice", "p2", "hide", 4.0))
        self.assertIn("carol", s.hidden_authors["alice"])

    def test_rejects_bad_input(self):
        s = small_store()
        with self.assertRaises(ValueError):
            Interaction("alice", "p1", "dislike", 1.0)
        with self.assertRaises(KeyError):
            s.record(Interaction("alice", "nope", "view", 1.0))
        with self.assertRaises(ValueError):
            s.add_post(Post("p1", "bob", ("ai",), 1.0))

    def test_recent_posts_window(self):
        s = small_store()
        self.assertEqual(s.recent_posts(3.0, 1.5), ["p2", "p3"])

    def test_velocity_decays(self):
        s = small_store()
        s.record(Interaction("alice", "p1", "like", 1.0))
        st = s.post_stats["p1"]
        self.assertAlmostEqual(st.velocity(1.0), 1.0)
        self.assertAlmostEqual(st.velocity(7.0), 0.5)  # 6h half-life


class FeatureTests(unittest.TestCase):
    def test_shape_and_values(self):
        s = small_store()
        posts = [s.posts["p1"], s.posts["p2"]]
        X = FeatureExtractor(s).extract("alice", posts, 3.0)
        self.assertEqual(X.shape, (2, len(FEATURE_NAMES)))
        self.assertEqual(X[0, IDX["followed"]], 1.0)
        self.assertEqual(X[1, IDX["followed"]], 0.0)
        self.assertGreater(X[0, IDX["topic_affinity"]], X[1, IDX["topic_affinity"]])
        self.assertLess(X[0, IDX["recency"]], X[1, IDX["recency"]])  # p1 is older


class RankerTests(unittest.TestCase):
    def test_logistic_learns_and_roundtrips(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(4000, len(FEATURE_NAMES)))
        y = (rng.random(4000) < 1 / (1 + np.exp(-(2 * X[:, 0] - X[:, 3])))).astype(float)
        m = LogisticRanker().fit(X, y)
        self.assertGreater(m.w[0], 0.5)
        self.assertLess(m.w[3], -0.3)
        self.assertGreater(auc(y, m.score(X)), 0.75)
        with tempfile.TemporaryDirectory() as d:
            m.save(Path(d) / "m.json")
            m2 = LogisticRanker.load(Path(d) / "m.json")
        np.testing.assert_allclose(m.score(X[:10]), m2.score(X[:10]))

    def test_value_model_weights_and_roundtrip(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(3000, len(FEATURE_NAMES)))
        Y = {t: (rng.random(3000) < 1 / (1 + np.exp(-(X[:, i] - 2)))).astype(float) for i, t in enumerate(TASKS)}
        m = ValueModel().fit(X, Y)
        preds = m.predict_all(X[:5])
        expected = sum(m.weights[t] * preds[t] for t in TASKS)
        np.testing.assert_allclose(m.score(X[:5]), expected)
        m.set_weights({"hide": 0})
        self.assertEqual(m.weights["hide"], 0.0)
        for bad in ({"dislike": 1}, {"like": float("nan")}, {"like": 1e6}):
            with self.assertRaises(ValueError):
                m.set_weights(bad)
        with tempfile.TemporaryDirectory() as d:
            m.save(Path(d) / "v.json")
            m2 = ValueModel.load(Path(d) / "v.json")
        np.testing.assert_allclose(m.score(X[:10]), m2.score(X[:10]))
        self.assertEqual(m2.weights["hide"], 0.0)

    def test_fit_rejects_single_class(self):
        with self.assertRaises(ValueError):
            LogisticRanker().fit(np.zeros((5, len(FEATURE_NAMES))), np.zeros(5))


class MetricTests(unittest.TestCase):
    def test_auc(self):
        self.assertEqual(auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.4])), 1.0)
        self.assertEqual(auc(np.array([1, 0]), np.array([0.5, 0.5])), 0.5)

    def test_ndcg(self):
        g = np.array([3.0, 2.0, 1.0])
        self.assertAlmostEqual(ndcg_at_k(g, g, 3), 1.0)
        self.assertLess(ndcg_at_k(g[::-1], g, 3), 1.0)


class RerankTests(unittest.TestCase):
    def test_author_cap_and_topic_spread(self):
        posts = [Post(f"a{i}", "spammer", ("ai",), 0) for i in range(5)]
        posts += [Post("b", "x", ("ai",), 0), Post("c", "y", ("music",), 0)]
        ranked = [(p, 1.0 - i * 0.01, i) for i, p in enumerate(posts)]
        ranked.append((Post("filler", "z", ("news",), 0), 0.0, 99))  # widens the score span
        out = diversify(ranked, k=4, diversity_lambda=0.5, max_per_author=2)
        authors = [p.author_id for p, _, _ in out]
        self.assertEqual(authors.count("spammer"), 2)
        self.assertIn("c", [p.id for p, _, _ in out[:2]])  # different topic gets promoted


class EngineTests(unittest.TestCase):
    def test_feed_excludes_seen_own_and_hidden(self):
        s = small_store()
        s.record(Interaction("alice", "p1", "view", 3.5))
        s.record(Interaction("alice", "p2", "hide", 3.5))
        feed = FeedEngine(s, HeuristicRanker()).get_feed("alice", now=4.0)
        ids = [i.post.id for i in feed]
        self.assertNotIn("p1", ids)  # seen
        self.assertNotIn("p2", ids)  # hidden
        self.assertNotIn("p3", ids)  # carol hidden via p2
        self.assertEqual(FeedEngine(s, HeuristicRanker()).get_feed("bob", now=4.0)[0].post.author_id, "carol")


class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = simulate_and_train(WorldConfig(n_users=80, hours=48, seed=3))

    def test_learned_beats_baselines(self):
        res = {p.name: p for p in compare_policies(self.result, k=10, n_users=60)}
        learned = res["learned value model"]
        self.assertGreater(learned.engagements, 2 * res["random"].engagements)
        self.assertGreater(learned.value, res["chronological"].value)
        self.assertGreater(learned.value, res["heuristic"].value)
        self.assertLess(learned.hides, res["random"].hides)
        self.assertGreater(res["learned value + diversity"].author_diversity, learned.author_diversity)
        for t in TASKS:
            self.assertGreater(self.result.head_auc[t], 0.6, t)

    def test_http_api(self):
        model = ValueModel(self.result.model.heads, self.result.model.weights)  # copy: test mutates weights
        engine = FeedEngine(self.result.world.store, model)
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine, Clock(engine.store.clock)))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            feed = json.load(urllib.request.urlopen(f"{base}/feed?user_id=u1&k=5"))
            self.assertEqual(len(feed["items"]), 5)
            self.assertEqual(set(feed["items"][0]["predictions"]), set(TASKS))
            self.assertTrue(feed["items"][0]["breakdown"])
            recent = json.load(urllib.request.urlopen(f"{base}/feed?user_id=u1&k=5&mode=recent"))
            times = [i["post"]["created_at"] for i in recent["items"]]
            self.assertEqual(times, sorted(times, reverse=True))
            req = urllib.request.Request(f"{base}/model/weights", method="POST", data=json.dumps({"hide": 0}).encode(),
                                         headers={"Content-Type": "application/json"})
            self.assertEqual(json.load(urllib.request.urlopen(req))["weights"]["hide"], 0.0)
            pid = feed["items"][0]["post"]["id"]
            req = urllib.request.Request(f"{base}/interactions", method="POST",
                                         data=json.dumps({"user_id": "u1", "post_id": pid, "kind": "like"}).encode(),
                                         headers={"Content-Type": "application/json"})
            self.assertEqual(urllib.request.urlopen(req).status, 201)
            with self.assertRaises(urllib.error.HTTPError) as cm:
                urllib.request.urlopen(f"{base}/feed?user_id=nobody")
            self.assertEqual(cm.exception.code, 404)
            cm.exception.close()
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
