"""Tiny JSON HTTP API (stdlib only).

  GET  /                 demo web page
  GET  /health
  GET  /users?limit=20
  GET  /user?user_id=u1  follows, declared interests, current topic profile
  GET  /feed?user_id=u1&k=20[&diversify=0][&mode=top|recent]
  GET  /model            value weights + offline stats
  POST /model/weights    {"like": 1, "comment": 2, "share": 3, "hide": -10}  (re-ranks live)
  POST /interactions  {"user_id": "u1", "post_id": "p9", "kind": "like"}
  POST /posts         {"author_id": "u1", "topics": ["ai"], "text": "..."}

The clock starts at the end of the simulated history and advances with
wall time (1 real second = 1 simulated second).
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .engine import FeedEngine
from .models import Interaction, Post
from .ranker import DEFAULT_VALUE_WEIGHTS, TASKS, ColumnRanker

INDEX_HTML = Path(__file__).parent / "web" / "index.html"
RECENT = ColumnRanker("chronological", "recency")


class Clock:
    def __init__(self, start_h: float) -> None:
        self.start_h, self.t0 = start_h, time.monotonic()

    def now(self) -> float:
        return self.start_h + (time.monotonic() - self.t0) / 3600.0


def make_handler(engine: FeedEngine, clock: Clock, stats: dict | None = None):
    lock = threading.Lock()
    store = engine.store

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quieter console
            pass

        def _send(self, status: int, body: dict | list) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 1_000_000:
                raise ValueError("body too large")
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self) -> None:
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path == "/health":
                    return self._send(200, {"ok": True, "posts": len(store.posts), "users": len(store.users),
                                            "now_h": round(clock.now(), 4)})
                if url.path in ("/", "/index.html"):
                    data = INDEX_HTML.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return None
                if url.path == "/users":
                    ids = sorted(store.users, key=lambda u: int(u[1:]) if u[1:].isdigit() else 0)
                    return self._send(200, [{"id": u} for u in ids[: int(q.get("limit", 20))]])
                if url.path == "/user":
                    uid = q.get("user_id", "")
                    user = store.users[uid]
                    with lock:
                        profile = store.topic_profile(uid)
                    return self._send(200, {"id": uid, "follows": sorted(user.follows), "interests": user.interests,
                                            "topic_profile": profile})
                if url.path == "/feed":
                    uid = q.get("user_id")
                    if not uid:
                        return self._send(400, {"error": "user_id is required"})
                    k = max(1, min(int(q.get("k", engine.config.k)), 100))
                    mode = q.get("mode", "top")
                    if mode not in ("top", "recent"):
                        return self._send(400, {"error": "mode must be 'top' or 'recent'"})
                    with lock:
                        if mode == "recent":
                            items = engine.get_feed(uid, clock.now(), k, diversify_results=False, ranker=RECENT)
                        else:
                            items = engine.get_feed(uid, clock.now(), k, diversify_results=q.get("diversify") != "0")
                    return self._send(200, {"user_id": uid, "mode": mode, "items": [i.to_dict() for i in items]})
                if url.path == "/model":
                    weights = getattr(engine.ranker, "weights", None)
                    return self._send(200, {"tasks": list(TASKS),
                                            "weights": weights if isinstance(weights, dict) else None,
                                            "default_weights": DEFAULT_VALUE_WEIGHTS, "stats": stats})
                return self._send(404, {"error": "not found"})
            except KeyError as e:
                return self._send(404, {"error": str(e)})
            except ValueError as e:
                return self._send(400, {"error": str(e)})

        def do_POST(self) -> None:
            url = urlparse(self.path)
            try:
                body = self._body()
                if url.path == "/interactions":
                    it = Interaction(str(body["user_id"]), str(body["post_id"]), str(body["kind"]), clock.now())
                    with lock:
                        store.record(it)
                    return self._send(201, {"ok": True})
                if url.path == "/posts":
                    topics = tuple(str(t) for t in body.get("topics", []))
                    if not topics:
                        return self._send(400, {"error": "topics must be a non-empty list"})
                    post = Post(f"p-{uuid.uuid4().hex[:10]}", str(body["author_id"]), topics, clock.now(),
                                str(body.get("text", "")))
                    with lock:
                        store.add_post(post)
                    return self._send(201, post.to_dict())
                if url.path == "/model/weights":
                    if not hasattr(engine.ranker, "set_weights"):
                        return self._send(400, {"error": "the active ranker has no tunable weights"})
                    if not isinstance(body, dict):
                        return self._send(400, {"error": "body must be an object of task -> weight"})
                    with lock:
                        engine.ranker.set_weights(body)
                    return self._send(200, {"weights": engine.ranker.weights})
                return self._send(404, {"error": "not found"})
            except KeyError as e:
                return self._send(404 if url.path in ("/interactions", "/posts") and e.args and
                                  str(e.args[0]).startswith("unknown") else 400,
                                  {"error": f"missing or unknown field: {e}"})
            except (ValueError, TypeError, json.JSONDecodeError) as e:
                return self._send(400, {"error": str(e)})

    return Handler


def serve(engine: FeedEngine, host: str = "127.0.0.1", port: int = 8000, stats: dict | None = None) -> None:
    clock = Clock(engine.store.clock)
    httpd = ThreadingHTTPServer((host, port), make_handler(engine, clock, stats))
    print(f"feedrank API on http://{host}:{port}  (try /feed?user_id=u1)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
