"""Exercise the HTTP flow and ranking invariants without redistributing MovieLens."""
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np
from werkzeug.test import Client

from watchlist.logistic import fit, predict
from watchlist.recommender import Catalog, Movie, Recommender
from watchlist.storage import Store
from watchlist.web import Watchlist

PASSWORD = "fixture-password"


def sample_recommender():
    catalog = Catalog([
        Movie(1, "North", ("Drama",), 1994),
        Movie(2, "The Orchard", ("Drama",), 1995),
        Movie(3, "Double Take", ("Comedy",), 1996),
        Movie(4, "A Quiet Road", ("Drama", "Comedy"), 1997),
        Movie(5, "The Racer", ("Action",), 1998),
    ])
    quality = np.array([4.5, 4.0, 3.9, 3.8, 3.7])
    snapshot = {
        "centers": np.zeros((1, 3)), "counts": np.array([50, 40, 30, 20, 10]),
        "means": quality, "cluster_means": np.array([quality]),
        "popularity": np.arange(5), "cluster_order": np.array([np.arange(5)]),
    }
    model = {"version": "fixture", "parameters": {
        "mean": [0] * 6, "scale": [1] * 6, "coefficients": [2, 1, 0, 0, 0, 0],
        "intercept": -4,
    }}
    return Recommender(catalog, snapshot, model)


class WatchlistTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.recommender = sample_recommender()
        self.store = Store(Path(temporary.name) / "profile.sqlite3")
        self.app = Watchlist(self.recommender, self.store)
        self.client = Client(self.app)

    def dashboard(self):
        return self.client.get("/api/dashboard").json

    def test_profile_lifecycle(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/health").json["status"], "ok")
        self.assertEqual(self.dashboard()["path"], "popular")
        self.assertEqual(self.client.put("/api/ratings/1", json={"stars": 5}).status_code, 401)
        response = self.client.post("/api/register", json={"username": "alex", "password": PASSWORD})
        self.assertEqual(response.status_code, 201)
        self.assertIn("HttpOnly", response.headers["Set-Cookie"])
        response = self.client.post("/api/preferences", json={"genres": ["Comedy"], "discovery": True})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.dashboard()["recommendations"][0]["id"], 3)
        self.assertEqual(self.client.get("/api/movies?q=orchard&genre=Drama").json["total"], 1)

        for stars in (5, 4):
            self.assertEqual(self.client.put("/api/ratings/3", json={"stars": stars}).status_code, 200)
        dashboard = self.dashboard()
        self.assertEqual(dashboard["path"], "personalised")
        self.assertEqual(dashboard["ratings_count"], 1)
        self.assertEqual(dashboard["history"][0]["stars"], 4)
        self.assertNotIn(3, [pick["id"] for pick in dashboard["recommendations"]])
        guest = Client(self.app)
        self.assertEqual(guest.get("/api/dashboard").json["ratings_count"], 0)
        self.assertEqual(self.client.post("/api/logout", json={}).status_code, 200)
        self.assertIsNone(self.dashboard()["user"])
        self.client.post("/api/login", json={"username": "ALEX", "password": PASSWORD})
        self.assertEqual(self.dashboard()["ratings_count"], 1)
        self.assertEqual(self.client.delete("/api/ratings/3", json={}).status_code, 200)
        self.assertEqual(self.dashboard()["path"], "genres")
        self.assertEqual(self.dashboard()["ratings_count"], 0)

    def test_invalid_data(self):
        self.client.post("/api/register", json={"username": "alex", "password": PASSWORD})
        self.assertEqual(self.client.put("/api/ratings/1", json={"stars": True}).status_code, 400)
        self.assertEqual(self.client.put("/api/ratings/999", json={"stars": 4}).status_code, 400)
        self.assertEqual(self.client.post("/api/preferences", json={"genres": [{}], "discovery": False}).status_code, 400)
        self.assertEqual(self.client.post("/api/logout", data="{}").status_code, 400)
        self.assertEqual(self.client.get("/api/movies?genre=bad").status_code, 400)

    def test_ranking_and_exhaustion(self):
        now = int(time.time())
        picks, path = self.recommender.rank([(0, 5, now)], [], now)
        self.assertEqual(path, "personalised")
        self.assertEqual(len({pick.index for pick in picks}), 3)
        self.assertNotIn(0, [pick.index for pick in picks])
        self.assertGreaterEqual(picks[0].probability, picks[-1].probability)
        picks, _ = self.recommender.rank([(i, 5, now) for i in range(5)], [], now)
        self.assertEqual(picks, [])

    def test_logistic_orders_simple_training_examples(self):
        features = np.array([[-2.0], [-1.0], [1.0], [2.0]])
        labels = np.array([0, 0, 1, 1])
        model = fit(features, labels)
        self.assertEqual((predict(model, features) >= 0.5).tolist(), labels.tolist())


if __name__ == "__main__":
    unittest.main()
