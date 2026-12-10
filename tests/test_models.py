"""Tiny synthetic tests (run: python -m pytest tests -q  or  python -m unittest discover tests)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import scipy.sparse as sp

from steam_recommender.config import RecommenderConfig
from steam_recommender.content import build_content
from steam_recommender.evaluate import heldout_ranks, summarize
from steam_recommender.models import train_assoc, train_ease, train_item_knn
from steam_recommender.recommender import SteamRecommender, percentile_ranks


def toy_interactions():
    rng = np.random.default_rng(0)
    games = [f"game{i}" for i in range(8)]
    rows = []
    for u in range(60):
        # two taste groups: games 0-3 vs 4-7
        pool = games[:4] if u % 2 == 0 else games[4:]
        for g in pool:
            rows.append({
                "user_id": f"u{u}", "item_id": g, "app_name": g.title(),
                "playtime_forever_min": 600, "playtime_log": np.log1p(600),
                "played": True, "recommend": True, "review_weight": 0.0,
                "split": "train",
            })
    return pd.DataFrame(rows)


def toy_games():
    return pd.DataFrame({
        "item_id": [f"game{i}" for i in range(8)],
        "app_name": [f"Game{i}" for i in range(8)],
        "developer": ["A"] * 4 + ["B"] * 4,
        "publisher": ["P"] * 8,
        "tags_genres": [["action", "shooter"]] * 4 + [["puzzle", "indie"]] * 4,
        "specs": [["single-player"]] * 8,
        "metascore_norm": [0.8] * 8,
        "sentiment_score": [0.5] * 8,
    })


class TestComponents(unittest.TestCase):
    def setUp(self):
        inter = toy_interactions()
        self.rec = SteamRecommender(
            toy_games(), RecommenderConfig(als_iterations=5, als_factors=8)
        ).fit(inter, verbose=False)

    def test_ease_diag_zero_and_shape(self):
        w = train_ease(self.rec.x_binary, lam=10.0, topk=3)
        self.assertEqual(w.shape, (8, 8))  # items x items; score = X @ W
        self.assertTrue(np.allclose(w.diagonal(), 0.0))

    def test_knn_assoc_no_self_loops(self):
        s = train_item_knn(self.rec.x_binary, shrink=5.0, topk=3)
        a = train_assoc(self.rec.x_binary, shrink_m=5.0, topk=3, min_lift=1.0)
        self.assertTrue(np.allclose(s.diagonal(), 0.0))
        self.assertTrue(np.allclose(a.diagonal(), 0.0))

    def test_percentile_ranks(self):
        pct = percentile_ranks(np.array([[1.0, 3.0, 2.0]], dtype=np.float32))
        self.assertAlmostEqual(float(pct.max()), 1.0)
        self.assertTrue(pct[0, 1] > pct[0, 2] > pct[0, 0])

    def test_recommend_excludes_inputs_and_finds_group(self):
        out = self.rec.recommend(["Game0", "Game1"], top_k=3)
        names = [r["app_name"] for r in out]
        self.assertNotIn("Game0", names)
        self.assertNotIn("Game1", names)
        self.assertIn("Game2", names)  # same taste group

    def test_recommend_accepts_hours_dict(self):
        out = self.rec.recommend({"Game4": 10.0, "Game5": 2.0}, top_k=2)
        self.assertEqual(len(out), 2)
        self.assertIn("why", out[0])

    def test_metrics(self):
        ranks = heldout_ranks(np.array([[0.1, 0.9, 0.2]], dtype=np.float32),
                              np.array([0]), [np.array([], dtype=int)],
                              np.zeros(3, dtype=np.float32))
        self.assertEqual(int(ranks[0]), 3)  # both 0.9 and 0.2 beat held-out 0.1
        m = summarize(ranks, np.array([1]), 3)
        self.assertEqual(m["HR@10"], 1.0)

    def test_content_build(self):
        _, desc, x = build_content(toy_games())
        self.assertEqual(x.shape[0], 8)
        self.assertIsNone(desc)


if __name__ == "__main__":
    unittest.main()
