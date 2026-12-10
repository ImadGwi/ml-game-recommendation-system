"""Train the final model on the full train split and save artifacts.

    python scripts/train.py [--out artifacts/model_v2] [--no-modern]

For the tuned hyper-parameters use the values in
results/experiment_results.json (scripts/experiment.py writes them into the
saved config automatically when run end-to-end). This script accepts a
config JSON via --config to reproduce any recorded run.
"""

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from steam_recommender import data as D
from steam_recommender.config import RecommenderConfig
from steam_recommender.recommender import SteamRecommender

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "model_v2"))
    ap.add_argument("--config", default=None, help="JSON file with RecommenderConfig fields")
    ap.add_argument("--no-modern", action="store_true")
    args = ap.parse_args()

    cfg = RecommenderConfig()
    if args.config:
        cfg = RecommenderConfig.from_dict(json.loads(Path(args.config).read_text()))
    games = D.load_games(ROOT / "preTrainedData")
    interactions = D.load_interactions(ROOT / "preTrainedData")
    train = interactions[interactions["split"] == "train"].copy()
    new_games = None
    if not args.no_modern:
        modern = D.load_modern_catalog(ROOT / "data" / "modern2025")
        if modern is not None:
            games, new_games = D.merge_modern(games, modern)
            print(f"modern catalog merged; cold-start pool: {0 if new_games is None else len(new_games)} games")
    rec = SteamRecommender(games, cfg, new_games=new_games).fit(train)
    rec.save(args.out)
    for inp in (["Counter-Strike", "Dota 2"], ["Portal 2"]):
        print(rec.recommend(inp, top_k=5))


if __name__ == "__main__":
    main()
