"""CLI demo: recommend games from a list of games you played.

    python scripts/recommend.py "Counter-Strike" "Dota 2" --topk 10
    python scripts/recommend.py "Elden Ring:120" "Baldur's Gate 3:80"
    python scripts/recommend.py --similar "Portal 2"
    python scripts/recommend.py --include-new "Undertale" --topk 10

``Name:Hours`` sets how long you played (hours); omit it for "played, a lot".
Options are also available as the ``steam_recommender`` package API:
``SteamRecommender.recommend(...)`` / ``.similar_games(...)``.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from steam_recommender import load_recommender


def parse_items(raw: list[str]) -> dict:
    out = {}
    for item in raw:
        if ":" in item and item.rsplit(":", 1)[1].replace(".", "", 1).isdigit():
            name, hours = item.rsplit(":", 1)
            out[name.strip()] = float(hours)
        else:
            out[item.strip()] = None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("games", nargs="*", help="games you played, optionally Name:Hours")
    ap.add_argument("--model", default="artifacts/model_v2")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--similar", action="store_true", help="find games similar to the first game")
    ap.add_argument("--include-new", action="store_true",
                    help="also allow post-2016 games from the 2025 catalog (content-scored)")
    args = ap.parse_args()
    if not args.games:
        ap.error("give at least one game you played")

    rec = load_recommender(args.model)
    if args.similar:
        first = list(parse_items(args.games)).pop()
        for r in rec.similar_games(first, top_k=args.topk):
            print(f"{r['rank']:>2}. {r['app_name']}  (sim {r['similarity']})")
        return
    # dict name -> hours (None = played, amount unknown); resolve() handles it
    results = rec.recommend(parse_items(args.games), top_k=args.topk,
                            include_new=args.include_new)
    for r in results:
        comps = " ".join(f"{k}={v:.2f}" for k, v in r["components"].items())
        print(f"{r['rank']:>2}. {r['app_name']}  score={r['score']}  [{comps}]  "
              f"({r.get('source', '')}) -- {r.get('why', '')}")


if __name__ == "__main__":
    main()
