"""Full experiment: validation tuning + one-shot test evaluation.

Protocol (see docs/MODEL.md):
  1. Carve a validation split from the *train* interactions (one played
     catalog game held out per user, seed 42). Train all components on
     train-minus-validation.
  2. Score single components + small hyper-parameter grids on a 4,000-user
     validation subset.
  3. Tune blend weights (random search over the simplex, objective HR@10)
     on the same validation subset from cached percentile ranks.
  4. Refit the best config on the full train split, evaluate **once** on
     the original test split (all eligible test users, chunked).
  5. Save artifacts/model_v2/ and results/experiment_results.json.

Usage (conda env `cuda`):
    python scripts/experiment.py [--no-modern] [--val-users 4000]
"""

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import scipy.sparse as sp

from steam_recommender import data as D
from steam_recommender.config import RecommenderConfig
from steam_recommender.evaluate import heldout_ranks, summarize, topk_items
from steam_recommender.models import (
    assoc_scores_max,
    train_als,
    train_assoc,
    train_ease,
    train_item_knn,
)
from steam_recommender.recommender import SteamRecommender, percentile_ranks

ROOT = Path(__file__).resolve().parents[1]
PRE = ROOT / "preTrainedData"
MODERN = ROOT / "data" / "modern2025"
OUT = ROOT / "artifacts" / "model_v2"
RESULTS = ROOT / "results" / "experiment_results.json"


def eval_scores(scores, held_idx, owned_list, pop_n, n_catalog):
    ranks = heldout_ranks(scores, held_idx, owned_list, pop_n)
    return summarize(ranks, topk_items(scores - 0, 10).ravel(), n_catalog), ranks


def eval_component(rec, name, scores, held_idx, owned_list):
    m, _ = eval_scores(scores, held_idx, owned_list, rec.pop_n, len(rec.item_ids))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-modern", action="store_true")
    ap.add_argument("--val-users", type=int, default=4000)
    ap.add_argument("--blend-iters", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    t_start = time.time()
    results: dict = {"protocol": "val split from train (seed 42); test touched once at the end"}

    games = D.load_games(PRE)
    interactions = D.load_interactions(PRE)
    test_items = D.load_test_items(PRE)
    train = interactions[interactions["split"] == "train"].copy()

    new_games = None
    if not args.no_modern:
        modern = D.load_modern_catalog(MODERN)
        if modern is not None:
            print(f"modern catalog: {len(modern)} apps")
            games, new_games = D.merge_modern(games, modern)
            print(f"cold-start pool (new >=2017 games): {0 if new_games is None else len(new_games)}")
            results["modern_apps"] = int(len(modern))
            results["modern_new_games"] = int(len(new_games)) if new_games is not None else 0
        else:
            print("modern catalog not found under data/modern2025/ (run scripts/fetch_modern_data.py); continuing without")

    cfg = RecommenderConfig(seed=args.seed)
    catalog_full = D.catalog_from_train(train, cfg.min_owners)
    train2, val_items = D.make_validation_split(train, catalog_full, seed=args.seed)
    print(f"validation users: {len(val_items)}")

    # ---------------- 1. fit on train-minus-validation --------------------
    rec = SteamRecommender(games, cfg, new_games=new_games).fit(train2)
    results["val_catalog_size"] = len(rec.item_ids)
    results["val_users_total"] = len(rec.user_ids)

    rng = np.random.default_rng(args.seed)
    eligible = [u for u, i in val_items.items()
                if u in rec.user2idx and i in rec.item2idx]
    rng.shuffle(eligible)
    subset = eligible[:args.val_users]
    row_idx = np.array([rec.user2idx[u] for u in subset])
    held_idx = np.array([rec.item2idx[val_items[u]] for u in subset])
    xb = rec.x_binary[row_idx]
    xs = rec.x_signal[row_idx]
    owned_list = [xb.indices[xb.indptr[i]:xb.indptr[i + 1]] for i in range(xb.shape[0])]
    n_cat = len(rec.item_ids)

    comps = rec.score_components(xb, xs, user_row_idx=row_idx)
    singles = {}
    for name, s in comps.items():
        singles[name] = eval_component(rec, name, s, held_idx, owned_list)
        print(f"  val single {name:8s} HR@10={singles[name]['HR@10']:.4f} "
              f"NDCG@10={singles[name]['NDCG@10']:.4f} cov={singles[name].get('coverage@10')}")
    # association max variant (v1 semantics)
    assoc_max = assoc_scores_max(xb, rec.assoc_a)
    singles["assoc_max"] = eval_component(rec, "assoc_max", assoc_max, held_idx, owned_list)
    print(f"  val single assoc_max HR@10={singles['assoc_max']['HR@10']:.4f}")
    results["validation_singles"] = singles

    # ---------------- 2. small grids --------------------------------------
    grids: dict = {}

    ease_scores = {}
    for lam in (200.0, 500.0, 1500.0):
        t0 = time.time()
        w = train_ease(rec.x_binary, lam, cfg.ease_topk)
        s = (xb @ w).toarray()
        grids.setdefault("ease_lambda", {})[str(lam)] = eval_component(rec, "ease", s, held_idx, owned_list)
        ease_scores[lam] = (w, s)
        print(f"  EASE lam={lam}: HR@10={grids['ease_lambda'][str(lam)]['HR@10']:.4f} ({time.time()-t0:.0f}s)")
    best_ease_lam = max(grids["ease_lambda"], key=lambda k: grids["ease_lambda"][k]["HR@10"])
    rec.ease_w = ease_scores[float(best_ease_lam)][0]
    comps["ease"] = ease_scores[float(best_ease_lam)][1].astype(np.float32)

    knn_scores = {}
    for shrink in (10.0, 50.0, 200.0):
        s_mat = train_item_knn(rec.x_binary, shrink, cfg.knn_topk)
        s = (xb @ s_mat).toarray()
        knn_scores[shrink] = (s_mat, s)
        grids.setdefault("knn_shrink", {})[str(shrink)] = eval_component(rec, "knn", s, held_idx, owned_list)
        print(f"  kNN shrink={shrink}: HR@10={grids['knn_shrink'][str(shrink)]['HR@10']:.4f}")
    best_knn = max(grids["knn_shrink"], key=lambda k: grids["knn_shrink"][k]["HR@10"])
    rec.knn_s = knn_scores[float(best_knn)][0]
    comps["knn"] = knn_scores[float(best_knn)][1].astype(np.float32)

    assoc_scores = {}
    for m in (10.0, 50.0, 200.0):
        a_mat = train_assoc(rec.x_binary, m, cfg.assoc_topk, cfg.assoc_min_lift)
        s = (xs.multiply(1.0 / np.maximum(np.asarray(xs.sum(axis=1)), 1e-9)) @ a_mat).toarray()
        assoc_scores[m] = (a_mat, s)
        grids.setdefault("assoc_m", {})[str(m)] = eval_component(rec, "assoc", s, held_idx, owned_list)
        print(f"  assoc m={m}: HR@10={grids['assoc_m'][str(m)]['HR@10']:.4f}")
    best_assoc_m = max(grids["assoc_m"], key=lambda k: grids["assoc_m"][k]["HR@10"])
    rec.assoc_a = assoc_scores[float(best_assoc_m)][0]
    comps["assoc"] = assoc_scores[float(best_assoc_m)][1].astype(np.float32)
    assoc_max = assoc_scores_max(xb, rec.assoc_a)
    results["assoc_max_best"] = eval_component(rec, "assoc_max", assoc_max, held_idx, owned_list)
    print(f"  assoc_max (best m): HR@10={results['assoc_max_best']['HR@10']:.4f}")

    als_scores = {}
    for alpha in (10.0, 40.0):
        t0 = time.time()
        model = train_als(rec.x_signal, alpha, cfg.als_factors,
                          cfg.als_regularization, cfg.als_iterations, cfg.seed)
        uf = np.asarray(model.user_factors, dtype=np.float32)[row_idx]
        s = uf @ np.asarray(model.item_factors, dtype=np.float32).T
        als_scores[alpha] = (model, s)
        grids.setdefault("als_alpha", {})[str(alpha)] = eval_component(rec, "als", s, held_idx, owned_list)
        print(f"  ALS alpha={alpha}: HR@10={grids['als_alpha'][str(alpha)]['HR@10']:.4f} ({time.time()-t0:.0f}s)")
    best_als_alpha = max(grids["als_alpha"], key=lambda k: grids["als_alpha"][k]["HR@10"])
    comps["als"] = als_scores[float(best_als_alpha)][1].astype(np.float32)
    results["grids"] = grids
    results["best_grid"] = {
        "ease_lambda": float(best_ease_lam), "knn_shrink": float(best_knn),
        "assoc_m": float(best_assoc_m), "als_alpha": float(best_als_alpha),
    }

    # ---------------- 3. blend tuning on cached percentile ranks ----------
    # Hill-climbing transfer search starting from every single-component
    # corner (a Dirichlet random search alone can miss corners and end up
    # worse than the best single component; that failure mode motivated
    # scripts/tune_blend.py — see docs/MODEL.md).
    from steam_recommender.evaluate import blend_search
    names = ["ease", "als", "knn", "assoc", "content", "pop"]
    pct_cache = {n: percentile_ranks(comps[n]) for n in names}
    t0 = time.time()
    best_weights, best_gamma, best_val = blend_search(
        pct_cache, held_idx, owned_list, rec.pop_n, rec.quality, n_cat)
    print(f"  blend tuned: HR@10={best_val['HR@10']:.4f} NDCG@10={best_val['NDCG@10']:.4f} "
          f"gamma={best_gamma} weights={ {k: round(v,3) for k,v in best_weights.items()} } "
          f"({time.time()-t0:.0f}s)")
    results["validation_blend"] = {"weights": best_weights, "gamma": best_gamma, "metrics": best_val}

    # ---------------- 4. refit on full train, evaluate test once ----------
    final_cfg = RecommenderConfig(
        seed=args.seed,
        als_alpha=float(best_als_alpha),
        ease_lambda=float(best_ease_lam),
        knn_shrink=float(best_knn),
        assoc_shrink_m=float(best_assoc_m),
        blend_weights={k: round(float(v), 4) for k, v in best_weights.items()},
        gamma_quality=float(best_gamma),
    )
    rec_full = SteamRecommender(games, final_cfg, new_games=new_games).fit(train)
    results["final_catalog_size"] = len(rec_full.item_ids)

    test_users = [u for u, items in test_items.items()
                  if u in rec_full.user2idx and items and items[0] in rec_full.item2idx]
    print(f"test users eligible: {len(test_users)} / {len(test_items)}")
    held_t = np.array([rec_full.item2idx[test_items[u][0]] for u in test_users])
    rows_t = np.array([rec_full.user2idx[u] for u in test_users])

    def run_test(score_fn, label):
        all_ranks, tops = [], []
        for s in range(0, len(test_users), 2000):
            idx = rows_t[s:s + 2000]
            sc = score_fn(idx)
            xb_c = rec_full.x_binary[idx]
            owned = [xb_c.indices[xb_c.indptr[i]:xb_c.indptr[i + 1]] for i in range(xb_c.shape[0])]
            masked = sc.copy().astype(np.float64)
            for r, cols in enumerate(owned):
                if len(cols):
                    masked[r, cols] = -np.inf
            tops.append(topk_items(masked, 10).ravel())
            all_ranks.append(heldout_ranks(sc, held_t[s:s + 2000], owned, rec_full.pop_n))
        return summarize(np.concatenate(all_ranks), np.concatenate(tops), len(rec_full.item_ids))

    t0 = time.time()
    test_results = {}
    test_results["popularity"] = run_test(
        lambda idx: np.tile(rec_full.pop_n.astype(np.float32), (len(idx), 1)), "pop")
    print("  test popularity:", test_results["popularity"])

    def blend_fn(idx, weights=final_cfg.blend_weights, gamma=final_cfg.gamma_quality):
        c = rec_full.score_components(rec_full.x_binary[idx], rec_full.x_signal[idx],
                                      user_row_idx=idx)
        tot = sum(weights.values())
        base = sum(percentile_ranks(c[n]) * (weights[n] / tot) for n in weights)
        if gamma:
            base = base * (1.0 + gamma * rec_full.quality[None, :])
        return base

    test_results["hybrid_v2"] = run_test(blend_fn, "hybrid")
    print("  test hybrid_v2:", test_results["hybrid_v2"], f"({time.time()-t0:.0f}s)")

    for single in ("ease", "als", "assoc"):
        test_results[f"{single}_only"] = run_test(
            lambda idx, n=single: rec_full.score_components(
                rec_full.x_binary[idx], rec_full.x_signal[idx], user_row_idx=idx)[n],
            single)
        print(f"  test {single}_only:", test_results[f"{single}_only"])
    results["test"] = test_results
    results["v1_reference_test"] = {
        "source": "preTrainedData/model/results.json (old notebook run)",
        "hybrid HR@10": 0.3233, "hybrid NDCG@10": 0.2076,
        "popularity HR@10": 0.2543, "note": "v1 eligible-user set may differ slightly; compare with care",
    }

    rec_full.save(OUT)
    demos = {}
    for label, inp in {
        "portal_demo": ["Portal 2"],
        "cs_dota": ["Counter-Strike", "Dota 2"],
        "indie": ["Undertale", "Hollow Knight"],
    }.items():
        try:
            demos[label] = rec_full.recommend(inp, top_k=5)
        except Exception as e:
            demos[label] = {"error": str(e)}
    results["demos"] = demos
    results["runtime_sec"] = round(time.time() - t_start, 1)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"saved {RESULTS} in {results['runtime_sec']}s")


if __name__ == "__main__":
    main()
