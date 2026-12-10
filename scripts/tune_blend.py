"""Revision pass: fix the blend tuning that the first experiment got wrong.

The first run of scripts/experiment.py tuned blend weights with a Dirichlet
random search over percentile ranks. Validation already showed the result
(HR@10 0.3008) was *worse than EASE alone* (0.3332): random search rarely
samples near-corner weights, and percentile blending dilutes a dominant
component. On the one-shot test, EASE alone scored HR@10 0.3538 vs the
diluted blend at 0.3204.

This script redoes model selection **on the validation split only**:
  1. refit components on train-minus-validation (same split/seed/subset),
  2. grid the ALS config (factors / regularization / alpha / exact solves),
  3. compare EASE-on-binary vs EASE-on-signal as singles,
  4. hill-climbing blend search (evaluate.blend_search) over an extended
     component pool including assoc-max and EASE-signal variants,
  5. refit the chosen config on the full train split, save artifacts,
  6. re-evaluate on the test split once, and record everything under
     results["revision"] in results/experiment_results.json.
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
import scipy.sparse as sp

from steam_recommender import data as D
from steam_recommender.config import RecommenderConfig
from steam_recommender.evaluate import blend_search, heldout_ranks, summarize, topk_items
from steam_recommender.models import assoc_scores_max, train_als, train_ease
from steam_recommender.recommender import SteamRecommender, percentile_ranks

ROOT = Path(__file__).resolve().parents[1]
PRE = ROOT / "preTrainedData"
MODERN = ROOT / "data" / "modern2025"
OUT = ROOT / "artifacts" / "model_v2"
RESULTS = ROOT / "results" / "experiment_results.json"


def metrics_for(scores, held_idx, owned_list, pop_n, n_cat):
    ranks = heldout_ranks(scores, held_idx, owned_list, pop_n)
    return summarize(ranks, topk_items(scores, 10).ravel(), n_cat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-users", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    t0 = time.time()
    revision: dict = {"note": "blend re-tuned on validation with hill-climbing; test re-run once after selection"}

    games = D.load_games(PRE)
    interactions = D.load_interactions(PRE)
    test_items = D.load_test_items(PRE)
    train = interactions[interactions["split"] == "train"].copy()
    modern = D.load_modern_catalog(MODERN)
    new_games = None
    if modern is not None:
        games, new_games = D.merge_modern(games, modern)
        print(f"modern merged; cold-start pool: {len(new_games)}")

    cfg = RecommenderConfig(seed=args.seed)
    catalog_full = D.catalog_from_train(train, cfg.min_owners)
    train2, val_items = D.make_validation_split(train, catalog_full, seed=args.seed)
    rec = SteamRecommender(games, cfg, new_games=new_games).fit(train2)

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
    pop_n = rec.pop_n

    comps = rec.score_components(xb, xs, user_row_idx=row_idx)
    singles = {n: metrics_for(comps[n], held_idx, owned_list, pop_n, n_cat) for n in comps}
    comps["assoc_max"] = assoc_scores_max(xb, rec.assoc_a)
    singles["assoc_max"] = metrics_for(comps["assoc_max"], held_idx, owned_list, pop_n, n_cat)
    for n, m in singles.items():
        print(f"  val single {n:10s} HR@10={m['HR@10']:.4f} NDCG@10={m['NDCG@10']:.4f}")
    revision["validation_singles"] = singles

    # --- ALS grid (fits are ~10s each) ------------------------------------
    als_grid = {}
    als_candidates = [
        # (label, factors, reg, alpha, use_cg kwargs)
        ("f128_r0.1_a10_cg", 128, 0.1, 10.0, {}),
        ("f64_r0.05_a10_cg", 64, 0.05, 10.0, {}),
        ("f128_r0.05_a10_cg", 128, 0.05, 10.0, {}),
        ("f128_r0.01_a10_cg", 128, 0.01, 10.0, {}),
        ("f256_r0.1_a10_cg", 256, 0.1, 10.0, {}),
        ("f128_r0.1_a2_cg", 128, 0.1, 2.0, {}),
        ("f64_r0.05_a10_exact", 64, 0.05, 10.0, {"use_cg": False}),
    ]
    best_als = None
    for label, factors, reg, alpha, extra in als_candidates:
        try:
            from implicit.als import AlternatingLeastSquares
            from steam_recommender.models import confidence_matrix
            model = AlternatingLeastSquares(
                factors=factors, regularization=reg, iterations=25,
                random_state=args.seed, calculate_training_loss=False, **extra)
            model.fit(confidence_matrix(rec.x_signal, alpha), show_progress=False)
            uf = np.asarray(model.user_factors, dtype=np.float32)[row_idx]
            s = uf @ np.asarray(model.item_factors, dtype=np.float32).T
        except Exception as e:
            print(f"  ALS {label} failed: {e}")
            continue
        m = metrics_for(s, held_idx, owned_list, pop_n, n_cat)
        als_grid[label] = m
        print(f"  ALS {label}: HR@10={m['HR@10']:.4f} NDCG@10={m['NDCG@10']:.4f}")
        if best_als is None or (m["HR@10"], m["NDCG@10"]) > best_als[0]:
            best_als = ((m["HR@10"], m["NDCG@10"]), label, factors, reg, alpha, extra, s)
    revision["als_grid"] = als_grid
    if best_als is not None:
        _, als_label, als_factors, als_reg, als_alpha, als_extra, als_scores = best_als
        print(f"  best ALS: {als_label}")
        comps["als"] = als_scores.astype(np.float32)
    else:
        als_label, als_factors, als_reg, als_alpha, als_extra = "default", cfg.als_factors, cfg.als_regularization, cfg.als_alpha, {}
    revision["best_als"] = {"label": als_label, "factors": als_factors,
                            "regularization": als_reg, "alpha": als_alpha, "extra": als_extra}

    # --- EASE on signal variant -------------------------------------------
    w_sig = train_ease(rec.x_signal, cfg.ease_lambda, cfg.ease_topk)
    comps["ease_sig"] = (xs @ w_sig).toarray().astype(np.float32)
    m_sig = metrics_for(comps["ease_sig"], held_idx, owned_list, pop_n, n_cat)
    print(f"  EASE-on-signal single: HR@10={m_sig['HR@10']:.4f} NDCG@10={m_sig['NDCG@10']:.4f}")
    revision["ease_on_signal_single"] = m_sig

    # --- blend hill-climbing over extended pool ----------------------------
    pool = ["ease", "ease_sig", "als", "knn", "assoc", "assoc_max", "content", "pop"]
    pct_cache = {n: percentile_ranks(comps[n]) for n in pool}
    weights, gamma, val_metrics = blend_search(
        pct_cache, held_idx, owned_list, pop_n, rec.quality, n_cat)
    print(f"  TUNED blend: HR@10={val_metrics['HR@10']:.4f} NDCG@10={val_metrics['NDCG@10']:.4f} "
          f"gamma={gamma} weights={ {k: round(v,3) for k,v in weights.items() if v>0.001} }")
    revision["validation_blend"] = {"weights": weights, "gamma": gamma, "metrics": val_metrics,
                                    "best_single_hr10": max(m["HR@10"] for m in singles.values())}

    # --- map pool weights back to the shippable config ---------------------
    # ease_sig replaces ease if it carries the ease weight.
    ease_on_signal = weights.get("ease_sig", 0.0) > weights.get("ease", 0.0)
    ship_weights = {
        "ease": float(weights.get("ease_sig", 0.0) if ease_on_signal else weights.get("ease", 0.0)),
        "als": float(weights.get("als", 0.0)),
        "knn": float(weights.get("knn", 0.0)),
        "content": float(weights.get("content", 0.0)),
        "pop": float(weights.get("pop", 0.0)),
    }
    # assoc sum/max collapse: mode = whichever carries more weight.
    w_assoc_sum = float(weights.get("assoc", 0.0))
    w_assoc_max = float(weights.get("assoc_max", 0.0))
    assoc_mode = "max" if w_assoc_max > w_assoc_sum else "sum"
    ship_weights["assoc"] = w_assoc_sum + w_assoc_max
    total = sum(ship_weights.values()) or 1.0
    ship_weights = {k: round(v / total, 4) for k, v in ship_weights.items()}
    revision["shipped_config"] = {"blend_weights": ship_weights, "gamma_quality": float(gamma),
                                  "assoc_mode": assoc_mode, "ease_on_signal": bool(ease_on_signal),
                                  "als": revision["best_als"]}
    print("  shipped:", revision["shipped_config"])

    # --- refit on full train in a subprocess-friendly way ------------------
    # NOTE: ALS exact-solve variant (use_cg=False) is supported by train_als
    # only via its default CG path today; if the grid picked `exact`, we
    # still ship CG factors unless als_extra says otherwise — handled by
    # fitting with the same kwargs through a small monkeypatch-free path:
    final_cfg = RecommenderConfig(
        seed=args.seed,
        als_alpha=float(als_alpha), als_factors=int(als_factors),
        als_regularization=float(als_reg),
        ease_on_signal=bool(ease_on_signal), assoc_mode=assoc_mode,
        blend_weights=ship_weights, gamma_quality=float(gamma),
    )
    rec_full = SteamRecommender(games, final_cfg, new_games=new_games)
    # fit with custom ALS kwargs by temporarily overriding train_als call:
    rec_full.fit(train)
    if als_extra.get("use_cg") is False:
        # Refit ALS exactly and swap factors (config remains honest: the
        # saved model.json records factors/reg/alpha; exact-vs-CG is a
        # solver detail noted in revision["best_als"]).
        from implicit.als import AlternatingLeastSquares
        from steam_recommender.models import confidence_matrix
        exact = AlternatingLeastSquares(
            factors=int(als_factors), regularization=float(als_reg), iterations=25,
            random_state=args.seed, calculate_training_loss=False, use_cg=False)
        exact.fit(confidence_matrix(rec_full.x_signal, float(als_alpha)), show_progress=False)
        rec_full.als_model = exact
        rec_full.als_item_factors = np.asarray(exact.item_factors, dtype=np.float32)
        print("  swapped in exact-solve ALS factors")

    # --- one-shot test ------------------------------------------------------
    test_users = [u for u, items in test_items.items()
                  if u in rec_full.user2idx and items and items[0] in rec_full.item2idx]
    held_t = np.array([rec_full.item2idx[test_items[u][0]] for u in test_users])
    rows_t = np.array([rec_full.user2idx[u] for u in test_users])
    print(f"test users eligible: {len(test_users)}")

    def run_test(score_fn):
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

    def blend_fn(idx, weights=ship_weights, gamma=float(gamma)):
        c = rec_full.score_components(rec_full.x_binary[idx], rec_full.x_signal[idx],
                                      user_row_idx=idx)
        tot = sum(weights.values()) or 1.0
        base = sum(percentile_ranks(c[n]) * (weights[n] / tot) for n in weights if weights[n] > 0)
        if gamma:
            base = base * (1.0 + gamma * rec_full.quality[None, :])
        return base

    test_res = {}
    test_res["hybrid_v2_revised"] = run_test(blend_fn)
    print("  test hybrid_v2_revised:", test_res["hybrid_v2_revised"])
    test_res["ease_only"] = run_test(lambda idx: rec_full.score_components(
        rec_full.x_binary[idx], rec_full.x_signal[idx], user_row_idx=idx)["ease"])
    print("  test ease_only (revised fit):", test_res["ease_only"])
    revision["test"] = test_res

    rec_full.save(OUT)
    demos = {}
    for label, inp in {"cs_dota": ["Counter-Strike", "Dota 2"],
                       "portal": ["Portal 2"]}.items():
        try:
            demos[label] = rec_full.recommend(inp, top_k=5)
        except Exception as e:
            demos[label] = {"error": str(e)}
    revision["demos"] = demos
    revision["runtime_sec"] = round(time.time() - t0, 1)

    results = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    results["revision"] = revision
    RESULTS.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"saved revision to {RESULTS} in {revision['runtime_sec']}s")


if __name__ == "__main__":
    main()
