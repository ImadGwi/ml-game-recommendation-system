"""Leave-one-out ranking metrics (one held-out game per user).

For each user the held-out game's rank among all catalog games the user has
not played (train) is computed; HR@K / NDCG@K follow from that single rank.
Ties are broken deterministically by adding a tiny popularity epsilon to
the scores before ranking (same convention as v1).
"""

from __future__ import annotations

import numpy as np


def heldout_ranks(scores: np.ndarray, held_idx: np.ndarray,
                  owned_mask_rows, pop_n: np.ndarray | None = None) -> np.ndarray:
    """Rank (1-based) of the held-out item per row of ``scores``.

    ``owned_mask_rows`` is a boolean array like ``scores`` *or* a list of
    owned column-index arrays per row. Owned items are masked to -inf.
    """
    s = scores.astype(np.float64, copy=True)
    if pop_n is not None:
        s += 1e-6 * pop_n[None, :]
    if isinstance(owned_mask_rows, np.ndarray):
        s[owned_mask_rows] = -np.inf
    else:
        for r, cols in enumerate(owned_mask_rows):
            if len(cols):
                s[r, cols] = -np.inf
    held_scores = s[np.arange(s.shape[0]), held_idx][:, None]
    return 1 + (s > held_scores).sum(axis=1)


def topk_items(scores: np.ndarray, k: int = 10) -> np.ndarray:
    return np.argpartition(-scores, k, axis=1)[:, :k]


def blend_search(pct_cache: dict, held_idx, owned_list, pop_n, quality,
                 n_catalog: int, seed: int = 123, verbose: bool = True,
                 max_evals_per_start: int = 600):
    """Tune blend weights + gamma on validation by hill-climbing transfers.

    Unlike a naive Dirichlet random search (which almost never samples a
    near-corner weight vector and can end up worse than the best single
    component), this starts from *every single-component corner* plus a few
    random points, then repeatedly moves small amounts of weight between
    components, keeping moves that improve validation HR@10 (NDCG@10 as
    tie-break). The blended score matrix is maintained incrementally:
    a transfer j->i updates base += delta * (pct_i - pct_j), and ranks are
    computed with a fast float32 pass. Ties/pop-epsilon are ignored during
    the search (they do not move HR@10 materially); final metrics are
    recomputed by the caller with heldout_ranks. Returns (weights, gamma,
    approximate validation metrics).
    """
    names = list(pct_cache)
    n_rows = len(held_idx)
    rows = np.arange(n_rows)
    owned_mask = np.zeros((n_rows, n_catalog), dtype=bool)
    for r, cols in enumerate(owned_list):
        if len(cols):
            owned_mask[r, cols] = True
    quality_row = quality[None, :].astype(np.float32)

    def key_of(base: np.ndarray, gamma: float):
        b = base * (1.0 + gamma * quality_row) if gamma else base
        held = b[rows, held_idx][:, None]
        ranks = 1 + ((b > held) & ~owned_mask).sum(axis=1)
        hr10 = float((ranks <= 10).mean())
        nd10 = float(np.where(ranks <= 10, 1.0 / np.log2(ranks + 1), 0.0).mean())
        return (round(hr10, 6), round(nd10, 6))

    def hill_climb(start: dict):
        weights = {n: float(start.get(n, 0.0)) for n in names}
        total = sum(weights.values()) or 1.0
        weights = {k: v / total for k, v in weights.items()}
        base = sum(pct_cache[n] * weights[n] for n in names if weights[n] > 0)
        base = np.asarray(base, dtype=np.float32)
        gamma = 0.0
        best_key = key_of(base, gamma)
        evals = 1
        for delta in (0.10, 0.05, 0.02):
            improved = True
            while improved and evals < max_evals_per_start:
                improved = False
                for g in (0.0, 0.05, 0.1, 0.2):
                    if g == gamma or evals >= max_evals_per_start:
                        continue
                    evals += 1
                    key = key_of(base, g)
                    if key > best_key:
                        best_key, gamma, improved = key, g, True
                for i in names:
                    if evals >= max_evals_per_start:
                        break
                    for j in names:
                        if i == j or weights[j] < delta - 1e-12 or evals >= max_evals_per_start:
                            continue
                        evals += 1
                        cand = base + delta * (pct_cache[i] - pct_cache[j])
                        key = key_of(cand, gamma)
                        if key > best_key:
                            base = cand
                            weights[i] += delta
                            weights[j] -= delta
                            best_key, improved = key, True
            if verbose:
                print(f"    hill-climb delta={delta}: HR@10~{best_key[0]:.4f} gamma={gamma} "
                      f"w={ {k: round(v, 3) for k, v in weights.items() if v > 0} } evals={evals}")
        m = {"HR@10": best_key[0], "NDCG@10": best_key[1]}
        return best_key, weights, gamma, m

    starts = [{n: 1.0} for n in names]
    rng = np.random.default_rng(seed)
    for _ in range(2):
        w = rng.dirichlet(np.ones(len(names)) * 1.5)
        starts.append({n: float(v) for n, v in zip(names, w)})
    global_best = None
    for si, start in enumerate(starts):
        if verbose:
            print(f"  blend start {si}: { {k: round(v, 2) for k, v in start.items() if v > 0.01} }")
        key, weights, gamma, m = hill_climb(start)
        if global_best is None or key > global_best[0]:
            global_best = (key, weights, gamma, m)
    _, weights, gamma, metrics = global_best
    return weights, gamma, metrics


def summarize(ranks: np.ndarray, topk_flat: np.ndarray | None = None,
              n_catalog: int | None = None) -> dict:
    """HR/NDCG at 10 and 20 plus catalog coverage@10."""
    out: dict[str, float] = {}
    for k in (10, 20):
        hit = (ranks <= k).astype(float)
        out[f"HR@{k}"] = round(float(hit.mean()), 4) if len(ranks) else 0.0
        ndcg = np.where(ranks <= k, 1.0 / np.log2(ranks + 1), 0.0)
        out[f"NDCG@{k}"] = round(float(ndcg.mean()), 4) if len(ranks) else 0.0
    if topk_flat is not None and n_catalog:
        out["coverage@10"] = round(
            len(np.unique(topk_flat)) / n_catalog, 4)
    out["n_users"] = int(len(ranks))
    return out
