"""Hybrid recommender: fit all components, fuse by percentile rank.

Prediction API (changed from the notebook-only v1)::

    rec = SteamRecommender(games_df, cfg).fit(interactions_train)
    rec.recommend(["Counter-Strike 2", "Dota 2"], top_k=10)
    rec.recommend({"Elden Ring": 120}, top_k=10)          # name -> hours
    rec.recommend_for_user("some_user_id", top_k=10)       # known user
    rec.similar_games("Portal 2", top_k=10)

Every result is a plain ``list[dict]`` with rank, ids, names, the fused
score, per-component percentile scores, and a human-readable ``why``.
"""

from __future__ import annotations

import difflib
import json
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import data as data_mod
from .config import RecommenderConfig
from .content import build_content, profile_scores
from .models import (
    assoc_scores_max,
    fold_in_als,
    train_als,
    train_assoc,
    train_ease,
    train_item_knn,
)


def percentile_ranks(scores: np.ndarray) -> np.ndarray:
    """Row-wise percentile rank in [0, 1] (higher score -> higher value)."""
    order = np.argsort(np.argsort(scores, axis=1), axis=1)
    return (order / max(scores.shape[1] - 1, 1)).astype(np.float32)


class SteamRecommender:
    def __init__(self, games: pd.DataFrame, cfg: RecommenderConfig | None = None,
                 new_games: pd.DataFrame | None = None):
        self.cfg = cfg or RecommenderConfig()
        self.games = games.drop_duplicates("item_id").reset_index(drop=True)
        self.games["item_id"] = self.games["item_id"].astype(str)
        self.new_games = new_games
        self.id_to_name = dict(zip(self.games["item_id"], self.games["app_name"]))
        if new_games is not None:
            for appid, name in zip(new_games["appid"].astype(str), new_games["name"]):
                self.id_to_name.setdefault(appid, name)
        self.name_to_id: dict[str, str] = {}
        for iid, name in self.id_to_name.items():
            self.name_to_id.setdefault(str(name).lower(), iid)
        self._assoc_mode = "sum"
        self.fitted = False

    # ------------------------------------------------------------------ fit
    def fit(self, interactions_train: pd.DataFrame, verbose: bool = True):
        cfg = self.cfg
        self.item_ids = data_mod.catalog_from_train(interactions_train, cfg.min_owners)
        self.item2idx = {i: j for j, i in enumerate(self.item_ids)}
        pos = data_mod.positive_frame(
            interactions_train, catalog=set(self.item_ids), beta=cfg.beta
        )
        self.user_ids, self.x_signal, self.x_binary = data_mod.build_matrices(
            pos, self.item_ids
        )
        self.user2idx = {u: i for i, u in enumerate(self.user_ids)}
        self.default_signal = float(np.median(pos["signal"])) if len(pos) else 5.0
        if verbose:
            print(f"catalog: {len(self.item_ids)} games | users: "
                  f"{len(self.user_ids)} | cells: {self.x_signal.nnz}")

        self.ease_w = train_ease(
            self.x_signal if cfg.ease_on_signal else self.x_binary,
            cfg.ease_lambda, cfg.ease_topk)
        if verbose:
            print(f"EASE done (nnz={self.ease_w.nnz})")
        self.knn_s = train_item_knn(self.x_binary, cfg.knn_shrink, cfg.knn_topk)
        self.assoc_a = train_assoc(
            self.x_binary, cfg.assoc_shrink_m, cfg.assoc_topk, cfg.assoc_min_lift
        )
        if verbose:
            print(f"kNN + assoc done (nnz={self.knn_s.nnz}/{self.assoc_a.nnz})")
        self.als_model = train_als(
            self.x_signal, cfg.als_alpha, cfg.als_factors,
            cfg.als_regularization, cfg.als_iterations, cfg.seed,
        )
        self.als_item_factors = np.asarray(self.als_model.item_factors, dtype=np.float32)
        if verbose:
            print("ALS done")

        # quality (0..1): sentiment + metascore + smoothed review weight
        g = self.games.set_index("item_id").reindex(self.item_ids)
        review_mean = (
            interactions_train.groupby("item_id")["review_weight"].mean()
            .reindex(self.item_ids).fillna(0.0).to_numpy()
        )
        self.quality = (
            (g["sentiment_score"].fillna(0).to_numpy() + 1) / 2
            + g["metascore_norm"].fillna(0).to_numpy()
            + (review_mean + 1) / 2
        ) / 3.0
        counts = np.asarray((self.x_binary > 0).sum(axis=0)).ravel().astype(float)
        self.pop_counts = counts
        self.pop_n = np.log1p(counts) / max(np.log1p(counts.max()), 1e-9)

        # content over catalog (+ modern-only games appended if provided)
        extra = None
        if self.new_games is not None and len(self.new_games):
            extra = pd.DataFrame({
                "item_id": self.new_games["appid"].astype(str),
                "app_name": self.new_games["name"],
                "tags_genres": [[] for _ in range(len(self.new_games))],
                "specs": [[] for _ in range(len(self.new_games))],
                "developer": "",
                "publisher": "",
                "genres": list(self.new_games["genres"]),
                "categories": list(self.new_games["categories"]),
                "short_description": list(self.new_games["short_description"]),
            })
        tag_vec, desc_vec, x_all = build_content(self.games, cfg, extra_games=extra)
        self.tag_vec, self.desc_vec = tag_vec, desc_vec
        games_index = {iid: i for i, iid in enumerate(self.games["item_id"])}
        self.content_col = np.array(
            [games_index[i] for i in self.item_ids], dtype=int
        )
        self.x_content_all = x_all
        self.catalog_content = x_all[self.content_col]
        self.fitted = True
        return self

    # ------------------------------------------------------------- scoring
    def score_components(self, x_binary_rows: sp.csr_matrix,
                         x_signal_rows: sp.csr_matrix,
                         user_row_idx: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Raw component scores for a batch of user rows (catalog aligned).

        If ``user_row_idx`` is given (rows of the training matrix), ALS uses
        the trained user factors; otherwise users are folded in from their
        signal rows -- exactly the predict-time path.
        """
        self._check_fitted()
        xb = x_binary_rows.tocsr()
        out: dict[str, np.ndarray] = {}
        ease_rows = x_signal_rows if self.cfg.ease_on_signal else xb
        out["ease"] = (ease_rows @ self.ease_w).toarray().astype(np.float32)
        out["knn"] = (xb @ self.knn_s).toarray().astype(np.float32)
        out["assoc"] = self._assoc_scores(xb, x_signal_rows)
        if user_row_idx is not None:
            uf = np.asarray(self.als_model.user_factors, dtype=np.float32)[user_row_idx]
        else:
            uf = fold_in_als(self.als_model, x_signal_rows, self.cfg.als_alpha)
        out["als"] = (uf @ self.als_item_factors.T).astype(np.float32)
        out["content"] = profile_scores(
            self.catalog_content, x_signal_rows, col_index=None
        )
        out["pop"] = np.tile(self.pop_n.astype(np.float32), (xb.shape[0], 1))
        return out

    def _assoc_scores(self, xb, xs):
        if self.cfg.assoc_mode == "max":
            return assoc_scores_max(xb, self.assoc_a)
        # sum mode: weight antecedents by signal strength
        return (xs.multiply(1.0 / np.maximum(
            np.asarray(xs.sum(axis=1)), 1e-9)) @ self.assoc_a
        ).toarray().astype(np.float32)

    # Backwards-compatible alias (v1/experiment code set rec.assoc_mode).
    @property
    def assoc_mode(self):
        return self.cfg.assoc_mode

    @assoc_mode.setter
    def assoc_mode(self, value):
        self.cfg.assoc_mode = value

    def blend(self, components: dict[str, np.ndarray]) -> np.ndarray:
        """Percentile-rank fusion + optional quality multiplier."""
        weights = self.cfg.blend_weights
        total_w = sum(weights.values()) or 1.0
        base = None
        for name, w in weights.items():
            if w == 0 or name not in components:
                continue
            pct = percentile_ranks(components[name])
            base = pct * (w / total_w) if base is None else base + pct * (w / total_w)
        if base is None:
            raise ValueError("no components to blend")
        if self.cfg.gamma_quality:
            base = base * (1.0 + self.cfg.gamma_quality * self.quality[None, :])
        return base

    # ------------------------------------------------------------ resolving
    def resolve(self, inputs):
        """Names/ids (list, or dict name->hours) -> ids, hours, unresolved."""
        items = list(inputs.items()) if isinstance(inputs, dict) else [
            (x, None) for x in inputs
        ]
        ids, hours, bad = [], [], []
        lower_names = list(self.name_to_id)
        for x, h in items:
            if isinstance(x, (tuple, list)) and h is None:
                x, h = x
            key = str(x).strip()
            if key in self.id_to_name:
                ids.append(key); hours.append(h)
            elif key.lower() in self.name_to_id:
                ids.append(self.name_to_id[key.lower()]); hours.append(h)
            else:
                m = difflib.get_close_matches(key.lower(), lower_names, n=1, cutoff=0.85)
                if m:
                    ids.append(self.name_to_id[m[0]]); hours.append(h)
                else:
                    bad.append(key)
        return ids, hours, bad

    def _input_rows(self, ids, hours):
        """Build (binary, signal) rows over the catalog from resolved ids."""
        cols, vals = [], []
        for iid, h in zip(ids, hours):
            if iid in self.item2idx:
                cols.append(self.item2idx[iid])
                vals.append(self.default_signal if h is None
                            else math.log1p(60.0 * float(h)))
        n_cols = len(self.item_ids)
        xb = sp.csr_matrix(([1.0] * len(cols), ([0] * len(cols), cols)),
                             shape=(1, n_cols), dtype=np.float32)
        xs = sp.csr_matrix((vals, ([0] * len(cols), cols)),
                             shape=(1, n_cols), dtype=np.float32)
        return xb, xs, cols

    # ------------------------------------------------------------ recommend
    def recommend(self, inputs, top_k: int = 10, include_new: bool = False,
                  explain: bool = True, exclude_ids=()) -> list[dict]:
        self._check_fitted()
        ids, hours, bad = self.resolve(inputs)
        if not ids:
            raise ValueError(f"none of the input games was found: {bad}")
        xb, xs, cols = self._input_rows(ids, hours)
        if cols:
            comps = self.score_components(xb, xs)
            scores = self.blend(comps)[0].copy()
            pcts = {k: percentile_ranks(v)[0] for k, v in comps.items()}
        else:
            # cold start: inputs are known games outside the CF catalog ->
            # rank catalog games by content similarity to the inputs
            rows_all = self._rows_in_content_matrix(ids)
            if not rows_all:
                raise ValueError(f"none of the input games was found: {bad}")
            prof = np.asarray(self.x_content_all[rows_all].mean(axis=0)).ravel()
            scores = np.asarray(self.catalog_content @ prof).ravel().astype(np.float32)
            pcts = {"content": _pct(scores)}
            scores = scores.copy()
        scores[cols] = -np.inf
        for ex in exclude_ids:
            if str(ex) in self.item2idx:
                scores[self.item2idx[str(ex)]] = -np.inf
        top = np.argsort(-scores)[:top_k]
        out = []
        for rank, j in enumerate(top, start=1):
            iid = self.item_ids[j]
            entry = {
                "rank": rank,
                "item_id": iid,
                "app_name": self.id_to_name[iid],
                "score": round(float(scores[j]), 4),
                "components": {k: round(float(v[j]), 3) for k, v in pcts.items()},
                "source": "catalog",
            }
            if explain:
                entry["why"] = self._why(j, cols)
            out.append(entry)

        if include_new and self.new_games is not None and len(self.new_games):
            out = self._merge_new_games(out, ids, hours, top_k)
        if bad:
            for entry in out:
                entry["unresolved_inputs"] = bad
        return out

    def _rows_in_content_matrix(self, ids) -> list[int]:
        """Row indices of resolved ids in the extended content matrix."""
        games_index = {iid: i for i, iid in enumerate(self.games["item_id"])}
        rows = [games_index[i] for i in ids if i in games_index]
        if self.new_games is not None and len(self.new_games):
            extra_pos = {str(a): i for i, a in enumerate(self.new_games["appid"])}
            rows += [len(self.games) + extra_pos[i] for i in ids if i in extra_pos]
        return rows

    def _merge_new_games(self, out, ids, hours, top_k):
        """Interleave post-2016 games scored by content + modern popularity."""
        n_extra = len(self.new_games)
        start = len(self.games)
        cols = self._rows_in_content_matrix(ids)
        if not cols:
            return out
        prof = np.asarray(self.x_content_all[cols].mean(axis=0)).ravel()
        content_all = np.asarray(self.x_content_all @ prof).ravel()
        new_scores = content_all[start:]
        new_scores = np.where(np.isin(
            self.new_games["appid"].astype(str), list(ids)), -np.inf, new_scores)
        pop = np.log1p(
            pd.to_numeric(self.new_games["positive"], errors="coerce").fillna(0).to_numpy()
            + pd.to_numeric(self.new_games["negative"], errors="coerce").fillna(0).to_numpy())
        pop_pct = pop / max(pop.max(), 1e-9)
        content_pct = _pct(new_scores)
        # Cold-start games have no CF components, so blend weights tuned for
        # the catalog do not transfer (the tuned content weight can be 0,
        # which would otherwise rank new games by popularity alone). Use a
        # fixed content-led mix for the modern pool.
        fused_new = 0.7 * content_pct + 0.3 * pop_pct
        n_new = max(top_k // 3, 1)
        order = np.argsort(-fused_new)[:n_new]
        new_entries = [{
            "rank": None,
            "item_id": str(self.new_games["appid"].iat[j]),
            "app_name": str(self.new_games["name"].iat[j]),
            "score": round(float(fused_new[j]), 4),
            "components": {"content": round(float(content_pct[j]), 3)},
            "source": "modern2025-content",
            "why": "newer game (post-2016 catalog): content similarity "
                   "+ modern popularity",
        } for j in order]
        # Scores are not comparable across the CF catalog and the modern
        # pool (catalog percentiles saturate near 1), so reserve slots:
        # interleave one new game after every two catalog games.
        merged, ci, ni = [], 0, 0
        for pos in range(1, top_k + 1):
            if pos % 3 == 2 and ni < len(new_entries):
                merged.append(new_entries[ni]); ni += 1
            elif ci < len(out):
                merged.append(out[ci]); ci += 1
            elif ni < len(new_entries):
                merged.append(new_entries[ni]); ni += 1
        for i, r in enumerate(merged, start=1):
            r["rank"] = i
        return merged[:top_k]

    def _why(self, j: int, owned_cols: list[int]) -> str:
        if not owned_cols:
            return "content similarity"
        best_owned, best_val = None, -np.inf
        for mat in (self.ease_w, self.knn_s, self.assoc_a):
            col = mat[:, j].tocsr()
            lookup = {int(r): float(v) for r, v in zip(col.indices, col.data)}
            for c in owned_cols:
                v = lookup.get(c, 0.0)
                if v > best_val:
                    best_val, best_owned = v, c
        if best_owned is None or best_val <= 0:
            return "similar players also played it"
        owned_name = self.id_to_name[self.item_ids[best_owned]]
        return f"players of {owned_name} also play it"

    def recommend_for_user(self, user_id, top_k: int = 10, explain: bool = True):
        self._check_fitted()
        if user_id not in self.user2idx:
            raise ValueError(f"unknown user_id {user_id!r}; use recommend([...])")
        r = self.user2idx[user_id]
        xb = self.x_binary[r]
        xs = self.x_signal[r]
        comps = self.score_components(xb, xs, user_row_idx=np.array([r]))
        scores = self.blend(comps)[0].copy()
        owned = self.x_binary[r].indices
        scores[owned] = -np.inf
        pcts = {k: percentile_ranks(v)[0] for k, v in comps.items()}
        top = np.argsort(-scores)[:top_k]
        out = []
        for rank, j in enumerate(top, start=1):
            iid = self.item_ids[j]
            entry = {
                "rank": rank,
                "item_id": iid,
                "app_name": self.id_to_name[iid],
                "score": round(float(scores[j]), 4),
                "components": {k: round(float(v[j]), 3) for k, v in pcts.items()},
                "source": "catalog",
            }
            if explain:
                entry["why"] = self._why(int(j), list(owned))
            out.append(entry)
        return out

    def similar_games(self, name_or_id, top_k: int = 10) -> list[dict]:
        """Nearest games by ALS item-factor cosine (content if outside catalog)."""
        self._check_fitted()
        ids, _, bad = self.resolve([name_or_id])
        if not ids:
            raise ValueError(f"not found: {bad}")
        iid = ids[0]
        if iid in self.item2idx:
            j = self.item2idx[iid]
            vec = self.als_item_factors[j]
            sims = self.als_item_factors @ vec / (
                np.linalg.norm(self.als_item_factors, axis=1)
                * max(np.linalg.norm(vec), 1e-9))
            sims[j] = -np.inf
            top = np.argsort(-sims)[:top_k]
            return [{"rank": i + 1, "item_id": self.item_ids[t],
                     "app_name": self.id_to_name[self.item_ids[t]],
                     "similarity": round(float(sims[t]), 4)} for i, t in enumerate(top)]
        # content fallback over extended catalog
        games_index = {x: i for i, x in enumerate(self.games["item_id"])}
        if iid in games_index:
            row = games_index[iid]
        else:
            row = len(self.games) + int(np.where(
                self.new_games["appid"].astype(str) == iid)[0][0])
        sims = np.asarray(self.x_content_all @ self.x_content_all[row].T).ravel()
        sims[row] = -np.inf
        all_ids = list(self.games["item_id"]) + (
            list(self.new_games["appid"].astype(str)) if self.new_games is not None else [])
        top = np.argsort(-sims)[:top_k]
        return [{"rank": i + 1, "item_id": str(all_ids[t]),
                 "app_name": self.id_to_name[str(all_ids[t])],
                 "similarity": round(float(sims[t]), 4)} for i, t in enumerate(top)]

    def _check_fitted(self):
        if not self.fitted:
            raise RuntimeError("model is not fitted; call .fit(...) first")

    # ------------------------------------------------------------ persistence
    def save(self, folder: str | Path):
        self._check_fitted()
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        sp.save_npz(folder / "ease_w.npz", self.ease_w)
        sp.save_npz(folder / "knn_s.npz", self.knn_s)
        sp.save_npz(folder / "assoc_a.npz", self.assoc_a)
        sp.save_npz(folder / "content.npz", self.x_content_all.tocsr())
        np.savez_compressed(
            folder / "factors.npz",
            als_item_factors=self.als_item_factors,
            als_user_factors=np.asarray(self.als_model.user_factors, dtype=np.float32),
            quality=self.quality, pop_n=self.pop_n,
        )
        with open(folder / "vectorizers.pkl", "wb") as f:
            pickle.dump({"tag": self.tag_vec, "desc": self.desc_vec}, f)
        catalog = self.games.set_index("item_id").reindex(self.item_ids).reset_index()
        catalog.to_csv(folder / "catalog.csv", index=False)
        self.games.to_csv(folder / "games.csv", index=False)
        if self.new_games is not None:
            self.new_games.to_csv(folder / "new_games.csv", index=False)
        meta = {
            "config": self.cfg.to_dict(),
            "assoc_mode": self.cfg.assoc_mode,
            "item_ids": self.item_ids,
            "user_ids": [str(u) for u in self.user_ids],
            "default_signal": self.default_signal,
            "content_col": self.content_col.tolist(),
        }
        (folder / "model.json").write_text(json.dumps(meta), encoding="utf-8")
        print(f"model saved to {folder.resolve()}")

    @classmethod
    def load(cls, folder: str | Path) -> "SteamRecommender":
        folder = Path(folder)
        meta = json.loads((folder / "model.json").read_text(encoding="utf-8"))
        games = pd.read_csv(folder / "games.csv", dtype={"item_id": str},
                            keep_default_na=False)
        new_games = None
        if (folder / "new_games.csv").exists():
            new_games = pd.read_csv(folder / "new_games.csv",
                                    dtype={"appid": str}, keep_default_na=False)
        rec = cls.__new__(cls)
        rec.cfg = RecommenderConfig.from_dict(meta["config"])
        rec._assoc_mode = meta.get("assoc_mode", "sum")
        rec.games = games
        rec.games["item_id"] = rec.games["item_id"].astype(str)
        rec.new_games = new_games
        rec.id_to_name = dict(zip(rec.games["item_id"], rec.games["app_name"]))
        rec.name_to_id = {}
        if new_games is not None:
            for appid, name in zip(new_games["appid"].astype(str), new_games["name"]):
                rec.id_to_name.setdefault(str(appid), name)
        for iid, name in rec.id_to_name.items():
            rec.name_to_id.setdefault(str(name).lower(), iid)
        rec.item_ids = [str(i) for i in meta["item_ids"]]
        rec.item2idx = {i: j for j, i in enumerate(rec.item_ids)}
        rec.user_ids = [str(u) for u in meta["user_ids"]]
        rec.user2idx = {u: i for i, u in enumerate(rec.user_ids)}
        rec.default_signal = float(meta["default_signal"])
        rec.content_col = np.array(meta["content_col"], dtype=int)
        with open(folder / "vectorizers.pkl", "rb") as f:
            vecs = pickle.load(f)
        rec.tag_vec, rec.desc_vec = vecs["tag"], vecs["desc"]
        rec.x_content_all = sp.load_npz(folder / "content.npz").tocsr()
        rec.catalog_content = rec.x_content_all[rec.content_col]
        rec.ease_w = sp.load_npz(folder / "ease_w.npz").tocsr()
        rec.knn_s = sp.load_npz(folder / "knn_s.npz").tocsr()
        rec.assoc_a = sp.load_npz(folder / "assoc_a.npz").tocsr()

        class _ALSStub:  # minimal stand-in exposing factors for scoring
            pass

        fac = np.load(folder / "factors.npz")
        stub = _ALSStub()
        stub.item_factors = fac["als_item_factors"]
        stub.user_factors = fac["als_user_factors"]
        stub.regularization = rec.cfg.als_regularization
        rec.als_model = stub
        rec.als_item_factors = fac["als_item_factors"]
        rec.quality = fac["quality"]
        rec.pop_n = fac["pop_n"]
        rec.pop_counts = np.exp(rec.pop_n * np.log1p(rec.pop_n.max()))  # unused proxy
        rec.fitted = True
        return rec


def _pct(values: np.ndarray) -> np.ndarray:
    order = np.argsort(np.argsort(values))
    return order / max(len(values) - 1, 1)


def load_recommender(folder: str | Path) -> SteamRecommender:
    return SteamRecommender.load(folder)
