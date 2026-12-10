"""Data loading and matrix construction.

Two data sources are fused (see ``docs/DATA.md`` for full provenance):

1. **McAuley et al. Steam data** (UCSD, collected ~2016-2017), already cleaned
   by the original preprocessing notebook into ``preTrainedData/``:
   per-user libraries with playtime are the deep collaborative signal
   (68,712 users, 4.24M interactions). This stays the training core because
   no public post-2016 dataset has comparable per-user library depth.
2. **Steam Dataset 2025** (Fountain, Zenodo DOI 10.5281/zenodo.17266923,
   collected Aug-Sep 2025 from the official Steam API): a current catalog of
   239,664 apps. Used only to (a) enrich known games with modern metadata
   (descriptions, genres, categories, review counts) and (b) provide a
   cold-start pool of post-2016 games (Elden Ring, Baldur's Gate 3, ...)
   that the 2016 data cannot know about. Its reviews are a bounded
   first-page helpful sample (avg ~9/app), so they are *not* used as
   collaborative training rows.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

# --------------------------------------------------------------------------
# 1. McAuley-derived preprocessed files (games / interactions / test split)
# --------------------------------------------------------------------------


def load_games(preprocessed_dir: str | Path) -> pd.DataFrame:
    path = Path(preprocessed_dir) / "games.json"
    with open(path, encoding="utf-8") as f:
        return pd.DataFrame(json.load(f))


def load_interactions(preprocessed_dir: str | Path) -> pd.DataFrame:
    path = Path(preprocessed_dir) / "interactions.json"
    with open(path, encoding="utf-8") as f:
        df = pd.DataFrame(json.load(f))
    df["item_id"] = df["item_id"].astype(str)
    return df


def load_test_items(preprocessed_dir: str | Path) -> dict:
    path = Path(preprocessed_dir) / "test_items.json"
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return {str(u): [str(i) for i in items] for u, items in raw.items()}


# --------------------------------------------------------------------------
# 2. Signal + matrices
# --------------------------------------------------------------------------


def positive_frame(interactions: pd.DataFrame, catalog: set[str] | None = None,
                   beta: float = 0.5) -> pd.DataFrame:
    """Played rows as (user_id, item_id, signal), review-adjusted.

    signal = playtime_log * clip(1 + beta * review_weight, 0, None)
    Rows with signal == 0 (incl. strong down-votes) are dropped: unseen and
    disliked are different things, and owned-but-unplayed must not be
    treated as negative feedback (see docs/MODEL.md).
    """
    df = interactions[interactions["played"]].copy()
    if catalog is not None:
        df = df[df["item_id"].isin(catalog)]
    rw = df["review_weight"].fillna(0.0)
    df["signal"] = df["playtime_log"] * (1.0 + beta * rw).clip(lower=0.0)
    df = df[df["signal"] > 0]
    return df[["user_id", "item_id", "signal"]].reset_index(drop=True)


def catalog_from_train(interactions_train: pd.DataFrame,
                       min_owners: int = 5) -> list[str]:
    """Games played by at least ``min_owners`` distinct train users."""
    played = interactions_train[interactions_train["played"]]
    counts = played.groupby("item_id")["user_id"].nunique()
    return sorted(counts[counts >= min_owners].index.astype(str))


def build_matrices(pos: pd.DataFrame, item_ids: list[str]):
    """Return (user_ids, X_signal csr, X_binary csr) aligned to ``item_ids``."""
    user_ids = sorted(pos["user_id"].unique())
    user2idx = {u: i for i, u in enumerate(user_ids)}
    item2idx = {i: j for j, i in enumerate(item_ids)}
    rows = pos["user_id"].map(user2idx).to_numpy()
    cols = pos["item_id"].map(item2idx).to_numpy()
    vals = pos["signal"].to_numpy(dtype=np.float32)
    shape = (len(user_ids), len(item_ids))
    x_signal = sp.csr_matrix((vals, (rows, cols)), shape=shape)
    x_binary = sp.csr_matrix(
        (np.ones(len(vals), dtype=np.float32), (rows, cols)), shape=shape
    )
    x_binary.data[:] = 1.0
    return user_ids, x_signal, x_binary


def make_validation_split(interactions_train: pd.DataFrame, item_ids: list[str],
                          seed: int = 42, min_played: int = 4):
    """Hold out one played catalog game per eligible user -> validation.

    Returns (train2_df, val_items) where val_items maps user_id -> item_id.
    The held-out row is *removed* from train2, so tuning on val_items never
    leaks into the models being tuned. The original test split is untouched.
    """
    rng = np.random.default_rng(seed)
    catalog = set(item_ids)
    played = interactions_train[
        interactions_train["played"] & interactions_train["item_id"].isin(catalog)
    ]
    val_items: dict[str, str] = {}
    drop_index = []
    for user, grp in played.groupby("user_id"):
        if len(grp) < min_played:
            continue
        pick = grp.iloc[rng.integers(len(grp))]
        val_items[str(user)] = str(pick["item_id"])
        drop_index.append(pick.name)
    train2 = interactions_train.drop(index=drop_index).copy()
    return train2, val_items


# --------------------------------------------------------------------------
# 3. Modern 2025 catalog (Steam Dataset 2025, Zenodo CSV package)
# --------------------------------------------------------------------------


def _read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path, low_memory=False)
    except Exception:
        return None


def load_modern_catalog(modern_dir: str | Path) -> pd.DataFrame | None:
    """Load the Zenodo CSV package export, if downloaded.

    Expected layout (see scripts/fetch_modern_data.py): a directory with
    ``applications.csv`` and optionally junction tables
    ``application_genres.csv`` / ``application_categories.csv`` or a single
    combined ``games.csv``. Returns one row per app with columns:
    appid (str), name, type, release_date, short_description, genres (list),
    categories (list), positive, negative, price_final. ``None`` if absent.
    """
    modern_dir = Path(modern_dir)
    # The Zenodo zip extracts to a nested steam_dataset_2025_csv/ folder.
    apps_path = None
    for cand in modern_dir.rglob("applications.csv"):
        apps_path = cand
        break
    if apps_path is None:
        for cand in ("games.csv", "apps.csv"):
            if (modern_dir / cand).exists():
                apps_path = modern_dir / cand
                break
    if apps_path is None:
        return None
    modern_dir = apps_path.parent
    apps = _read_csv(apps_path)
    if apps is None:
        return None

    app_col = next((c for c in ("appid", "app_id", "id") if c in apps.columns), None)
    if app_col is None:
        return None
    out = pd.DataFrame()
    out["appid"] = apps[app_col].astype("Int64").astype(str)
    for src, dst in [
        ("name", "name"),
        ("type", "type"),
        ("release_date", "release_date"),
        ("short_description", "short_description"),
        ("detailed_description", "detailed_description"),
    ]:
        out[dst] = apps[src] if src in apps.columns else ""
    for src, dst in [("positive", "positive"), ("negative", "negative")]:
        out[dst] = pd.to_numeric(apps[src], errors="coerce") if src in apps.columns else np.nan
    # The 2025 CSV export has a single recommendations_total instead of +/-.
    if out["positive"].isna().all() and "recommendations_total" in apps.columns:
        out["positive"] = pd.to_numeric(apps["recommendations_total"], errors="coerce")
        out["negative"] = 0.0
    for src, dst in [("mat_final_price", "price_final"), ("final_price", "price_final")]:
        if src in apps.columns:
            out[dst] = pd.to_numeric(apps[src], errors="coerce")
            break
    else:
        out["price_final"] = np.nan

    # Junction tables. The 2025 export stores (appid, genre_id) pairs plus a
    # small lookup table genres.csv (id, name); other exports embed labels
    # directly. Support both shapes.
    def junction(fname: str, label_cols: tuple[str, ...],
                 lookup_file: str | None = None) -> dict[str, list[str]]:
        df = _read_csv(modern_dir / fname)
        if df is None:
            return {}
        idc = next((c for c in ("appid", "app_id") if c in df.columns), None)
        lab = next((c for c in label_cols if c in df.columns), None)
        if idc is None:
            return {}
        if lab is None:
            # ID junction: resolve through the lookup table.
            id_col = next((c for c in df.columns if c.endswith("_id")), None)
            lookup = _read_csv(modern_dir / lookup_file) if lookup_file else None
            if id_col is None or lookup is None:
                return {}
            lab_col = next((c for c in ("name", "description") if c in lookup.columns), None)
            id_key = next((c for c in ("id", id_col) if c in lookup.columns), None)
            if lab_col is None or id_key is None:
                return {}
            mapping = dict(zip(lookup[id_key].astype(str), lookup[lab_col].astype(str)))
            df = df.assign(_label=df[id_col].astype(str).map(mapping))
            lab = "_label"
            df = df.dropna(subset=["_label"])
        grouped: dict[str, list[str]] = {}
        for appid, label in zip(df[idc].astype(str), df[lab].astype(str)):
            grouped.setdefault(appid, []).append(label)
        return grouped

    genres = junction("application_genres.csv",
                      ("genre_description", "genre", "description"), "genres.csv")
    categories = junction(
        "application_categories.csv",
        ("category_description", "category", "description"), "categories.csv")
    # Some exports embed list-like strings directly on the apps table;
    # junction tables win when present, embedded values are the fallback.
    for col, mapping in (("genres", genres), ("categories", categories)):
        if mapping:
            out[col] = [mapping.get(a, []) for a in out["appid"]]
        elif col in apps.columns:
            def _parse(v):
                if isinstance(v, (list, tuple)):
                    return [str(x) for x in v]
                return str(v).strip("[]").split(",") if v and str(v) != "nan" else []
            out[col] = [_parse(v) for v in apps[col]]
        else:
            out[col] = [[] for _ in range(len(out))]
    if "description" in apps.columns and (out["short_description"] == "").all():
        out["short_description"] = apps["description"].fillna("")
    return out


def merge_modern(games: pd.DataFrame, modern: pd.DataFrame | None):
    """Enrich games with modern metadata; split out the cold-start pool.

    Returns (enriched_games, new_games) where new_games are modern games
    (released >= 2017, type game/tool with text) absent from the 2016
    catalog -- recommendable by content only.
    """
    if modern is None:
        return games, None
    m = modern.copy()
    m["release_year"] = pd.to_datetime(m["release_date"], errors="coerce").dt.year

    known = set(games["item_id"].astype(str))
    enriched = games.merge(
        m[["appid", "short_description", "genres", "categories", "positive",
           "negative", "release_year"]].rename(columns={"appid": "item_id"}),
        on="item_id", how="left",
    )
    new_mask = (
        ~m["appid"].isin(known)
        & (m["release_year"] >= 2017)
        & m["type"].astype(str).str.lower().isin(["game"])
    )
    new_games = m[new_mask].copy()
    new_games = new_games[
        (new_games["short_description"].fillna("").str.len() > 0)
        | (new_games["genres"].apply(len) > 0)
    ]
    return enriched, new_games.reset_index(drop=True)
