"""Content vectors: TF-IDF over structured tags + (optional) descriptions.

Two blocks, each L2-normalized, are concatenated with a weight and the
result renormalized per game:

1. **tag block** -- tokens are genres+tags (from the 2016 catalog), specs,
   developer and publisher (prefixed ``dev:``/``pub:``/``spec:`` so the
   vectorizer treats lists as pre-tokenized).
2. **description block** -- word TF-IDF (1-2 grams) over the modern 2025
   ``short_description`` when available. Games without a modern entry simply
   have a zero description block; renormalization keeps them comparable.

Content is the only signal available for post-2016 games, so its quality
determines cold-start behavior (see docs/MODEL.md).
"""

from __future__ import annotations

import re

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def _identity(tokens):
    """Analyzer for pre-tokenized docs. Module-level (not a lambda) so the
    fitted vectorizer can be pickled with the model artifacts."""
    return tokens


def _slug(text) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


def _as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    return [str(value)]


def tag_tokens(row) -> list[str]:
    tokens = [str(t).lower() for t in _as_list(row.get("tags_genres"))]
    tokens += ["spec:" + _slug(s) for s in _as_list(row.get("specs"))]
    for col, prefix in (("developer", "dev:"), ("publisher", "pub:")):
        val = row.get(col)
        if val and str(val).strip():
            tokens.append(prefix + _slug(val))
    for col in ("genres", "categories"):
        tokens += ["mod:" + _slug(t) for t in _as_list(row.get(col)) if str(t).strip()]
    return tokens


def build_content(games, cfg=None, extra_games=None):
    """Fit TF-IDF on ``games`` (+ optional extra rows, e.g. modern-only games).

    Returns (tag_vectorizer, desc_vectorizer_or_None, X csr) where rows of X
    follow ``games`` order followed by ``extra_games`` order.
    """
    import pandas as pd  # local to keep annotation simple

    frames = [games]
    if extra_games is not None and len(extra_games):
        frames.append(extra_games)
    all_games = pd.concat(frames, ignore_index=True) if len(frames) > 1 else games

    docs = [tag_tokens(row) for _, row in all_games.iterrows()]
    tag_vec = TfidfVectorizer(analyzer=_identity, sublinear_tf=True)
    x_tag = normalize(tag_vec.fit_transform(docs).tocsr())

    desc_vec = None
    blocks = [x_tag]
    if "short_description" in all_games.columns:
        texts = all_games["short_description"].fillna("").astype(str)
        if (texts.str.len() > 0).sum() >= 100:
            desc_vec = TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                max_features=cfg.content_max_desc_features if cfg else 30000,
                sublinear_tf=True,
                min_df=3,
            )
            x_desc = normalize(desc_vec.fit_transform(texts).tocsr())
            w = cfg.content_desc_weight if cfg else 0.7
            blocks.append(x_desc * w)
    x_all = sp.hstack(blocks).tocsr()
    x_all = normalize(x_all)
    return tag_vec, desc_vec, x_all


def profile_scores(x_content: sp.csr_matrix, rows_signal: sp.csr_matrix,
                   col_index: np.ndarray | None = None) -> np.ndarray:
    """Content score per user: signal-weighted mean game vector, then cosine.

    ``col_index`` maps catalog columns to rows of ``x_content`` (identity when
    the content matrix is already in catalog order).
    """
    if col_index is None:
        sub = x_content
    else:
        sub = x_content[col_index]
    weights = rows_signal.copy().astype(np.float32)
    row_sums = np.asarray(weights.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    weights = weights.multiply(1.0 / row_sums[:, None])
    profiles = weights @ sub  # users x features (sparse @ sparse)
    profiles = normalize(profiles.tocsr())
    return (profiles @ x_content.T).toarray().astype(np.float32)
