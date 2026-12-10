"""Unsupervised component models. Pure numpy/scipy scikit-learn stack.

Each trainer returns objects whose ``score`` operation is a sparse matmul
(or a factor product for ALS), so a batch of users is scored at once:

    scores(user_rows) ~= X @ W        (users x games)

* EASE^R        -- closed-form linear autoencoder (Steck 2019)
* implicit ALS  -- Hu et al. confidence-weighted factorization (`implicit`)
* item-kNN      -- cosine item similarity with shrinkage, top-k sparsified
* association   -- directed smoothed confidence conf(a->b), the pair-rule
                   special case of FP-Growth scoring, via sparse co-occurrence
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # implicit warns otherwise

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def topk_per_column(mat: sp.csr_matrix, k: int) -> sp.csr_matrix:
    """Keep only the k largest entries in each column (CSC-wise)."""
    if k <= 0:
        return mat.tocsr()
    csc = mat.tocsc()
    rows, cols, data = [], [], []
    for j in range(csc.shape[1]):
        s, e = csc.indptr[j], csc.indptr[j + 1]
        if e - s <= k:
            rows.extend(csc.indices[s:e]); cols.extend([j] * (e - s)); data.extend(csc.data[s:e])
        else:
            keep = np.argpartition(-csc.data[s:e], k)[:k]
            rows.extend(csc.indices[s:e][keep]); cols.extend([j] * k); data.extend(csc.data[s:e][keep])
    return sp.csr_matrix((data, (rows, cols)), shape=mat.shape)


def topk_per_row(mat: sp.csr_matrix, k: int) -> sp.csr_matrix:
    if k <= 0:
        return mat.tocsr()
    csr = mat.tocsr()
    rows, cols, data = [], [], []
    for i in range(csr.shape[0]):
        s, e = csr.indptr[i], csr.indptr[i + 1]
        if e - s <= k:
            rows.extend([i] * (e - s)); cols.extend(csr.indices[s:e]); data.extend(csr.data[s:e])
        else:
            keep = np.argpartition(-csr.data[s:e], k)[:k]
            rows.extend([i] * k); cols.extend(csr.indices[s:e][keep]); data.extend(csr.data[s:e][keep])
    return sp.csr_matrix((data, (rows, cols)), shape=mat.shape)


# ---------------------------------------------------------------------------
# EASE^R
# ---------------------------------------------------------------------------


def train_ease(x_binary: sp.csr_matrix, lam: float = 500.0,
               topk: int = 100) -> sp.csr_matrix:
    """W = argmin ||X - XW||^2 + lam||W||^2  s.t. diag(W)=0 (closed form).

    G = X^T X + lam I ;  P = G^-1 ;  W = -P / diag(P) with zero diagonal.
    Solved with a Cholesky factor instead of an explicit inverse.
    The result is sparsified to the top-``topk`` sources per target game,
    which keeps scoring fast and (verified on validation) costs ~nothing.
    """
    n_items = x_binary.shape[1]
    gram = (x_binary.T @ x_binary).toarray().astype(np.float64)
    gram[np.diag_indices_from(gram)] += lam
    factor = cho_factor(gram)
    p = cho_solve(factor, np.eye(n_items))
    diag_p = np.diag(p).copy()
    w = -p / diag_p[np.newaxis, :]
    np.fill_diagonal(w, 0.0)
    w_sp = sp.csr_matrix(w.astype(np.float32))
    del gram, p, w
    return topk_per_column(w_sp, topk) if topk else w_sp


# ---------------------------------------------------------------------------
# implicit ALS
# ---------------------------------------------------------------------------


def confidence_matrix(x_signal: sp.csr_matrix, alpha: float) -> sp.csr_matrix:
    """c = 1 + alpha * signal on observed cells (implicit-lib convention)."""
    m = x_signal.tocsr().astype(np.float64).copy()
    m.data = 1.0 + alpha * m.data
    return m


def train_als(x_signal: sp.csr_matrix, alpha: float = 10.0, factors: int = 128,
              regularization: float = 0.1, iterations: int = 25, seed: int = 42):
    """Fit AlternatingLeastSquares from `implicit` on confidence values."""
    from implicit.als import AlternatingLeastSquares

    model = AlternatingLeastSquares(
        factors=factors,
        regularization=regularization,
        iterations=iterations,
        random_state=seed,
        calculate_training_loss=False,
    )
    model.fit(confidence_matrix(x_signal, alpha), show_progress=False)
    return model


def fold_in_als(model, x_signal_rows: sp.csr_matrix, alpha: float) -> np.ndarray:
    """User factors for arbitrary play-lists (new users at predict time)."""
    conf = confidence_matrix(x_signal_rows, alpha)
    try:
        return np.asarray(model.recalculate_user(conf), dtype=np.float32)
    except Exception:
        # Fallback: exact Hu et al. solve with item factors fixed.
        y = np.asarray(model.item_factors, dtype=np.float64)
        reg = float(getattr(model, "regularization", 0.1))
        yty = y.T @ y + reg * np.eye(y.shape[1])
        out = np.zeros((conf.shape[0], y.shape[1]))
        c = conf.tocsr()
        for r in range(c.shape[0]):
            s, e = c.indptr[r], c.indptr[r + 1]
            if s == e:
                continue
            fu = y[c.indices[s:e]]
            c1 = c.data[s:e] - 1.0
            a = yty + (fu.T * c1) @ fu
            out[r] = np.linalg.solve(a, fu.T @ c.data[s:e])
        return out.astype(np.float32)


# ---------------------------------------------------------------------------
# item-kNN (cosine + shrinkage)
# ---------------------------------------------------------------------------


def train_item_knn(x_binary: sp.csr_matrix, shrink: float = 50.0,
                   topk: int = 100) -> sp.csr_matrix:
    """S = cosine(item vectors) * C / (C + shrink), diag 0, top-k per column."""
    co = (x_binary.T @ x_binary).tocoo().astype(np.float64)
    counts = np.asarray(x_binary.sum(axis=0)).ravel()
    denom = np.sqrt(counts[co.row] * counts[co.col])
    denom[denom == 0] = 1.0
    vals = (co.data / denom) * (co.data / (co.data + shrink))
    vals[co.row == co.col] = 0.0
    shrunk = sp.csr_matrix((vals, (co.row, co.col)), shape=co.shape)
    shrunk.eliminate_zeros()
    return topk_per_column(shrunk.astype(np.float32), topk)


# ---------------------------------------------------------------------------
# association rules (directed smoothed confidence)
# ---------------------------------------------------------------------------


def train_assoc(x_binary: sp.csr_matrix, shrink_m: float = 50.0, topk: int = 100,
                min_lift: float = 1.0) -> sp.csr_matrix:
    """A[a, b] = smoothed conf(a -> b) = (C_ab + m * P(b)) / (cnt_a + m).

    This is the scoring core of the old FP-Growth notebook (single-game
    antecedents), computed exactly with sparse co-occurrence instead of
    enumerating baskets in Python. Rules are kept only when the raw
    confidence beats ``min_lift * P(b)`` (i.e. lift >= min_lift), the
    diagonal is zeroed, and each antecedent keeps its top-k consequents.
    """
    n_users = x_binary.shape[0]
    co = (x_binary.T @ x_binary).tocoo().astype(np.float64)  # co[a,b]
    counts = np.asarray(x_binary.sum(axis=0)).ravel()
    p_b = counts / max(n_users, 1)
    cnt_a = np.maximum(counts[co.row], 1.0)
    raw_conf = co.data / cnt_a
    lift = raw_conf / np.maximum(p_b[co.col], 1e-12)
    vals = (co.data + shrink_m * p_b[co.col]) / (cnt_a + shrink_m)
    vals[(lift < min_lift) | (co.row == co.col)] = 0.0
    smoothed = sp.csr_matrix((vals, (co.row, co.col)), shape=co.shape)
    smoothed.eliminate_zeros()
    return topk_per_row(smoothed.astype(np.float32), topk)


def assoc_scores_max(x_binary_rows: sp.csr_matrix, assoc: sp.csr_matrix,
                     out: np.ndarray | None = None) -> np.ndarray:
    """Alternative association scoring: max conf over owned antecedents.

    Matches the original notebook's rule-firing semantics better than the
    sum in ``X @ A``. Kept as a switchable variant; the validation
    experiment decides which ships as `assoc`.
    """
    n = x_binary_rows.shape[0]
    n_items = assoc.shape[1]
    if out is None:
        out = np.zeros((n, n_items), dtype=np.float32)
    a = assoc.tocsr()
    x = x_binary_rows.tocsr()
    for r in range(n):
        s, e = x.indptr[r], x.indptr[r + 1]
        if s == e:
            continue
        row = out[r]
        for item in x.indices[s:e]:
            ss, ee = a.indptr[item], a.indptr[item + 1]
            cols, vals = a.indices[ss:ee], a.data[ss:ee]
            if cols.size:
                np.maximum.at(row, cols, vals)
    return out
