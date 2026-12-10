# Model design (v2)

Unsupervised hybrid: every component learns structure from the interaction
matrix / catalog alone. No labels, no gradients through neural nets — the
heaviest computation is one Cholesky factorization and sparse matmuls.

## Signal

From the preprocessed interactions (train split only, leakage-safe):

```
played        := playtime_forever >= 30 min
signal(u,i)   := log1p(playtime_minutes) * clip(1 + beta * review_weight, 0, None)
review_weight := sign(recommend) * (0.5 + 0.5 * WilsonLB(helpful_yes, helpful_total))
```

Defaults `beta = 0.5`. Owned-but-unplayed (<30 min) and signal-cancelled
rows are dropped, never treated as negative feedback. Catalog = games
played by ≥5 distinct train users (**5,868 games**; 63,626 users with
signal > 0 in train). Matrices: binary `X` (presence) and signal `S`.

## Components (all score a batch of users as sparse matmuls / factor products)

| Component | Model | Score(u, ·) | Key hyper-parameters |
|---|---|---|---|
| `ease` | EASE^R (Steck 2019): `W = -P/diag(P)`, `P = (XᵀX + λI)⁻¹`, `diag(W)=0`, via Cholesky; top-100 sources/target kept | `X_u @ W` | λ |
| `als` | implicit ALS (Hu et al.): preference 1 on observed, confidence `c = 1 + α·signal`; trained with the `implicit` library (CG) | `x_u @ Yᵀ`, new users by fold-in (`recalculate_user`, exact Hu solve fallback) | factors k, regularization, iterations, α |
| `knn` | item–item cosine on binary columns × shrinkage `C/(C+s)`, diag 0, top-100/target | `X_u @ S` | shrink s |
| `assoc` | directed smoothed confidence `conf(a→b) = (C_ab + m·P(b))/(cnt_a + m)`, kept only if raw lift ≥ 1, diag 0, top-100/antecedent. Exact sparse form of the v1 FP-Growth pair rules (no mlxtend, no basket enumeration) | signal-weighted sum over owned antecedents; `max` variant also implemented and compared on validation | smoothing m |
| `content` | TF-IDF: pre-tokenized tags/genres/specs/dev/publisher tokens (+ modern `mod:` genres/categories) ⊕ word 1–2-gram TF-IDF over modern short descriptions (weight 0.7), each block L2-normalized | cosine(user profile = signal-weighted mean of played game vectors, game) | desc weight, max features |
| `pop` | log owner count, normalized | prior + deterministic tie-break | weight in blend |

`quality(game)` (optional multiplier) = mean of sentiment, metascore and
mean review weight, rescaled to [0,1]; modern review counts can extend it.

## Fusion

Scores live on incompatible scales, so each component is converted to a
**percentile rank over the catalog** per user, then blended:

```
base(u,i)  = Σ_k w_k · pct_k(u,i) / Σ_k w_k
final(u,i) = base(u,i) · (1 + γ · quality(i))
```

Weights `w` and `γ` are tuned by hill-climbing weight transfers
(`evaluate.blend_search`: start from every single-component corner plus
random restarts, repeatedly move weight between components while validation
HR@10 improves) on the **validation** split — see protocol below. (An
earlier Dirichlet random search over the simplex never sampled near-corner
weights and produced a blend *worse than its best component* on validation;
the corner-start hill-climb exists because of that failure — see
`scripts/tune_blend.py`.) Owned
and input games are masked to −∞ at predict time. Cold-start games
(post-2016 pool) compete with `content` percentile + modern-popularity
proxy substituted for the CF components (`include_new=True`, off by
default and never used in evaluation).

## Predicting for new users (changed API)

v1 predicted *inside the training notebook* from a fitted `HybridRecommender`
with DataFrame output. v2 is a package class + CLI:

```python
rec.recommend(["Counter-Strike", "Dota 2"])                 # names or ids
rec.recommend({"Elden Ring": 120, "Hades": 30})             # name -> hours
rec.recommend([...], top_k=10, include_new=True)            # + post-2016 pool
rec.recommend_for_user(user_id)                             # known train user
rec.similar_games("Portal 2")                               # ALS cosine / content
```

Resolution: exact id → case-insensitive name → difflib fuzzy (cutoff 0.85).
Unresolved names are reported, not silently dropped. A play-list with no
catalog games falls back to pure content ranking over known games.
Each hit carries per-component percentiles and a `why` naming the owned
game with the largest EASE/kNN/association contribution.

## Evaluation protocol

- **Test (v1-fixed):** the preprocessing split — one played game held out
  per user (60,961 users). Untouched until the final step of
  `scripts/experiment.py`.
- **Validation (new):** one played catalog game held out per eligible
  train user (≥4 played), seed 42, removed from the tuning train set.
  All grids (EASE λ, ALS factors/regularization/α/exact-vs-CG; kNN shrink;
  assoc m; EASE-on-signal variant) and the blend search use a 4,000-user
  validation subset with models trained on train-minus-val.
- Final model refit on the full train split with the chosen config, then
  evaluated once on all eligible test users.
- Metrics: HR@K, NDCG@K (K = 10, 20), coverage@10. Ties broken by
  popularity epsilon. Candidate set = catalog minus the user's train games.

Caveats: comparing v1 vs v2 test numbers is *approximately* apples-to-
apples (same split/catalog definition) but eligible-user sets can differ
by a handful of users; the experiment JSON records exact counts.
Random (not temporal) hold-out is optimistic for a production setting —
it is kept for comparability with v1 and the literature protocol.

## Results

## Results (fill from `results/experiment_results.json`)

**Validation** (4,000-user subset, models trained on train-minus-val;
HR@10): EASE 0.3332 · item-kNN 0.2807 · association-max 0.2742 ·
association-sum 0.2480 · ALS (best grid: f64, reg 0.05, α=10, CG) 0.2372 ·
popularity 0.2175 · content 0.0843 · EASE-on-signal 0.2492.
Grids: EASE λ ∈ {200, 500, 1500} flat at 500+ (λ=500 shipped);
ALS α=40 and larger factors/regularization variants all worse;
exact-solve ALS ≈ CG (0.2295 vs 0.2372 for the same config).
Hill-climbing blend over {ease, ease_sig, als, knn, assoc, assoc_max,
content, pop} selected **ease 0.9 + als 0.1, γ = 0** (validation HR@10
≈0.3362, approximate fast-rank metric during search) — every start
converged to an EASE-dominant corner.

**Test** (one-shot, 60,902 eligible users, final model refit on full train):

| Model | HR@10 | NDCG@10 | HR@20 | NDCG@20 | Coverage@10 |
|---|---|---|---|---|---|
| Popularity | 0.2449 | 0.1537 | 0.3247 | 0.1737 | 0.0112 |
| v1 hybrid (reference) | 0.3233 | 0.2076 | 0.4163 | 0.2311 | 0.0324 |
| ALS only (v2 config f128 in first run) | 0.2233 | 0.1243 | 0.3114 | 0.1465 | 0.2766 |
| Association-sum only | 0.2715 | 0.1687 | 0.3571 | 0.1903 | 0.0240 |
| EASE only | 0.3538 | 0.2212 | 0.4570 | 0.2472 | 0.1887 |
| **v2 blend (shipped)** | **0.3508** | **0.2192** | **0.4544** | **0.2453** | **0.1996** |

Honest reading: **EASE alone is essentially tied with the shipped blend**
(validation +0.003 for the blend, test −0.003 — both within noise).
EASE is the single biggest win over v1 (+0.03 HR@10 over the old hybrid,
~6× the catalog coverage). The 10% ALS weight costs nothing measurable
and adds coverage/diversity; pure-EASE is available by setting
`blend_weights = {"ease": 1.0}` and refitting. The cold-start modern pool
(`include_new`) is a predict-time heuristic (content percentile +
popularity, reserved slots) and is **not** part of these numbers — its
ranking quality is unvalidated and popularity-leaning; treat it as a
discovery aid, not a scored model.

Reference (v1, old notebook run, `preTrainedData/model/results.json`):

| Model | HR@10 | NDCG@10 | HR@20 | Coverage@10 |
|---|---|---|---|---|
| Popularity | 0.2543 | 0.1619 | 0.3410 | 0.0109 |
| Content only | 0.0713 | 0.0361 | 0.1100 | 0.1738 |
| Association only (α=0) | 0.3147 | 0.2029 | 0.4020 | 0.0223 |
| ALS only (α=1, hand-written) | 0.2727 | 0.1484 | 0.3827 | 0.1587 |
| v1 hybrid (α=0.3, γ=0) | 0.3233 | 0.2076 | 0.4163 | 0.0324 |

> `RecommenderConfig` defaults in code are *starting points*; the shipped
> model's tuned values (blend ease 0.9 / als 0.1 with ALS f64/reg 0.05/α10,
> γ=0) are recorded in the saved `model.json` and in
> `results/experiment_results.json` under `revision`.

## Artifacts (`artifacts/model_v2/`, git-ignored, regenerated by training)

| File | Content |
|---|---|
| `model.json` | full config (hyper-parameters + blend weights), item/user ids, assoc mode |
| `factors.npz` | ALS item/user factors, quality, popularity |
| `ease_w.npz`, `knn_s.npz`, `assoc_a.npz` | sparse CSRs (scipy `save_npz`) |
| `content.npz`, `vectorizers.pkl` | extended TF-IDF matrix (catalog + modern pool) and fitted vectorizers |
| `catalog.csv`, `games.csv`, `new_games.csv` | names/metadata for the three game universes |

`load_recommender(path)` restores a fitted `SteamRecommender` without
retraining (ALS fold-in then uses the exact-solve fallback on stored
factors). Note: unpickling `vectorizers.pkl` requires the same
scikit-learn major version family as training.

## Risks / limitations

| Risk | Handling |
|---|---|
| Popularity bias (coverage collapse) | `pop` weight is in the tuned blend; coverage@10 reported for every model; content component restores tail coverage |
| CF overfits popular co-play | shrunk cosine / smoothed confidence / EASE ridge; grids selected on validation, not test |
| 2016-era taste drift | content enriched with 2025 descriptions; post-2016 pool at predict time only, clearly labeled `modern2025-content` |
| Review sample bias (2025 reviews) | not used as CF rows (see DATA.md) |
| Cold user (<2 known games) | content-only ranking over resolved games; unresolved names reported |
| Scalability | catalog capped by min-owners; all scoring is sparse matmul; EASE Gram is items² (≈5.9k² here) — revisit with item sampling if catalog grows 10× |
