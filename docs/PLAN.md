# Steam Game Recommender: Full Plan

> **Superseded by v2.** This was the v1 (notebook) plan: hand-written ALS +
> FP-Growth pair rules, min-max blend. The shipped model is the package in
> `src/steam_recommender/` — see [`MODEL.md`](MODEL.md) for the design and
> [`DATA.md`](DATA.md) for the fused 2025 catalog. Kept for history; the
> preprocessing outputs described here are still the input stage.

**Goal:** given a list of games a user played, return a ranked list of games to play next.
**Type:** unsupervised (association rules + matrix factorization), no clustering, no labels.
**Final score:** `Score(u,i) = α · ALS_norm(u,i) + (1 − α) · Assoc_norm(u,i)`, then a small quality boost.

---

## 1. Starting values for the parameters

| Parameter | Start value | Search range | Why |
|---|---|---|---|
| `α_c` (confidence scale) | **10** | 5, 10, 20, 40 | The signal is `log1p(minutes)` (about 3.4 for 30 min, 8.5 for 80 h). With `c = 1 + α_c·signal`, 10 gives a confidence between about 35 and 85 for played games, against 1 for the unknown cells. The original ALS paper uses 40 on raw counts, but log-scaled values are much smaller. |
| `β` (review influence) | **0.5** | 0, 0.25, 0.5, 1 | A strong review changes the signal by at most ±50%. Only a small share of cells have reviews, so a gentle value is safer. `β = 0` is the ablation "reviews ignored". |
| `γ` (quality boost) | **0.1** | 0, 0.1, 0.2, 0.3 | `Final = Base · (1 + γ · quality)`. It only breaks ties and nudges good games up. |
| `α` (blend ALS/Assoc) | **0.7** | 0.0 to 1.0, step 0.1 | ALS covers every user, rules fire only sometimes, so ALS gets the larger share at first. |
| Play threshold | **30 min** | 10, 30, 60 | Filters "owned but never really played". Used for both ALS cells and FP-Growth baskets. |
| ALS factors `k` | 64 | 32, 64, 128 | |
| ALS regularization | 0.05 | 0.01 to 0.1 | |
| ALS iterations | 15 | 10 to 30 | |
| FP-Growth `min_support` | about 0.5% of baskets | tune by sample size | The sample is small and sparse, so keep it low and check how many rules appear. |
| FP-Growth `min_confidence` / `min_lift` | 0.2 / 1.2 | | Keep only rules that beat popularity. |

All values live in one config cell of the notebook, so they are easy to change.

---

## 2. Data flow

```
gameinfo ──► clean games ─────────────┐
players ───► flatten items ───────────┼─► join on item_id (string) ─► interactions
gamereview ► flatten + review_weight ─┘
                                            │
                                  leave-one-out split (train/test)
                                            │
                   aggregates from TRAIN only (games, users, baskets)
                                            │
                                  JSON files in preTrainedData/
```

### Cleaning rules
| Source | Rule |
|---|---|
| `games` | drop null `id` and null `app_name`; `id` float → int → str; drop `title`, `discount_price`, `early_access`, `release_date`, URLs |
| `games` | `tags_genres` = genres + tags, lowercase, stripped, no duplicates; keep `specs` (lowercase) |
| `games` | `metascore_norm` = metascore / 100; `sentiment_score` from the 9-level scale −4..+4 divided by 4; "N user reviews" → null; nulls → mean (+ missing flags) |
| `players` | drop `steam_id`, URL, `playtime_2weeks`; replace `item_name` by `app_name` from games; users with no items disappear |
| `gamereview` | keep `item_id`, `recommend`, `helpful`; drop `posted`, `last_edited`, `review`, `funny`, URL |
| helpful text | regex `(\d+) of (\d+)` → (yes, total); "No ratings yet" → null |

### Review weight (editable function)
`review_weight(recommend, helpful_yes, helpful_total) → [-1, 1]`
1. sign = +1 / −1
2. helpfulness = Wilson lower bound of yes/total (so 424/470 beats 3/3)
3. no votes → helpfulness 0.5
4. weight = sign · (0.5 + 0.5 · helpfulness)

### Derived columns in `interactions`
| Column | Formula |
|---|---|
| `playtime_log` | `log1p(minutes)` |
| `played` | `minutes ≥ threshold` |
| `als_signal` | `playtime_log · max(0, 1 + β · review_weight)` if played, else 0 |
| `confidence` | `1 + α_c · als_signal` if signal > 0, else 0 |

Missing review means "no opinion" (weight treated as 0 in the formula), never negative feedback.

---

## 3. Output files (`preTrainedData/`)

| File | Content |
|---|---|
| `games.json` | `item_id`, `app_name`, `developer`, `publisher`, `tags_genres[]`, `specs[]`, `price`, `metascore_norm`, `sentiment_score`, missing flags, `n_owners`, `n_players`, `total_playtime_min`, `n_reviews`, `n_positive`, `n_negative`, `weighted_recommend_score` |
| `users.json` | `user_id`, `items_count`, `n_played`, `total_playtime_min`, `n_reviews_written` |
| `interactions.json` | `user_id`, `item_id`, `app_name`, `playtime_forever_min`, `playtime_log`, `played`, `recommend`, `helpful_yes`, `helpful_total`, `review_weight`, `als_signal`, `confidence`, `split` |
| `baskets.json` | `{user_id: [item_id, ...]}`, played games of the train part, by playtime |
| `test_items.json` | `{user_id: [held-out item_id]}` |
| `mappings.json` | `id_to_name`, `name_to_id` (lowercase) |
| `metadata.json` | all hyper-parameters, sentiment scale, dataset statistics |

---

## 4. Modeling plan (next notebooks)

### Notebook 2: FP-Growth (association)
1. Load `baskets.json`, one-hot encode, run FP-Growth with `min_support`.
2. Generate rules, keep `confidence ≥ 0.2` and `lift ≥ 1.2`.
3. Query: for each unowned game B, `Assoc(B) = max confidence` of the rules whose antecedent is fully inside the input list (0 if none).

### Notebook 3: ALS (implicit)
1. Build a sparse matrix (users × games) from `interactions` where `split == "train"` and `als_signal > 0`.
2. The `implicit` library takes this signal as the raw value and applies `α_c` itself: `c = 1 + α_c · value`. The preference is "cell exists → 1".
3. Train with `k = 64`, `reg = 0.05`, 15 iterations.
4. Both user and item factors come from the same matrix.
5. For a new input list: fold-in (`recalculate_user`) to get a temporary user vector, then score every game.

### Notebook 4: Hybrid, evaluation, demo
1. Min-max normalize `ALS` and `Assoc` per user over candidate games.
2. `Base = α·ALS + (1−α)·Assoc`, then `Final = Base · (1 + γ·quality)`, with `quality = mean(sentiment_score, metascore_norm, (weighted_recommend_score+1)/2)` rescaled to 0-1.
3. Remove owned games, return top K.
4. Optional fallback: content similarity (TF-IDF on `tags_genres` + `specs`) for games with few players.

**Interface:** input `{"played_games": ["Counter-Strike", "Dota 2"], "top_k": 10}` (names or ids), output a ranked list with `score`, `als`, `assoc`.

---

## 5. Evaluation

- Train on `split == "train"`, test with the held-out game of each user (`test_items.json`).
- Metrics: **Hit Rate@K, Recall@K, NDCG@K**, plus catalog coverage, for K = 10 and 20.
- Baselines: most-popular games (`n_owners`), ALS only (α = 1), FP-Growth only (α = 0).
- Ablation table: β = 0 vs 0.5, γ = 0 vs 0.1, with and without content fallback.
- Tune `α`, `α_c`, `β`, `γ` on a validation part taken from train (never on test).

---

## 6. Risks and decisions to justify in the report

| Risk | Decision |
|---|---|
| Sample is small and sparse | low `min_support`, filter games with fewer than about 5 owners for ALS |
| Data leakage | split first; game and user aggregates, baskets and `weighted_recommend_score` use train only |
| Zero playtime looks like dislike | zero or below-threshold cells are excluded, not treated as negative |
| Few reviews | reviews only adjust confidence; `β = 0` ablation shows their value |
| Multi-source conflicts | one key type (string `item_id`), names always from `app_name`, match rates reported |
| New user not in the matrix | fold-in at query time |

---

## 7. Work order

1. `01_preprocessing.ipynb`: run, check the match percentages and the validation cell, then save the JSON.
2. FP-Growth notebook: check the rule count and tune `min_support`.
3. ALS notebook: train and sanity check with similar-item queries.
4. Hybrid and evaluation: tune `α`, then the ablations.
5. Report: preprocessing story (3 sources, joins, cleaning), models, results table.
