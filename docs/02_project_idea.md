# Project Idea: Unsupervised Game Recommender

> **Historical (v1).** The implemented v2 design — EASE + implicit ALS +
> item-kNN + association + content with percentile-rank fusion, validation
> tuning, and the fused 2025 catalog — is documented in
> [`MODEL.md`](MODEL.md) and [`DATA.md`](DATA.md). The original preprocessing
> notebooks remain the data-preparation stage.

## Goal

Recommend games to a user based on their **previous experience**: which games they own, how long they played, and whether they recommended them. No labels like "correct recommendation" exist, so the model is **unsupervised** (it learns structure from the data itself).

## Main idea in one sentence

> Turn every game and every user into a vector. Games that are similar, or played by similar users, end up close together. Recommend the closest games the user has not played yet.

---

## What each dataset gives us

| Dataset | Role | Signal |
|---|---|---|
| `gameinfo` | **Content** | What a game *is*: genres, tags, specs, developer, price, year |
| `players` | **Behavior (implicit)** | How much a user *engaged*: playtime per game |
| `gamereview` | **Behavior (explicit)** | Whether a user *liked* it: `recommend` True/False (+ text) |

## Approach: hybrid of three unsupervised parts

### Part A: Content-based (uses `gameinfo`)
1. Build a feature vector per game: multi-hot of `genres`, `tags`, `specs`, plus scaled `price`, `release_year`, `metascore`, `sentiment`.
2. Optionally reduce with PCA / TruncatedSVD, or use TF-IDF on tags.
3. Compute **cosine similarity** between games, or **cluster** them (KMeans / HDBSCAN).
4. Good for new games with no player history (cold start).

### Part B: Collaborative (uses `players` + `gamereview`)
1. Build a user x game matrix. Value = `log1p(playtime_forever)`.
2. Adjust with reviews: `recommend=True` -> boost, `recommend=False` -> reduce or mark negative.
3. Learn embeddings without labels, with one of:
   - **Matrix factorization** (SVD / ALS for implicit feedback)
   - **Item2Vec** (treat each user's game list like a sentence, train word2vec)
   - **Autoencoder** on the user vector
4. Similar users / similar games come out as nearby vectors.

### Part C: Hybrid combination
```
final_score(user, game) = a * collaborative_score + b * content_score
```
- Build the **user profile** = average of game vectors the user played, weighted by `log1p(playtime)`.
- Score all unplayed games by similarity to that profile.
- Tune `a` and `b` on a validation split (more content weight when data is sparse, which is likely in a 2 MB sample).

---

## Pipeline

```
Load 3 files  ->  Clean & flatten nested lists  ->  Join on item_id / user_id
     ->  Feature engineering  ->  Train embeddings / clusters
     ->  User profile  ->  Rank unplayed games  ->  Top-N recommendations
```

### Step-by-step

1. **Load** each file (line-by-line `ast.literal_eval` if not valid JSON).
2. **Flatten**
   - `players.items` -> table `(user_id, item_id, playtime_forever, playtime_2weeks)`
   - `gamereview.reviews` -> table `(user_id, item_id, recommend, posted)`
3. **Clean**: cast IDs to the same type, drop missing `id`, handle NaN price/metascore, parse dates.
4. **Interaction table**: merge playtime and reviews into one `(user, game, score)` table.
5. **Game features** from `gameinfo`.
6. **Train** Parts A and B, then combine.
7. **Recommend**: top-N unplayed games for each user.

## Interaction score idea

| Situation | Suggested score |
|---|---|
| Played a lot | `log1p(playtime_forever)`, normalized per user |
| Played recently | add small bonus from `playtime_2weeks` |
| Reviewed `recommend=True` | strong positive boost |
| Reviewed `recommend=False` | negative / down-weight |
| Owned, 0 minutes | very weak signal (do not treat as "liked") |

---

## Evaluation (no labels, so we hide data)

- **Hold-out**: for each user, hide some played games (e.g. the last ones by review date, or top-played), recommend, and check if the hidden games appear in the top-N.
- Metrics: **Precision@K, Recall@K, NDCG@K, Hit-rate@K**.
- Beyond accuracy: **coverage** (how many different games get recommended), **diversity**, and **popularity bias** (avoid recommending only the top 10 games to everyone).
- Clustering quality: silhouette score, plus manual sanity check (do clusters look like "shooters", "indie puzzle", ...?).
- Baseline to beat: **recommend the most popular games**.

## Risks and things to watch

| Risk | Mitigation |
|---|---|
| Small sample (2 MB) -> few users overlap across the three files | Check overlap first; lean on content-based part; build the pipeline so it scales to the full 1 GB |
| Sparse matrix | Use implicit-feedback methods, minimum interaction filters |
| Playtime bias (long games look "better") | `log1p`, per-user normalization |
| Cold start (new user/game) | New game: content-based. New user: popular + content by chosen genres |
| Popularity bias | Penalize very popular items, report coverage |
| Reviews are text-heavy | Ignore text in v1; add sentence embeddings later |

## Roadmap

1. **v1**: Clean + join + content-based similarity (genres/tags) + popularity baseline.
2. **v2**: Add implicit matrix factorization / Item2Vec on playtime.
3. **v3**: Hybrid scoring + evaluation with hold-out.
4. **v4 (optional)**: Review text embeddings, recency weighting, small demo app (input games -> get recommendations).

## Suggested tools

`pandas`, `numpy`, `scikit-learn` (TF-IDF, SVD, KMeans), `scipy.sparse`, `implicit` (ALS), `gensim` (Item2Vec), optionally `sentence-transformers` for review text.
