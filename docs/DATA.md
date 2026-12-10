# Data sources (v2)

The model fuses two very different datasets. Understanding *why* both are
needed — and what each is used for — is the key data decision of v2.

## 1. Collaborative core: McAuley et al. Steam data (≤ ~2017)

Julian McAuley's group (UCSD), released with He & McAuley (WWW 2016) and
used across the recommender literature. Raw files (see
[`01_dataset_schema.md`](01_dataset_schema.md) for the schema):

| File | Content | Rows (this repo's cleaned copy) |
|---|---|---|
| `australian_users_items_fixed.json` | per-user library + playtime (minutes) | 68,712 users |
| `australian_user_reviews_fixed.json` | reviews, `recommend` bool, helpful votes | — |
| `steam_games_info_fixed.json` | game metadata (genres, tags, specs, price, metascore…) | 32,131 games |

The preprocessing notebook (`imad_preprocess.ipynb`) flattens these into
`preTrainedData/{games,users,interactions,test_items,…}.json`:
4,244,812 interactions, of which 2,221,349 “played” (≥30 min), with a
fixed train/test split (one played game held out per user with ≥3 played
games → 60,961 test users) and a review weight per interaction
(Wilson lower bound of helpfulness × sign). Large JSONs are git-ignored;
regenerate them by running the preprocessing notebook, or download the raw
files from <https://cseweb.ucsd.edu/~jmcauley/datasets.html>.

**Why keep 2017 data as the CF core?** Collaborative filtering needs
*deep per-user histories*. This dataset averages ~35 played games per
user. No comparable public post-2016 interaction dataset exists: the
modern datasets below are review samples (avg ~1–2 reviews per sampled
user), which cannot support user–item factorization. Discarding the deep
libraries to chase recency would destroy the signal the model is
evaluated on.

**Limitation:** the catalog freezes around 2016–2017. A pure-CF model on
this data can never recommend Elden Ring (2022) or Baldur's Gate 3 (2023).
That is what source 2 fixes — for content/cold-start, not for CF.

## 2. Modern catalog: Steam Dataset 2025 (collected Aug–Sep 2025)

Fountain, D. (2025). *The Steam Dataset 2025: A Large-Scale, Multi-Modal
Dataset of the Steam Gaming Platform.* Zenodo.
[DOI 10.5281/zenodo.17266923](https://doi.org/10.5281/zenodo.17266923),
CC BY 4.0. Built exclusively from the official Steam Web API
(`ISteamApps/GetAppList`, store `appdetails`, `appreviews`):

- 239,664 applications (games, DLC, software, media) + 1,048,148 reviews
- metadata: name, type, release date, short/detailed description, price,
  Metacritic score, platform support, achievement counts
- junction tables to 154 genres and 462 categories, 101k developers,
  86k publishers
- packaged as CSV (320 MB), PostgreSQL/pgvector dump (6.9 GB) and
  BGE-M3 embedding package (4.9 GB)

This repo downloads **only the CSV package**:

```bash
python scripts/fetch_modern_data.py    # -> data/modern2025/ (git-ignored)
```

### Exactly how it is used

`steam_recommender.data.load_modern_catalog()` + `merge_modern()` join on
`appid == item_id` (string-normalized) and produce:

1. **Enrichment of known games** (83% get a modern `short_description`):
   descriptions feed the TF-IDF content block; genres/categories are
   added as `mod:` tokens; `recommendations_total` is the modern
   popularity proxy. This improves content similarity for the *same*
   games the CF models score.
2. **Cold-start pool**: modern `type == "game"` apps released ≥2017, not
   in the 2016 catalog, with text — **92,082 games** in the current
   snapshot (PUBG, Cyberpunk 2077, Elden Ring, Helldivers 2, Baldur's
   Gate 3, Black Myth: Wukong, …). They have no CF rows, so
   `recommend(..., include_new=True)` scores them by content similarity
   + modern popularity and interleaves the best few. They are **excluded
   from the CF evaluation** (a held-out 2016-era game can never be one of
   them); they only affect predict-time behavior.

### Why the 2025 reviews are *not* training rows

Per the dataset card, reviews were collected with one request per app
returning the first page (≤100) of Steam's default helpfulness ranking —
a bounded, helpfulness-biased sample averaging ~9 reviews per covered
app, not complete user histories. Feeding them to CF would add ~1M
near-singleton users/games and a strong helpfulness/popularity bias, for
negligible usable signal. (The raw `reviews.csv` is part of the download
but intentionally unused; playtime-at-review exists there if a future
version wants a *review-based* auxiliary matrix.)

### Known limitations of the 2025 snapshot

- Snapshot (Aug–Sep 2025), US collection point → USD pricing, regional
  pricing not captured; ~59.5% USD.
- Review language composition is helpfulness-ranked, not representative.
- 2.2% Metacritic coverage; some release dates are placeholders — the
  loader parses with `errors="coerce"` and the pool requires ≥2017.
- Survivorship bias: delisted apps are missing.
- Steam IDs in reviews are pseudonymous public data; aggregate use only.

_Citation if you reuse it:_ Fountain (2025), DOI above, CC BY 4.0
(attribution required); underlying data subject to the Steam Web API
Terms of Use.

## Alternatives considered

| Source | Why rejected / not primary |
|---|---|
| Hugging Face `recommender-system/steam-review-and-bundle-dataset` (2024) | A copy of the same McAuley data (7.79M reviews, 88,310 users) — useful mirror, not newer signal. |
| Kaggle “Steam Dataset 2025” mirrors, FronkonGames dumps (90–130k games) | Catalogs without per-user libraries; would serve the same role as Zenodo but with third-party (SteamSpy) provenance. Zenodo/official-API provenance preferred. |
| Kaggle Forgemaster reviews (15M reviews / 6M users) | Review-sample bias as above, plus Kaggle download requires account/API token; not scriptable in CI. |
| Scraping Steam directly now | Rate limits (1.5 s/app in the 2025 collection → weeks for full catalog) and ToS fragility; the Zenodo snapshot already did this work reproducibly. |

## Freshness contract

- CF core: fixed ≤2017 snapshot (immutable; preprocessing split frozen).
- Modern catalog: re-downloadable snapshot; re-running
  `fetch_modern_data.py` + `scripts/experiment.py` refreshes descriptions
  and the cold-start pool without touching the CF evaluation protocol.
  Record which snapshot you used in `results/experiment_results.json`
  (`modern_apps`, `modern_new_games` fields) when reporting numbers.
