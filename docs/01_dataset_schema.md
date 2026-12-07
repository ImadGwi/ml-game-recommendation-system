# Dataset Schema Review

Three datasets, joined together, form the training data for the game recommender.

## Source of the data

These files match the **Steam video game dataset** collected by Julian McAuley's group (UCSD) and used in the paper *"Self-attentive sequential recommendation"* and related work. The usual file names are:

| Our name | Original file | Content |
|---|---|---|
| `gameinfo` | `steam_games.json` | Metadata of each game (genres, tags, price, developer...) |
| `gamereview` | `australian_user_reviews.json` | Reviews written by each user |
| `players` | `australian_users_items.json` | Library of each user + playtime per game |

> **Note:** The originals are large (hundreds of MB to ~1 GB+). The ~2 MB you downloaded is a **sample**, so the numbers (users, games, overlap) will be much smaller. Check how many `item_id`s actually overlap between the three files before training.
>
> The original files are not strict JSON (they use Python-style single quotes, one record per line). Load them with `ast.literal_eval` line by line, or use a pre-converted copy.

---

## 1. `gameinfo` (one record = one game)

| Attribute | Type | Description |
|---|---|---|
| `id` | float | Steam App ID. **Join key** to `item_id`. It is float because of missing values; convert to `int` then `str`. |
| `app_name` | str | Game name (store name). |
| `title` | str | Game title (often the same as `app_name`, sometimes cleaner). |
| `developer` | str | Studio that made the game. |
| `publisher` | str | Company that published the game. |
| `genres` | list[str] | Official Steam genres (Action, RPG, Indie...). |
| `tags` | list[str] | User-voted tags (more detailed than genres). |
| `specs` | list[str] | Technical/feature specs (Single-player, Multi-player, Steam Achievements...). |
| `price` | float | Regular price in USD. |
| `discount_price` | float | Price during discount (often missing). |
| `early_access` | bool | `True` if the game is in Early Access. |
| `release_date` | str | Release date, usually `YYYY-MM-DD`; can contain text like "Coming soon". |
| `metascore` | int | Metacritic score (0-100), missing for many games. |
| `sentiment` | str | Steam review summary (e.g. "Very Positive", "Mixed", or "5 user reviews"). |
| `url` | str | Steam store page. |
| `reviews_url` | str | Steam reviews page. |

Total attributes: **19** (16 real fields + 3 list-element entries).

---

## 2. `gamereview` (one record = one user, with all their reviews)

| Attribute | Type | Description |
|---|---|---|
| `user_id` | str | Steam user identifier. **Join key** to `players.user_id`. |
| `user_url` | str | Link to the user's Steam profile. |
| `reviews` | list[dict] | All reviews written by this user (see below). |
| `reviews[].item_id` | str | Game ID reviewed. **Join key** to `gameinfo.id`. |
| `reviews[].recommend` | bool | `True` = thumbs up, `False` = thumbs down. |
| `reviews[].review` | str | Free-text review. |
| `reviews[].posted` | str | Post date, as text (e.g. "Posted November 5, 2011."). |
| `reviews[].last_edited` | str | Edit date as text; empty if never edited. |
| `reviews[].helpful` | str | Text like "15 of 20 people (75%) found this review helpful" or "No ratings yet". |
| `reviews[].funny` | str | Text like "2 people found this review funny" or empty. |

Total attributes: **11**.

---

## 3. `players` (one record = one user library)

| Attribute | Type | Description |
|---|---|---|
| `user_id` | str | Steam user identifier. **Join key** to `gamereview.user_id`. |
| `steam_id` | int | Numeric 17-digit Steam ID. |
| `user_url` | str | Link to the user's profile. |
| `items_count` | int | Number of games the user owns. |
| `items` | list[dict] | The user's game library (see below). |
| `items[].item_id` | str | Game ID. **Join key** to `gameinfo.id`. |
| `items[].item_name` | str | Game name. |
| `items[].playtime_forever` | int | Total playtime in **minutes**. |
| `items[].playtime_2weeks` | int | Playtime in the last two weeks, in **minutes**. |

Total attributes: **10**.

---

## Complex attributes explained

| Attribute | Why it is complex | How to treat it |
|---|---|---|
| `gameinfo.genres[]`, `tags[]`, `specs[]` | Multi-valued (a game has many) | Multi-hot encode, or embed (TF-IDF / word2vec on the list). `tags` are noisier but richer than `genres`. |
| `gameinfo.id` (float) | Float with NaN | Drop NaN rows, cast `int` -> `str` to match `item_id`. |
| `gameinfo.sentiment` | Categorical text with a scale; may be "N user reviews" | Map to ordinal (Overwhelmingly Negative ... Overwhelmingly Positive); treat "N user reviews" as unknown. |
| `gameinfo.release_date` | Text, sometimes not a date | Parse with `errors="coerce"`; derive `release_year`. |
| `gameinfo.metascore`, `discount_price` | Many missing values | Impute, or add an "is_missing" flag. |
| `gameinfo.price` | May contain "Free" in raw source | Treat free as `0.0`. |
| `gamereview.reviews` | Nested list of dicts inside each user | Explode into a flat table: one row per (user, game). |
| `reviews[].helpful` / `funny` | Numbers hidden inside text | Regex-extract counts; likely low importance for the recommender. |
| `reviews[].posted` / `last_edited` | Dates stored as text | Parse into datetime; useful for ordering user history. |
| `reviews[].review` | Free text | Optional: sentence embeddings or sentiment. Skip in first version. |
| `players.items` | Nested list of dicts | Explode into flat table: one row per (user, game, playtime). |
| `playtime_forever` / `playtime_2weeks` | Minutes, heavily skewed, many zeros | Use `log1p(minutes)`; zero = owned but never played (weak signal). |
| `items[].item_id` vs `reviews[].item_id` | Both strings, must match `gameinfo.id` as strings | Normalize all three to the same type before joining. |

---

## How the three datasets connect

```
gameinfo.id  <---->  players.items[].item_id  <---->  gamereview.reviews[].item_id
                              |                                  |
                      players.user_id  <------------>  gamereview.user_id
```

## Review checklist (for your 2 MB sample)

- [ ] Number of users in `players` and in `gamereview`
- [ ] Number of users present in **both**
- [ ] Number of games in `gameinfo` vs unique `item_id` in `players`
- [ ] Percentage of `item_id`s that find a match in `gameinfo`
- [ ] Missing values per column
- [ ] Users with `items_count == 0`
