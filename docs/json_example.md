# Steam Game Recommender --- Sample JSON Schemas

This document contains **one representative JSON record for each source
table**. The arrays contain realistic mock entries rather than
placeholder `[...]` values. These examples are for understanding the
structure; the values are fictional.

## 1. `gameinfo.json`

One record represents one game.

``` json
{
  "id": 730.0,
  "app_name": "Counter-Strike 2",
  "title": "Counter-Strike 2",
  "developer": "Valve",
  "publisher": "Valve",
  "genres": [
    "Action",
    "Free to Play"
  ],
  "tags": [
    "FPS",
    "Shooter",
    "Multiplayer",
    "Competitive",
    "Tactical",
    "Team-Based",
    "PvP"
  ],
  "specs": [
    "Multi-player",
    "Steam Achievements",
    "Full controller support",
    "In-App Purchases"
  ],
  "price": 0.0,
  "discount_price": null,
  "early_access": false,
  "release_date": "2012-08-21",
  "metascore": 83,
  "sentiment": "Very Positive",
  "url": "https://store.steampowered.com/app/730/",
  "reviews_url": "https://steamcommunity.com/app/730/reviews/"
}
```

## 2. `gamereview.json`

One record represents one user. The `reviews` array contains that user's
reviews; each review refers to a game through `item_id`.

``` json
{
  "user_id": "sample_user_001",
  "user_url": "https://steamcommunity.com/id/sample_user_001/",
  "reviews": [
    {
      "item_id": "730",
      "recommend": true,
      "review": "A competitive shooter with a high skill ceiling. I enjoy playing it with friends.",
      "posted": "Posted November 5, 2024.",
      "last_edited": "Last edited November 12, 2024.",
      "helpful": "15 of 20 people (75%) found this review helpful",
      "funny": "2 people found this review funny"
    },
    {
      "item_id": "570",
      "recommend": false,
      "review": "The game has interesting mechanics, but the learning curve was too steep for me.",
      "posted": "Posted March 18, 2023.",
      "last_edited": "",
      "helpful": "No ratings yet",
      "funny": ""
    },
    {
      "item_id": "440",
      "recommend": true,
      "review": "A fun team-based game with a lot of different classes and play styles.",
      "posted": "Posted July 2, 2022.",
      "last_edited": "",
      "helpful": "8 of 10 people (80%) found this review helpful",
      "funny": "1 person found this review funny"
    }
  ]
}
```

## 3. `players.json`

One record represents one user's Steam library. The `items` array
contains the games owned by that user and their playtime.

``` json
{
  "user_id": "sample_user_001",
  "steam_id": 76561198012345678,
  "user_url": "https://steamcommunity.com/id/sample_user_001/",
  "items_count": 3,
  "items": [
    {
      "item_id": "730",
      "item_name": "Counter-Strike 2",
      "playtime_forever": 12500,
      "playtime_2weeks": 840
    },
    {
      "item_id": "570",
      "item_name": "Dota 2",
      "playtime_forever": 3200,
      "playtime_2weeks": 0
    },
    {
      "item_id": "440",
      "item_name": "Team Fortress 2",
      "playtime_forever": 950,
      "playtime_2weeks": 120
    }
  ]
}
```

## Join relationships

-   `gameinfo.id` joins to `players.items[].item_id`.
-   `gameinfo.id` joins to `gamereview.reviews[].item_id`.
-   `players.user_id` joins to `gamereview.user_id`.

For example, the three records above describe the same sample user and
three games. The IDs `730`, `570`, and `440` are illustrative Steam App
IDs. In a preprocessing pipeline, normalize IDs consistently before
joining (for example, convert valid numeric game IDs to strings).

## Notes for parsing

-   JSON `null` represents a missing value; it is not the same as the
    string `"null"`.
-   Empty strings such as `""` represent fields that are present but
    have no text value.
-   `genres`, `tags`, `specs`, `reviews`, and `items` are arrays
    containing actual values or objects.
-   `playtime_forever` and `playtime_2weeks` are measured in minutes.
-   The examples intentionally show multiple nested array entries so you
    can see how to flatten them into rows.
