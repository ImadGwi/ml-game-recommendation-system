"""Configuration for the Steam game recommender (v2).

Every hyper-parameter lives here so training is reproducible from a single
recorded config (saved next to the model artifacts as ``config.json``).
Defaults below are the starting point; the tuned values chosen on the
validation split are recorded in ``results/experiment_results.json`` and
baked into the saved model.
"""

from dataclasses import dataclass, field


@dataclass
class RecommenderConfig:
    # ----- interaction signal -------------------------------------------------
    # signal = log1p(playtime_minutes) * clip(1 + beta * review_weight, 0, None)
    # Only rows with played == True (>= PLAY_THRESHOLD_MIN minutes, computed in
    # preprocessing) are used as positive signal.
    beta: float = 0.5
    min_owners: int = 5  # catalog = games played by >= this many train users

    # ----- implicit ALS (Hu et al., via the `implicit` library) --------------
    # confidence c = 1 + als_alpha * signal ; preference p = 1(signal > 0)
    als_alpha: float = 10.0
    als_factors: int = 128
    als_regularization: float = 0.1
    als_iterations: int = 25

    # ----- EASE^R (Steck, 2019) ----------------------------------------------
    ease_lambda: float = 500.0
    ease_topk: int = 100  # keep top-100 source weights per target game
    ease_on_signal: bool = False  # train/score EASE on signal matrix instead of binary

    # association scoring: "sum" (signal-weighted) or "max" (v1 rule-firing)
    assoc_mode: str = "sum"

    # ----- item-kNN (cosine, shrinkage) ---------------------------------------
    knn_shrink: float = 50.0
    knn_topk: int = 100

    # ----- association (directed confidence, smoothed) ------------------------
    assoc_shrink_m: float = 50.0  # pseudo-count smoothing toward popularity
    assoc_topk: int = 100
    assoc_min_lift: float = 1.0  # keep a->b only if conf(a->b) >= lift * P(b)

    # ----- content (TF-IDF over tags/specs/dev/publisher + description) -------
    content_desc_weight: float = 0.7
    content_max_desc_features: int = 30000

    # ----- blend --------------------------------------------------------------
    # Percentile-rank fusion over candidates:
    #   base  = sum_i weight_i * percentile_rank(component_i)
    #   final = base * (1 + gamma_quality * quality)
    blend_weights: dict = field(
        default_factory=lambda: {
            "ease": 0.30,
            "als": 0.20,
            "knn": 0.15,
            "assoc": 0.20,
            "content": 0.10,
            "pop": 0.05,
        }
    )
    gamma_quality: float = 0.0

    seed: int = 42

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d: dict) -> "RecommenderConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})
