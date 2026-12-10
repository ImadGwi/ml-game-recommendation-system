"""Unsupervised Steam game recommender (v2).

Hybrid of classical ML / statistics only -- no deep learning, no labels:

* **EASE^R** closed-form ridge autoencoder on the user x game matrix
* **implicit ALS** matrix factorization (Hu et al. confidence weighting)
* **item-kNN** cosine similarity with shrinkage
* **association rules** (directed, smoothed confidence = FP-Growth pair rules)
* **content** TF-IDF similarity (tags/genres/specs/developer/publisher and,
  when the modern 2025 catalog is present, store descriptions)
* **popularity** as a small prior / tie-breaker

Scores are fused with percentile-rank blending whose weights are tuned on a
validation split (never on the test split). See ``docs/MODEL.md``.
"""

from .config import RecommenderConfig
from .recommender import SteamRecommender, load_recommender

__all__ = ["RecommenderConfig", "SteamRecommender", "load_recommender"]
__version__ = "2.0.0"
