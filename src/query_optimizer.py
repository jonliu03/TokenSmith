"""
query_optimizer.py

Cost-based query optimizer for adaptive RAG retrieval.

Classifies incoming queries by type (keyword_heavy, semantic, factual) using
lightweight features, then selects the cheapest retrieval plan that meets a
quality threshold. This mirrors how a database query optimizer estimates costs
and selects execution plans.

Two selection modes are supported:

  1. Static lookup (75% goal): a JSON table maps query_type -> plan. Derived
     from profiling data produced by scripts/profile_retrieval_plans.py.

  2. Trained cost model (100% goal): a pair of Ridge regressors predict
     (latency_ms, hit_rate_at_10) for each candidate plan given the query
     features. The optimizer scores every non-reranked plan and picks the
     one with the highest utility:  quality - lambda * (latency / baseline).
     Trained by scripts/train_cost_model.py.

The cost model is preferred when available; otherwise we fall back to the
static lookup; otherwise we fall back to built-in defaults.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# ── Query feature extraction ──────────────────────────────────────────────

# Common English stopwords for feature extraction
_STOPWORDS = frozenset({
    "the", "is", "at", "which", "on", "for", "a", "an", "and", "or", "in",
    "to", "of", "by", "with", "that", "this", "it", "as", "are", "was",
    "what", "how", "why", "when", "where", "who", "does", "do", "be",
    "can", "could", "would", "should", "will", "have", "has", "had",
    "been", "being", "about", "from", "into", "through", "during", "before",
    "after", "above", "below", "between", "up", "down", "out", "off", "over",
    "under", "again", "further", "then", "once", "me", "my", "i", "you",
    "your", "we", "our", "they", "their", "he", "she", "him", "her",
    "its", "there", "here", "some", "any", "all", "each", "every",
    "both", "few", "more", "most", "other", "such", "no", "not", "only",
    "own", "same", "so", "than", "too", "very", "just", "also",
    "tell", "show", "explain", "describe", "define", "give", "list",
})

# Database-specific technical terms that signal keyword-heavy queries
_DB_KEYWORDS = frozenset({
    "acid", "atomicity", "consistency", "isolation", "durability",
    "transaction", "commit", "rollback", "abort", "log", "wal",
    "aries", "checkpoint", "redo", "undo", "recovery",
    "lock", "latch", "deadlock", "2pl", "two-phase", "mvcc",
    "timestamp", "serializable", "schedule", "conflict",
    "b+", "btree", "b-tree", "hash", "index", "clustered",
    "normalization", "bcnf", "3nf", "1nf", "2nf", "4nf", "5nf",
    "functional", "dependency", "decomposition", "lossless", "lossy",
    "superkey", "candidate", "primary", "foreign", "key",
    "relation", "tuple", "attribute", "schema", "instance",
    "sql", "select", "join", "aggregate", "group", "having",
    "subquery", "view", "trigger", "assertion", "constraint",
    "er", "entity", "relationship", "cardinality", "participation",
    "oltp", "olap", "warehouse", "star", "snowflake",
    "buffer", "page", "disk", "storage", "heap", "sequential",
    "query", "optimizer", "cost", "plan", "execution",
    "concurrency", "parallel", "distributed", "replication",
    "nosql", "column-store", "row-store", "in-memory",
})

# Interrogative words that signal different query types
_FACTUAL_STARTERS = {"what", "who", "which", "name", "list", "define"}
_COMPARISON_STARTERS = {"contrast", "compare", "difference", "versus", "vs"}
_EXPLANATION_STARTERS = {"how", "why", "explain", "describe", "show"}


@dataclass
class QueryFeatures:
    """Lightweight feature vector for a query."""
    token_count: int = 0
    content_token_count: int = 0       # tokens after stopword removal
    keyword_density: float = 0.0       # fraction of tokens that are DB keywords
    avg_term_specificity: float = 0.0  # average IDF-like score of content tokens
    has_comparison_word: bool = False
    has_factual_starter: bool = False
    has_explanation_starter: bool = False
    query_type: str = "semantic"       # classified type


def _normalize_token(token: str) -> str:
    """Cheap morphological normalization: strip common suffixes."""
    if token.endswith("ies"):
        return token[:-3] + "y"
    if token.endswith("ing"):
        return token[:-3]
    if token.endswith("tion"):
        return token
    if token.endswith("s") and len(token) > 3:
        return token[:-1]
    return token


def extract_features(query: str) -> QueryFeatures:
    """
    Extract lightweight features from a query string.
    Runs in <1ms — no model inference needed.
    """
    tokens = query.lower().split()
    cleaned_tokens = [t.strip(".,!?()[]:'\"") for t in tokens]
    cleaned_tokens = [t for t in cleaned_tokens if t]

    content_tokens = [t for t in cleaned_tokens if t not in _STOPWORDS]

    if content_tokens:
        db_hits = sum(
            1 for t in content_tokens
            if t in _DB_KEYWORDS or _normalize_token(t) in _DB_KEYWORDS
        )
        keyword_density = db_hits / len(content_tokens)
    else:
        keyword_density = 0.0

    specificity_scores = []
    for t in content_tokens:
        length_score = min(1.0, len(t) / 10.0)
        is_db = t in _DB_KEYWORDS or _normalize_token(t) in _DB_KEYWORDS
        db_bonus = 0.3 if is_db else 0.0
        specificity_scores.append(length_score + db_bonus)

    avg_specificity = (
        sum(specificity_scores) / len(specificity_scores)
        if specificity_scores else 0.0
    )

    first_word = cleaned_tokens[0] if cleaned_tokens else ""
    has_comparison = any(w in _COMPARISON_STARTERS for w in cleaned_tokens[:3])
    has_factual = first_word in _FACTUAL_STARTERS
    has_explanation = first_word in _EXPLANATION_STARTERS

    features = QueryFeatures(
        token_count=len(cleaned_tokens),
        content_token_count=len(content_tokens),
        keyword_density=keyword_density,
        avg_term_specificity=avg_specificity,
        has_comparison_word=has_comparison,
        has_factual_starter=has_factual,
        has_explanation_starter=has_explanation,
    )

    features.query_type = _classify_query(features)
    return features


def _classify_query(features: QueryFeatures) -> str:
    """
    Rule-based query classifier used both to bucket queries for the static
    lookup and as a categorical feature for the trained cost model.
    """
    if features.keyword_density >= 0.4:
        return "keyword_heavy"
    elif features.has_factual_starter and features.token_count <= 10:
        return "factual"
    elif features.has_comparison_word:
        return "semantic"
    elif features.has_explanation_starter and features.keyword_density < 0.2:
        return "semantic"
    elif features.keyword_density >= 0.25:
        return "keyword_heavy"
    else:
        return "semantic"


# ── Plans and feature encoding ─────────────────────────────────────────────

@dataclass
class RetrievalPlan:
    """A concrete retrieval execution plan."""
    name: str
    weights: Dict[str, float]
    rerank: bool
    label: str

    def active_retrievers(self) -> List[str]:
        """Names of retrievers with non-zero weight."""
        return [k for k, v in self.weights.items() if v > 0]


# Default lookup used when no profiling artefact is supplied.
_DEFAULT_LOOKUP: Dict[str, Dict] = {
    "keyword_heavy": {
        "name": "bm25_only",
        "weights": {"faiss": 0.0, "bm25": 1.0, "index_keywords": 0.0},
        "rerank": False,
        "label": "BM25 Only",
    },
    "semantic": {
        "name": "faiss_bm25",
        "weights": {"faiss": 0.5, "bm25": 0.5, "index_keywords": 0.0},
        "rerank": False,
        "label": "FAISS + BM25",
    },
    "factual": {
        "name": "faiss_only",
        "weights": {"faiss": 1.0, "bm25": 0.0, "index_keywords": 0.0},
        "rerank": False,
        "label": "FAISS Only",
    },
}

# Feature vector layout used by the trained cost model. The order is fixed
# so that a saved model can be re-loaded independently of how the training
# script orders things internally.
QUERY_TYPES: List[str] = ["keyword_heavy", "semantic", "factual"]

FEATURE_NAMES: List[str] = [
    "token_count",
    "content_token_count",
    "keyword_density",
    "avg_term_specificity",
    "has_comparison_word",
    "has_factual_starter",
    "has_explanation_starter",
    "qtype_keyword_heavy",
    "qtype_semantic",
    "qtype_factual",
    "plan_w_faiss",
    "plan_w_bm25",
    "plan_w_index_keywords",
    "plan_rerank",
    "bias",
]


def feature_vector(features: QueryFeatures, plan_weights: Dict[str, float],
                   plan_rerank: bool) -> List[float]:
    """
    Encode a (query, plan) pair into the fixed feature layout expected by
    the trained cost model. Returns a plain Python list (numpy is optional
    at inference time).
    """
    vec: List[float] = [
        float(features.token_count),
        float(features.content_token_count),
        float(features.keyword_density),
        float(features.avg_term_specificity),
        1.0 if features.has_comparison_word else 0.0,
        1.0 if features.has_factual_starter else 0.0,
        1.0 if features.has_explanation_starter else 0.0,
    ]
    for qt in QUERY_TYPES:
        vec.append(1.0 if features.query_type == qt else 0.0)
    vec.append(float(plan_weights.get("faiss", 0.0)))
    vec.append(float(plan_weights.get("bm25", 0.0)))
    vec.append(float(plan_weights.get("index_keywords", 0.0)))
    vec.append(1.0 if plan_rerank else 0.0)
    vec.append(1.0)  # bias
    return vec


# ── Trained cost model ─────────────────────────────────────────────────────

@dataclass
class CostModel:
    """
    Pair of Ridge regressors predicting (latency_ms, hit_rate_at_10) from a
    (query, plan) feature vector.

    Serialized as JSON so it can be inspected by humans and loaded without
    pickle security concerns.
    """
    latency_weights: List[float]
    quality_weights: List[float]
    feature_names: List[str]
    candidate_plans: List[str]       # plans the optimizer is allowed to choose
    latency_baseline_ms: float       # default-config latency used to normalize
    quality_baseline: float          # default-config hit rate (reference)
    lambda_: float                   # latency cost weight in utility
    metrics: Dict[str, float]        # eval metrics stored for reporting

    def predict(self, feature_vec: List[float]) -> Tuple[float, float]:
        lat = sum(w * x for w, x in zip(self.latency_weights, feature_vec))
        q = sum(w * x for w, x in zip(self.quality_weights, feature_vec))
        # clip quality to [0, 1]; latency must be non-negative
        lat = max(1.0, lat)
        q = max(0.0, min(1.0, q))
        return lat, q

    def utility(self, latency_ms: float, quality: float) -> float:
        """Utility to maximize. Higher is better."""
        norm_lat = latency_ms / max(1.0, self.latency_baseline_ms)
        return quality - self.lambda_ * norm_lat

    def to_dict(self) -> Dict:
        return {
            "latency_weights": list(self.latency_weights),
            "quality_weights": list(self.quality_weights),
            "feature_names": list(self.feature_names),
            "candidate_plans": list(self.candidate_plans),
            "latency_baseline_ms": self.latency_baseline_ms,
            "quality_baseline": self.quality_baseline,
            "lambda": self.lambda_,
            "metrics": dict(self.metrics),
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "CostModel":
        return cls(
            latency_weights=list(d["latency_weights"]),
            quality_weights=list(d["quality_weights"]),
            feature_names=list(d["feature_names"]),
            candidate_plans=list(d["candidate_plans"]),
            latency_baseline_ms=float(d["latency_baseline_ms"]),
            quality_baseline=float(d["quality_baseline"]),
            lambda_=float(d.get("lambda", 0.5)),
            metrics=dict(d.get("metrics", {})),
        )

    def save(self, path: str) -> None:
        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "CostModel":
        with open(path, "r") as f:
            return cls.from_dict(json.load(f))


# ── Query optimizer ────────────────────────────────────────────────────────

class QueryOptimizer:
    """
    Cost-based query optimizer that selects a retrieval plan based on
    query characteristics.

    Usage:
        # Static lookup (75% mode):
        optimizer = QueryOptimizer()                          # built-in defaults
        optimizer = QueryOptimizer(lookup_path="lookup.json") # profiling-derived

        # Trained cost model (100% mode):
        optimizer = QueryOptimizer(cost_model_path="cost_model.json")

    When a cost model is supplied it takes precedence; the static lookup is
    kept as a fallback for query types the trained model was not evaluated on.
    """

    def __init__(
        self,
        lookup_path: Optional[str] = None,
        cost_model_path: Optional[str] = None,
        lambda_override: Optional[float] = None,
    ):
        # Static lookup (always loaded as fallback)
        if lookup_path and os.path.exists(lookup_path):
            self.lookup = self._load_lookup(lookup_path)
        else:
            self.lookup = _DEFAULT_LOOKUP

        # Trained cost model (optional)
        self.cost_model: Optional[CostModel] = None
        self._plan_registry: Dict[str, Dict] = {}
        if cost_model_path and os.path.exists(cost_model_path):
            self.cost_model = CostModel.load(cost_model_path)
            if lambda_override is not None:
                self.cost_model.lambda_ = float(lambda_override)
            self._plan_registry = self._load_plan_registry(self.cost_model.candidate_plans)
        self.mode = "cost_model" if self.cost_model else "static_lookup"

    # -- plan/lookup loading --------------------------------------------------

    @staticmethod
    def _load_lookup(path: str) -> Dict[str, Dict]:
        """Load a profiling-derived lookup table and convert plan names to configs."""
        from scripts.profile_retrieval_plans import PLANS
        with open(path, "r") as f:
            raw = json.load(f)

        lookup = {}
        for qtype, plan_name in raw.items():
            if plan_name in PLANS:
                plan_def = PLANS[plan_name]
                lookup[qtype] = {
                    "name": plan_name,
                    "weights": plan_def["weights"],
                    "rerank": plan_def["rerank"],
                    "label": plan_def["label"],
                }
            else:
                lookup[qtype] = _DEFAULT_LOOKUP.get(qtype, _DEFAULT_LOOKUP["semantic"])
        return lookup

    @staticmethod
    def _load_plan_registry(plan_names: List[str]) -> Dict[str, Dict]:
        """Pull weights/labels for each candidate plan from the profiling PLANS dict."""
        from scripts.profile_retrieval_plans import PLANS
        registry: Dict[str, Dict] = {}
        for name in plan_names:
            if name in PLANS:
                registry[name] = {
                    "name": name,
                    "weights": PLANS[name]["weights"],
                    "rerank": PLANS[name]["rerank"],
                    "label": PLANS[name]["label"],
                }
        return registry

    # -- selection ------------------------------------------------------------

    def select_plan(self, query: str) -> RetrievalPlan:
        """Classify a query and return the optimal retrieval plan."""
        features = extract_features(query)

        if self.cost_model is not None and self._plan_registry:
            name, cfg, _, _, _ = self._score_plans(features)
            return RetrievalPlan(
                name=cfg["name"], weights=cfg["weights"],
                rerank=cfg["rerank"], label=cfg["label"],
            )

        # Static lookup fallback
        plan_cfg = self.lookup.get(
            features.query_type,
            self.lookup.get("semantic", _DEFAULT_LOOKUP["semantic"]),
        )
        return RetrievalPlan(
            name=plan_cfg["name"], weights=plan_cfg["weights"],
            rerank=plan_cfg["rerank"], label=plan_cfg["label"],
        )

    def _score_plans(self, features: QueryFeatures):
        """
        Score every candidate plan under the trained cost model.
        Returns (best_name, best_cfg, best_util, pred_lat, pred_q) plus the
        full breakdown is obtainable via score_all().
        """
        scores = self.score_all_plans(features)
        best = max(scores, key=lambda s: s["utility"])
        return best["name"], best["config"], best["utility"], best["latency_ms"], best["quality"]

    def score_all_plans(self, features: QueryFeatures) -> List[Dict]:
        """Predict latency/quality/utility for every candidate plan. Used by reports."""
        if self.cost_model is None:
            return []
        out: List[Dict] = []
        for name, cfg in self._plan_registry.items():
            vec = feature_vector(features, cfg["weights"], cfg["rerank"])
            lat, q = self.cost_model.predict(vec)
            util = self.cost_model.utility(lat, q)
            out.append({
                "name": name, "config": cfg,
                "latency_ms": lat, "quality": q, "utility": util,
            })
        return out

    def explain(self, query: str) -> str:
        """Return a human-readable explanation of the plan selection."""
        features = extract_features(query)
        plan = self.select_plan(query)
        active = plan.active_retrievers()

        lines = [
            f"Query: {query}",
            f"  Mode: {self.mode}",
            f"  Type: {features.query_type}",
            f"  Features: {features.content_token_count} content tokens, "
            f"keyword_density={features.keyword_density:.2f}, "
            f"specificity={features.avg_term_specificity:.2f}",
            f"  Plan: {plan.label}",
            f"  Retrievers: {', '.join(active)}",
            f"  Reranking: {'yes' if plan.rerank else 'no'}",
        ]

        if self.cost_model is not None:
            lines.append("  Candidate scores (utility = quality - λ·lat/baseline):")
            rows = self.score_all_plans(features)
            for row in sorted(rows, key=lambda r: r["utility"], reverse=True):
                marker = "*" if row["name"] == plan.name else " "
                lines.append(
                    f"   {marker} {row['config']['label']:<25s} "
                    f"lat={row['latency_ms']:6.1f}ms  "
                    f"q={row['quality']:.3f}  "
                    f"util={row['utility']:+.3f}"
                )
        return "\n".join(lines)
