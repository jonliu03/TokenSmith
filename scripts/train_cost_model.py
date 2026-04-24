"""
train_cost_model.py

Trains the cost model used by the 100%-goal cost-based QueryOptimizer.

Uses the profiling results from profile_retrieval_plans.py. Each row is a
(query, plan) pair with measured latency_ms and hit_rate_at_10. We fit two
Ridge regressors:

  latency_ms      <- f_lat(query_features, plan_features)
  hit_rate_at_10  <- f_q  (query_features, plan_features)

Both models use the shared feature layout defined in src/query_optimizer.py
(FEATURE_NAMES). A closed-form Ridge solution keeps the training stack
to numpy only — no sklearn dependency.

Leave-one-query-out cross-validation is used to (a) pick the regularization
strength alpha and (b) produce unbiased generalization estimates for the
report. The utility coefficient lambda is chosen on the same CV to maximize
the fraction of queries where the predicted-best plan matches the truly best
(non-reranked) plan.

Usage:
  python -m scripts.train_cost_model
  python -m scripts.train_cost_model --results results/profiling/profiling_results.json
  python -m scripts.train_cost_model --output results/profiling/cost_model.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.query_optimizer import (
    CostModel,
    FEATURE_NAMES,
    extract_features,
    feature_vector,
)
from scripts.profile_retrieval_plans import PLANS


# Plans the optimizer may choose at serving time. We exclude reranked plans:
# the --fast mode is about reducing latency, and cross-encoder rerank adds
# 100-200ms of overhead that dwarfs any plausible latency saving from
# retriever selection. Reranked rows are still used as *training* data since
# they help the quality regressor learn the rerank_flag coefficient.
CANDIDATE_PLAN_NAMES: List[str] = [
    "faiss_only", "bm25_only", "faiss_bm25", "full_ensemble",
]


# ── Ridge regression (closed form) ─────────────────────────────────────────

def ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """
    Closed-form Ridge: w = (XᵀX + αI)⁻¹ Xᵀy. The last feature is the bias
    column and is NOT regularized.
    """
    D = X.shape[1]
    reg = alpha * np.eye(D)
    reg[-1, -1] = 0.0  # don't penalize the bias
    A = X.T @ X + reg
    b = X.T @ y
    return np.linalg.solve(A, b)


def ridge_predict(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    return X @ w


# ── Dataset construction ───────────────────────────────────────────────────

def build_dataset(results: List[Dict]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Build the training matrices from profiling results.
    Returns (X, y_latency, y_quality, query_ids_per_row).
    """
    X_rows: List[List[float]] = []
    y_lat: List[float] = []
    y_q: List[float] = []
    qids: List[str] = []

    for r in results:
        plan_name = r["plan"]
        if plan_name not in PLANS:
            continue
        plan_cfg = PLANS[plan_name]
        features = extract_features(r["question"])
        vec = feature_vector(features, plan_cfg["weights"], plan_cfg["rerank"])
        X_rows.append(vec)
        y_lat.append(r["latency_ms"])
        y_q.append(r["hit_rate_at_10"])
        qids.append(r["query_id"])

    X = np.array(X_rows, dtype=np.float64)
    return X, np.array(y_lat), np.array(y_q), qids


# ── Metrics ────────────────────────────────────────────────────────────────

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


# ── Leave-one-query-out CV ─────────────────────────────────────────────────

def loo_cv(
    X: np.ndarray, y_lat: np.ndarray, y_q: np.ndarray, qids: List[str],
    alpha: float,
) -> Dict[str, Any]:
    """Returns averaged CV metrics and per-row held-out predictions."""
    unique_qids = sorted(set(qids))
    qids_arr = np.array(qids)

    all_lat_true, all_lat_pred = [], []
    all_q_true, all_q_pred = [], []
    held_idx: List[int] = []

    for held in unique_qids:
        train_mask = qids_arr != held
        test_mask = ~train_mask

        w_lat = ridge_fit(X[train_mask], y_lat[train_mask], alpha)
        w_q = ridge_fit(X[train_mask], y_q[train_mask], alpha)

        lat_pred = ridge_predict(X[test_mask], w_lat)
        q_pred = ridge_predict(X[test_mask], w_q)

        all_lat_true.extend(y_lat[test_mask].tolist())
        all_lat_pred.extend(lat_pred.tolist())
        all_q_true.extend(y_q[test_mask].tolist())
        all_q_pred.extend(q_pred.tolist())
        held_idx.extend(np.where(test_mask)[0].tolist())

    lat_true = np.array(all_lat_true)
    lat_pred = np.array(all_lat_pred)
    q_true = np.array(all_q_true)
    q_pred = np.array(all_q_pred)

    return {
        "latency_rmse": rmse(lat_true, lat_pred),
        "latency_mae": mae(lat_true, lat_pred),
        "latency_r2": r2(lat_true, lat_pred),
        "quality_rmse": rmse(q_true, q_pred),
        "quality_mae": mae(q_true, q_pred),
        "quality_r2": r2(q_true, q_pred),
        "held_idx": held_idx,
        "lat_true": lat_true.tolist(),
        "lat_pred": lat_pred.tolist(),
        "q_true": q_true.tolist(),
        "q_pred": q_pred.tolist(),
    }


def pick_alpha(
    X: np.ndarray, y_lat: np.ndarray, y_q: np.ndarray, qids: List[str],
    alphas: List[float],
) -> Tuple[float, Dict[float, Dict[str, float]]]:
    """Pick the alpha that minimizes the mean of normalized latency/quality RMSEs."""
    lat_scale = float(np.std(y_lat)) or 1.0
    q_scale = float(np.std(y_q)) or 1.0

    scores: Dict[float, Dict[str, float]] = {}
    best_alpha = alphas[0]
    best_score = float("inf")
    for a in alphas:
        cv = loo_cv(X, y_lat, y_q, qids, a)
        s = (cv["latency_rmse"] / lat_scale) + (cv["quality_rmse"] / q_scale)
        scores[a] = {
            "combined": s,
            "latency_rmse": cv["latency_rmse"],
            "quality_rmse": cv["quality_rmse"],
        }
        if s < best_score:
            best_score = s
            best_alpha = a
    return best_alpha, scores


# ── Plan selection via CV predictions ──────────────────────────────────────

def pick_lambda(
    cv: Dict[str, Any],
    results: List[Dict],
    qids: List[str],
    baseline_lat: float,
    candidate_plans: List[str],
    lambdas: List[float],
) -> Tuple[float, Dict[float, Dict[str, float]]]:
    """
    Choose lambda on LOO-CV predictions: for each held-out query, which
    candidate plan has the highest predicted utility, and how often does
    that match the plan that actually delivered the best HR@10?
    """
    held_idx = cv["held_idx"]
    lat_pred = cv["lat_pred"]
    q_pred = cv["q_pred"]

    # Re-index: for each held-out row, also record the plan name
    plan_by_row = [results[i]["plan"] for i in held_idx]
    qid_by_row = [results[i]["query_id"] for i in held_idx]

    # Truth: for each query, which candidate plan had the highest measured HR@10
    truth: Dict[str, str] = {}
    for r in results:
        if r["plan"] not in candidate_plans:
            continue
        qid = r["query_id"]
        if qid not in truth or r["hit_rate_at_10"] > _row_by_plan(results, qid, truth[qid]).get("hit_rate_at_10", -1):
            truth[qid] = r["plan"]

    scores: Dict[float, Dict[str, float]] = {}
    best_lambda = lambdas[0]
    best_top1 = -1.0

    for lam in lambdas:
        # Bucket predictions by query
        preds_by_qid: Dict[str, Dict[str, float]] = defaultdict(dict)
        for i, (qid, pn, lp, qp) in enumerate(zip(qid_by_row, plan_by_row, lat_pred, q_pred)):
            if pn not in candidate_plans:
                continue
            utility = qp - lam * (lp / max(1.0, baseline_lat))
            preds_by_qid[qid][pn] = utility

        top1_hits = 0
        hr_recovered = []
        for qid, plan_utils in preds_by_qid.items():
            predicted_best = max(plan_utils, key=plan_utils.get)
            if predicted_best == truth.get(qid):
                top1_hits += 1
            hr_recovered.append(
                _row_by_plan(results, qid, predicted_best).get("hit_rate_at_10", 0.0)
            )

        n = len(preds_by_qid) or 1
        scores[lam] = {
            "top1_accuracy": top1_hits / n,
            "avg_hr_recovered": sum(hr_recovered) / max(1, len(hr_recovered)),
        }
        if scores[lam]["top1_accuracy"] > best_top1:
            best_top1 = scores[lam]["top1_accuracy"]
            best_lambda = lam

    return best_lambda, scores


def _row_by_plan(results: List[Dict], qid: str, plan: str) -> Dict:
    for r in results:
        if r["query_id"] == qid and r["plan"] == plan:
            return r
    return {}


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train the cost-model QueryOptimizer")
    parser.add_argument("--results", default="results/profiling/profiling_results.json")
    parser.add_argument("--output", default="results/profiling/cost_model.json")
    parser.add_argument("--alphas", default="0.01,0.1,1.0,5.0,25.0",
                        help="Comma-separated Ridge alphas to grid-search")
    parser.add_argument("--lambdas", default="0.0,0.1,0.25,0.5,1.0,2.0",
                        help="Comma-separated utility lambdas to grid-search")
    args = parser.parse_args()

    import os
    os.chdir(PROJECT_ROOT)

    with open(args.results) as f:
        results = json.load(f)
    print(f"Loaded {len(results)} profiling rows.")

    X, y_lat, y_q, qids = build_dataset(results)
    print(f"Built dataset: X={X.shape}, y_lat={y_lat.shape}, y_q={y_q.shape}")
    print(f"Features ({len(FEATURE_NAMES)}): {FEATURE_NAMES}")

    # Alpha grid search via LOO CV
    alphas = [float(a) for a in args.alphas.split(",")]
    print(f"\nGrid-searching Ridge alpha in {alphas}...")
    best_alpha, alpha_scores = pick_alpha(X, y_lat, y_q, qids, alphas)
    print(f"  Best alpha = {best_alpha}")
    for a, s in alpha_scores.items():
        flag = " *" if a == best_alpha else "  "
        print(f"   {flag} α={a:<8}  lat_rmse={s['latency_rmse']:6.2f}  q_rmse={s['quality_rmse']:.4f}")

    # CV at best alpha gives us generalization metrics
    cv = loo_cv(X, y_lat, y_q, qids, best_alpha)
    print(f"\nLOO-CV @ α={best_alpha}:")
    print(f"  Latency:  RMSE={cv['latency_rmse']:6.2f}ms  MAE={cv['latency_mae']:6.2f}ms  R²={cv['latency_r2']:+.3f}")
    print(f"  Quality:  RMSE={cv['quality_rmse']:.4f}     MAE={cv['quality_mae']:.4f}     R²={cv['quality_r2']:+.3f}")

    # Baseline latency for utility normalization:
    # use the default TokenSmith config (FAISS + cross-encoder rerank).
    baseline_rows = [r for r in results if r["plan"] == "faiss_only_rerank"]
    if not baseline_rows:
        baseline_rows = [r for r in results if r["plan"] == "full_ensemble_rerank"]
    baseline_lat = float(np.mean([r["latency_ms"] for r in baseline_rows])) if baseline_rows else float(np.mean(y_lat))
    baseline_q = float(np.mean([r["hit_rate_at_10"] for r in baseline_rows])) if baseline_rows else float(np.mean(y_q))
    print(f"\nBaseline (FAISS+Rerank): {baseline_lat:.1f}ms, HR@10={baseline_q:.3f}")

    # Lambda grid search using CV predictions
    lambdas = [float(l) for l in args.lambdas.split(",")]
    print(f"\nGrid-searching utility λ in {lambdas}...")
    best_lambda, lam_scores = pick_lambda(cv, results, qids, baseline_lat, CANDIDATE_PLAN_NAMES, lambdas)
    print(f"  Best λ = {best_lambda}")
    for lam, s in lam_scores.items():
        flag = " *" if lam == best_lambda else "  "
        print(f"   {flag} λ={lam:<5}  top1_acc={s['top1_accuracy']:.3f}  avg_recovered_HR={s['avg_hr_recovered']:.3f}")

    # Final fit on the full dataset
    w_lat = ridge_fit(X, y_lat, best_alpha)
    w_q = ridge_fit(X, y_q, best_alpha)

    model = CostModel(
        latency_weights=w_lat.tolist(),
        quality_weights=w_q.tolist(),
        feature_names=FEATURE_NAMES,
        candidate_plans=CANDIDATE_PLAN_NAMES,
        latency_baseline_ms=baseline_lat,
        quality_baseline=baseline_q,
        lambda_=best_lambda,
        metrics={
            "alpha": best_alpha,
            "lambda": best_lambda,
            "n_train_rows": int(X.shape[0]),
            "n_queries": len(set(qids)),
            "cv_latency_rmse_ms": cv["latency_rmse"],
            "cv_latency_mae_ms": cv["latency_mae"],
            "cv_latency_r2": cv["latency_r2"],
            "cv_quality_rmse": cv["quality_rmse"],
            "cv_quality_mae": cv["quality_mae"],
            "cv_quality_r2": cv["quality_r2"],
            "cv_top1_plan_accuracy": lam_scores[best_lambda]["top1_accuracy"],
            "cv_avg_hr_recovered": lam_scores[best_lambda]["avg_hr_recovered"],
        },
    )

    model.save(args.output)
    print(f"\nSaved cost model to {args.output}")

    # Store CV predictions for the report script
    cv_out = {
        "held_idx": cv["held_idx"],
        "lat_true": cv["lat_true"],
        "lat_pred": cv["lat_pred"],
        "q_true": cv["q_true"],
        "q_pred": cv["q_pred"],
        "plan_by_row": [results[i]["plan"] for i in cv["held_idx"]],
        "qid_by_row": [results[i]["query_id"] for i in cv["held_idx"]],
        "qtype_by_row": [results[i].get("query_type", "unknown") for i in cv["held_idx"]],
        "alpha_scores": {str(k): v for k, v in alpha_scores.items()},
        "lambda_scores": {str(k): v for k, v in lam_scores.items()},
    }
    cv_path = pathlib.Path(args.output).parent / "cost_model_cv.json"
    with open(cv_path, "w") as f:
        json.dump(cv_out, f, indent=2)
    print(f"Saved CV predictions to {cv_path}")

    # Show learned coefficients for the report
    print("\nLearned coefficients:")
    print(f"  {'feature':<25s}  {'lat_w':>10s}  {'q_w':>10s}")
    print("  " + "-" * 50)
    for name, wl, wq in zip(FEATURE_NAMES, w_lat, w_q):
        print(f"  {name:<25s}  {wl:+10.3f}  {wq:+10.4f}")


if __name__ == "__main__":
    main()
