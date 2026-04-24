"""
generate_cost_model_report.py

Charts and text summary for the trained cost-based QueryOptimizer.

Reads:
  results/profiling/profiling_results.json       (raw profiling rows)
  results/profiling/cost_model.json              (saved model from train_cost_model.py)
  results/profiling/cost_model_cv.json           (LOO-CV predictions from train_cost_model.py)
  results/profiling/lookup_table.json            (static lookup for comparison)

Writes (into --output, default results/profiling/charts):
  cost_model_calibration.png       pred vs actual scatter for latency and quality
  cost_model_feature_weights.png   learned coefficient bars
  cost_model_plan_selection.png    static vs trained plan selection breakdown
  cost_model_report.txt            text summary

Usage:
  python -m scripts.generate_cost_model_report
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import defaultdict, Counter
from typing import Dict, List

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("Warning: matplotlib not installed. Generating text report only.")

from src.query_optimizer import (
    CostModel,
    QueryOptimizer,
    extract_features,
    feature_vector,
)
from scripts.profile_retrieval_plans import PLANS


# ── Data loading ───────────────────────────────────────────────────────────

def load_all(input_dir: pathlib.Path):
    with open(input_dir / "profiling_results.json") as f:
        results = json.load(f)
    model = CostModel.load(str(input_dir / "cost_model.json"))
    with open(input_dir / "cost_model_cv.json") as f:
        cv = json.load(f)
    with open(input_dir / "lookup_table.json") as f:
        lookup = json.load(f)
    return results, model, cv, lookup


# ── Chart 1: calibration (predicted vs actual) ─────────────────────────────

def plot_calibration(cv: Dict, output_dir: pathlib.Path):
    if not HAS_MPL:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Latency
    ax = axes[0]
    lat_true = cv["lat_true"]
    lat_pred = cv["lat_pred"]
    # Color reranked rows differently to show the regime split
    plans = cv.get("plan_by_row", [])
    colors = ["#DD8452" if "rerank" in p else "#4C72B0" for p in plans]
    ax.scatter(lat_true, lat_pred, c=colors, s=50, alpha=0.75, edgecolors="black", linewidths=0.4)
    lo = min(min(lat_true), min(lat_pred))
    hi = max(max(lat_true), max(lat_pred))
    ax.plot([lo, hi], [lo, hi], "k--", alpha=0.5, label="y = x")
    ax.set_xlabel("Actual latency (ms)")
    ax.set_ylabel("Predicted latency (ms)")
    ax.set_title("Latency calibration (LOO-CV)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Quality
    ax = axes[1]
    q_true = cv["q_true"]
    q_pred = cv["q_pred"]
    ax.scatter(q_true, q_pred, c=colors, s=50, alpha=0.75, edgecolors="black", linewidths=0.4)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="y = x")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Actual HR@10")
    ax.set_ylabel("Predicted HR@10")
    ax.set_title("Quality calibration (LOO-CV)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.suptitle("Cost model — predicted vs actual (leave-one-query-out)", y=1.02)
    plt.tight_layout()
    path = output_dir / "cost_model_calibration.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ── Chart 2: feature weights ───────────────────────────────────────────────

def plot_feature_weights(model: CostModel, output_dir: pathlib.Path):
    if not HAS_MPL:
        return

    names = model.feature_names
    lat_w = model.latency_weights
    q_w = model.quality_weights

    # Skip the bias term for a cleaner plot
    if names and names[-1] == "bias":
        names = names[:-1]
        lat_w = lat_w[:-1]
        q_w = q_w[:-1]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    pos = list(range(len(names)))
    colors = ["#4C72B0" if w >= 0 else "#DD8452" for w in lat_w]
    ax.barh(pos, lat_w, color=colors, edgecolor="black", linewidth=0.3)
    ax.axvline(0, color="black", linewidth=0.7)
    ax.set_yticks(pos)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Weight (ms per unit feature)")
    ax.set_title("Latency regressor — learned coefficients")

    ax = axes[1]
    colors = ["#4C72B0" if w >= 0 else "#DD8452" for w in q_w]
    ax.barh(pos, q_w, color=colors, edgecolor="black", linewidth=0.3)
    ax.axvline(0, color="black", linewidth=0.7)
    ax.set_yticks(pos)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Weight (HR@10 per unit feature)")
    ax.set_title("Quality regressor — learned coefficients")

    plt.tight_layout()
    path = output_dir / "cost_model_feature_weights.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


# ── Chart 3: plan selection breakdown ──────────────────────────────────────

def plot_plan_selection(
    results: List[Dict], model: CostModel, lookup: Dict[str, str],
    output_dir: pathlib.Path,
):
    if not HAS_MPL:
        return

    # Recreate what each optimizer would choose per query
    static = QueryOptimizer()  # defaults (no file access needed)
    # Give the static optimizer the profiling-derived lookup
    static.lookup = {
        qt: {
            "name": pn, "weights": PLANS[pn]["weights"],
            "rerank": PLANS[pn]["rerank"], "label": PLANS[pn]["label"],
        }
        for qt, pn in lookup.items() if pn in PLANS
    }

    # Build a trained optimizer with this exact model in memory
    trained = QueryOptimizer()
    trained.cost_model = model
    trained._plan_registry = QueryOptimizer._load_plan_registry(model.candidate_plans)
    trained.mode = "cost_model"

    seen_qs = {}  # qid -> question text
    for r in results:
        seen_qs.setdefault(r["query_id"], r["question"])

    static_choices = Counter()
    trained_choices = Counter()
    static_vs_trained: List[Dict] = []

    for qid, question in seen_qs.items():
        s_plan = static.select_plan(question).name
        t_plan = trained.select_plan(question).name
        static_choices[s_plan] += 1
        trained_choices[t_plan] += 1
        static_vs_trained.append({"qid": qid, "static": s_plan, "trained": t_plan})

    all_plan_names = sorted(set(list(static_choices) + list(trained_choices)))
    labels = [PLANS[p]["label"] for p in all_plan_names]
    s_counts = [static_choices[p] for p in all_plan_names]
    t_counts = [trained_choices[p] for p in all_plan_names]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = list(range(len(all_plan_names)))
    width = 0.38
    ax.bar([xi - width / 2 for xi in x], s_counts, width,
           label="Static lookup", color="#4C72B0", edgecolor="black", linewidth=0.3)
    ax.bar([xi + width / 2 for xi in x], t_counts, width,
           label="Trained cost model", color="#55A868", edgecolor="black", linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Number of benchmark queries")
    ax.set_title("Plan selection: static lookup vs trained cost model")
    ax.legend()

    for xi, c in zip(x, s_counts):
        if c > 0:
            ax.text(xi - width / 2, c + 0.05, str(c), ha="center", fontsize=9)
    for xi, c in zip(x, t_counts):
        if c > 0:
            ax.text(xi + width / 2, c + 0.05, str(c), ha="center", fontsize=9)

    plt.tight_layout()
    path = output_dir / "cost_model_plan_selection.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")

    return static_vs_trained


# ── Text report ────────────────────────────────────────────────────────────

def generate_text_report(
    results: List[Dict], model: CostModel, cv: Dict, lookup: Dict[str, str],
    static_vs_trained: List[Dict], output_dir: pathlib.Path,
):
    lines: List[str] = []
    lines.append("=" * 78)
    lines.append("  TokenSmith Cost-Model Report (100% goal)")
    lines.append("=" * 78)
    lines.append("")
    m = model.metrics
    lines.append("1. MODEL CONFIG")
    lines.append("-" * 78)
    lines.append(f"  Candidate plans  : {', '.join(model.candidate_plans)}")
    lines.append(f"  # features       : {len(model.feature_names)}")
    lines.append(f"  # training rows  : {int(m.get('n_train_rows', 0))}  ({int(m.get('n_queries', 0))} unique queries)")
    lines.append(f"  Ridge α          : {m.get('alpha')}")
    lines.append(f"  Utility λ        : {m.get('lambda')}")
    lines.append(f"  Baseline latency : {model.latency_baseline_ms:.1f}ms (FAISS + rerank)")
    lines.append(f"  Baseline HR@10   : {model.quality_baseline:.4f}")
    lines.append("")

    lines.append("2. LOO-CV GENERALIZATION")
    lines.append("-" * 78)
    lines.append(f"  Latency : RMSE={m.get('cv_latency_rmse_ms', 0):.2f}ms  "
                 f"MAE={m.get('cv_latency_mae_ms', 0):.2f}ms  "
                 f"R²={m.get('cv_latency_r2', 0):+.3f}")
    lines.append(f"  Quality : RMSE={m.get('cv_quality_rmse', 0):.4f}   "
                 f"MAE={m.get('cv_quality_mae', 0):.4f}   "
                 f"R²={m.get('cv_quality_r2', 0):+.3f}")
    lines.append(f"  Top-1 plan accuracy (on held-out queries): "
                 f"{m.get('cv_top1_plan_accuracy', 0):.3f}")
    lines.append(f"  Avg HR@10 recovered by predicted-best plan: "
                 f"{m.get('cv_avg_hr_recovered', 0):.4f}")
    lines.append("")

    lines.append("3. LEARNED COEFFICIENTS")
    lines.append("-" * 78)
    lines.append(f"  {'feature':<25s}  {'lat_w':>10s}  {'q_w':>10s}")
    for name, wl, wq in zip(model.feature_names, model.latency_weights, model.quality_weights):
        lines.append(f"  {name:<25s}  {wl:+10.3f}  {wq:+10.4f}")
    lines.append("")

    lines.append("4. STATIC vs TRAINED PLAN SELECTION")
    lines.append("-" * 78)
    lines.append(f"  {'Query ID':<25s}  {'Static':<18s}  {'Trained':<18s}  {'Agreement':>10s}")
    n_agree = 0
    for row in static_vs_trained:
        agree = row["static"] == row["trained"]
        if agree:
            n_agree += 1
        lines.append(
            f"  {row['qid']:<25s}  {row['static']:<18s}  {row['trained']:<18s}  "
            f"{'yes' if agree else 'no':>10s}"
        )
    total = len(static_vs_trained) or 1
    lines.append("")
    lines.append(f"  Agreement rate: {n_agree}/{total} = {n_agree/total:.1%}")
    lines.append("")

    # Estimated served latency: pick predicted best per query, look up that plan's
    # actual measured latency from the profiling rows.
    lines.append("5. ESTIMATED SERVED LATENCY (avg over benchmark)")
    lines.append("-" * 78)
    trained = QueryOptimizer()
    trained.cost_model = model
    trained._plan_registry = QueryOptimizer._load_plan_registry(model.candidate_plans)
    trained.mode = "cost_model"
    static = QueryOptimizer()
    static.lookup = {
        qt: {
            "name": pn, "weights": PLANS[pn]["weights"],
            "rerank": PLANS[pn]["rerank"], "label": PLANS[pn]["label"],
        }
        for qt, pn in lookup.items() if pn in PLANS
    }

    def mean_lat_for_selection(opt):
        seen_qs = {}
        for r in results:
            seen_qs.setdefault(r["query_id"], r["question"])
        per_q = []
        per_q_hr = []
        for qid, q in seen_qs.items():
            plan = opt.select_plan(q).name
            # Find measured latency for this (qid, plan) pair
            for r in results:
                if r["query_id"] == qid and r["plan"] == plan:
                    per_q.append(r["latency_ms"])
                    per_q_hr.append(r["hit_rate_at_10"])
                    break
        return (sum(per_q) / len(per_q)) if per_q else 0.0, (sum(per_q_hr) / len(per_q_hr)) if per_q_hr else 0.0

    static_lat, static_hr = mean_lat_for_selection(static)
    trained_lat, trained_hr = mean_lat_for_selection(trained)
    baseline = model.latency_baseline_ms
    lines.append(f"  Baseline (FAISS + rerank)  : {baseline:7.1f}ms   HR@10={model.quality_baseline:.4f}")
    lines.append(f"  Static lookup              : {static_lat:7.1f}ms   HR@10={static_hr:.4f}   "
                 f"reduction={(1 - static_lat / baseline) * 100:5.1f}%")
    lines.append(f"  Trained cost model         : {trained_lat:7.1f}ms   HR@10={trained_hr:.4f}   "
                 f"reduction={(1 - trained_lat / baseline) * 100:5.1f}%")
    lines.append("")
    lines.append("=" * 78)

    report = "\n".join(lines)
    path = output_dir / "cost_model_report.txt"
    with open(path, "w") as f:
        f.write(report)
    print(f"  Saved {path}")
    print()
    print(report)


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Cost-model report + charts")
    parser.add_argument("--input", default="results/profiling")
    parser.add_argument("--output", default="results/profiling/charts")
    args = parser.parse_args()

    import os
    os.chdir(PROJECT_ROOT)
    input_dir = pathlib.Path(args.input)
    output_dir = pathlib.Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading cost model artefacts...")
    results, model, cv, lookup = load_all(input_dir)
    print(f"  {len(results)} profiling rows, {len(model.feature_names)} features, "
          f"{len(model.candidate_plans)} candidate plans")

    print("\nGenerating charts...")
    plot_calibration(cv, output_dir)
    plot_feature_weights(model, output_dir)
    svt = plot_plan_selection(results, model, lookup, output_dir) or []

    print("\nGenerating text report...")
    generate_text_report(results, model, cv, lookup, svt, output_dir)


if __name__ == "__main__":
    main()
