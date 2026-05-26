"""
Executive Report Generator
Produces stakeholder-ready analytical summaries from MLOps pipeline outputs.
Translates complex ML outputs into actionable business insights.
"""
import os
import json
import warnings
import numpy as np
import pandas as pd
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns

warnings.filterwarnings("ignore")

PALETTE = {
    "blue":   "#2E75B6",
    "red":    "#C93828",
    "green":  "#0A8F5C",
    "orange": "#B87200",
    "gray":   "#595959",
    "light":  "#E6EAF0",
}


def load_outputs(output_dir: str = "outputs") -> dict:
    data = {}
    for fname in ["training_results.json", "drift_report.json", "monitoring_report.json"]:
        path = os.path.join(output_dir, fname)
        if os.path.exists(path):
            with open(path) as f:
                data[fname.replace(".json","")] = json.load(f)
    return data


def generate_model_comparison_chart(training_results: dict, output_dir: str):
    """Bar chart comparing all trained models on key metrics"""
    model_data = training_results.get("model_results", {})
    if not model_data:
        return

    models   = list(model_data.keys())
    metrics  = ["roc_auc", "f1_score", "accuracy"]
    labels   = ["ROC-AUC", "F1 Score", "Accuracy"]
    champion = training_results.get("champion_model", "")

    x  = np.arange(len(models))
    w  = 0.25

    fig, ax = plt.subplots(figsize=(14, 7))
    colors = [PALETTE["blue"], PALETTE["green"], PALETTE["orange"]]

    for i, (metric, label, color) in enumerate(zip(metrics, labels, colors)):
        vals = [model_data[m].get(metric, 0) for m in models]
        bars = ax.bar(x + i*w, vals, w, label=label, color=color, alpha=0.85, edgecolor="white")

        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_title("Model Comparison — Training Performance Across All Algorithms",
                 fontsize=14, fontweight="bold", pad=15)
    ax.set_xticks(x + w)
    ax.set_xticklabels(models, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=10)
    ax.axhline(0.80, color="red", linestyle="--", lw=1, alpha=0.5, label="Performance Target")
    ax.spines[["top","right"]].set_visible(False)

    # Highlight champion
    try:
        champ_idx = models.index(champion)
        ax.axvspan(champ_idx + w - 0.5*w, champ_idx + 2*w + 0.5*w,
                   alpha=0.08, color=PALETTE["green"], label="Champion Model")
        ax.text(champ_idx + w, 1.05, "★ Champion", ha="center", fontsize=9,
                color=PALETTE["green"], fontweight="bold")
    except (ValueError, TypeError):
        pass

    plt.tight_layout()
    path = os.path.join(output_dir, "model_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Reporter] Model comparison chart → {path}")


def generate_executive_summary_chart(outputs: dict, output_dir: str):
    """
    One-page executive summary visual with KPIs, drift status, and recommendations.
    Designed for stakeholder reporting — no ML jargon.
    """
    fig = plt.figure(figsize=(16, 10))
    fig.patch.set_facecolor("#F8F9FA")
    fig.suptitle("MLOps Lifecycle Engine — Executive Summary Report",
                 fontsize=18, fontweight="bold", y=0.98, color=PALETTE["blue"])

    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.55, wspace=0.4)

    # ── KPI Cards (top row) ──────────────────────────────────────────────────
    training = outputs.get("training_results", {})
    monitor  = outputs.get("monitoring_report", {})
    drift    = outputs.get("drift_report", {})

    kpis = [
        ("Champion AUC",      training.get("champion_auc", 0),           "roc_auc",  "higher is better"),
        ("Production AUC",    monitor.get("production_metrics", {}).get("roc_auc", 0), "roc_auc", "live performance"),
        ("Drifted Features",  drift.get("drifted_features", 0),          "count",    f"of {drift.get('total_features',10)} total"),
        ("Retraining Needed", drift.get("retraining_recommended", False), "bool",     "based on drift + performance"),
    ]

    kpi_colors = [PALETTE["blue"], PALETTE["blue"], PALETTE["orange"], PALETTE["red"]]

    for i, (label, value, kind, sub) in enumerate(kpis):
        ax = fig.add_subplot(gs[0, i])
        ax.set_facecolor("white")

        if kind == "bool":
            display = "YES" if value else "NO"
            color   = PALETTE["red"] if value else PALETTE["green"]
        elif kind == "count":
            display = str(int(value))
            color   = PALETTE["orange"] if value > 2 else PALETTE["green"]
        else:
            display = f"{value:.4f}" if isinstance(value, float) else str(value)
            color   = PALETTE["blue"]

        ax.text(0.5, 0.65, display, ha="center", va="center", fontsize=28,
                fontweight="bold", color=color, transform=ax.transAxes)
        ax.text(0.5, 0.30, label, ha="center", va="center", fontsize=11,
                fontweight="bold", color=PALETTE["gray"], transform=ax.transAxes)
        ax.text(0.5, 0.10, sub, ha="center", va="center", fontsize=8,
                color="#999999", transform=ax.transAxes, style="italic")

        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2)
        ax.set_xticks([]); ax.set_yticks([])

    # ── Performance Degradation Chart (bottom left) ──────────────────────────
    ax_deg = fig.add_subplot(gs[1, :2])

    ref_metrics  = monitor.get("reference_metrics", {})
    prod_metrics = monitor.get("production_metrics", {})
    metric_keys  = ["roc_auc", "f1_score", "accuracy", "precision", "recall"]
    metric_names = ["ROC-AUC", "F1 Score", "Accuracy", "Precision", "Recall"]

    ref_vals  = [ref_metrics.get(k, 0)  for k in metric_keys]
    prod_vals = [prod_metrics.get(k, 0) for k in metric_keys]
    degradations = [r - p for r, p in zip(ref_vals, prod_vals)]

    colors_deg = [PALETTE["red"] if d > 0.02 else PALETTE["green"] for d in degradations]
    bars = ax_deg.bar(metric_names, degradations, color=colors_deg, edgecolor="white", alpha=0.85)
    ax_deg.axhline(0, color="black", lw=0.8, alpha=0.5)
    ax_deg.axhline(0.05, color="orange", linestyle="--", lw=1, alpha=0.7, label="Alert Threshold (5%)")

    for bar, val in zip(bars, degradations):
        ax_deg.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + (0.002 if val >= 0 else -0.008),
                    f"{val:+.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax_deg.set_title("Performance Degradation: Reference → Production",
                     fontsize=12, fontweight="bold")
    ax_deg.set_ylabel("Performance Drop (Reference − Production)", fontsize=10)
    ax_deg.legend(fontsize=9); ax_deg.spines[["top","right"]].set_visible(False)

    # ── Drift Severity Gauge (bottom right) ─────────────────────────────────
    ax_gauge = fig.add_subplot(gs[1, 2:])

    drift_feature_details = drift.get("feature_drift_details", {})
    if drift_feature_details:
        psi_values = {k: v["psi"] for k, v in drift_feature_details.items()}
        sorted_feats = sorted(psi_values.items(), key=lambda x: x[1], reverse=True)
        feat_names = [f[0] for f in sorted_feats]
        feat_psi   = [f[1] for f in sorted_feats]
        bar_colors = [PALETTE["red"] if p > 0.20 else
                      PALETTE["orange"] if p > 0.10 else PALETTE["green"]
                      for p in feat_psi]

        ax_gauge.barh(feat_names, feat_psi, color=bar_colors, edgecolor="white", alpha=0.85)
        ax_gauge.axvline(0.20, color="red",    linestyle="--", lw=1.5, label="Significant (0.20)")
        ax_gauge.axvline(0.10, color="orange", linestyle=":",  lw=1.5, label="Moderate (0.10)")
        ax_gauge.set_title("Feature PSI Drift Scores", fontsize=12, fontweight="bold")
        ax_gauge.set_xlabel("PSI Score", fontsize=10)
        ax_gauge.legend(fontsize=9); ax_gauge.spines[["top","right"]].set_visible(False)

    # ── Footer ───────────────────────────────────────────────────────────────
    fig.text(0.5, 0.01,
             f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
             f"MLOps Lifecycle Engine | rajapalagummi.com",
             ha="center", fontsize=8, color="#999999", style="italic")

    path = os.path.join(output_dir, "executive_summary.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"[Reporter] Executive summary → {path}")


def generate_retraining_recommendation(outputs: dict, output_dir: str):
    """Structured retraining recommendation document"""
    drift    = outputs.get("drift_report", {})
    monitor  = outputs.get("monitoring_report", {})
    training = outputs.get("training_results", {})

    ref_auc  = monitor.get("reference_metrics", {}).get("roc_auc", 0)
    prod_auc = monitor.get("production_metrics", {}).get("roc_auc", 0)
    auc_drop = ref_auc - prod_auc

    recommendation = {
        "generated_at":             datetime.now().isoformat(),
        "retraining_recommended":   drift.get("retraining_recommended", False),
        "priority":                 "URGENT" if auc_drop > 0.05 else "MODERATE" if auc_drop > 0.02 else "LOW",
        "reasons": [],
        "champion_model":           training.get("champion_model", "Unknown"),
        "champion_training_auc":    training.get("champion_auc", 0),
        "production_auc":           prod_auc,
        "auc_degradation":          round(auc_drop, 4),
        "drifted_features":         drift.get("drifted_feature_list", []),
        "drift_severity":           drift.get("drift_severity", "UNKNOWN"),
        "recommended_actions": [
            "1. Collect fresh labeled data from current production period",
            "2. Retrain champion model architecture on combined historical + recent data",
            "3. Run A/B test: current champion vs retrained challenger",
            "4. Deploy challenger if AUC improvement >= 0.01 on holdout set",
            "5. Update reference dataset baseline for next drift detection cycle",
        ],
    }

    if drift.get("drifted_features", 0) >= 3:
        recommendation["reasons"].append(
            f"Covariate drift detected in {drift.get('drifted_features')} features "
            f"(severity: {drift.get('drift_severity')})"
        )
    if drift.get("label_drift", False):
        recommendation["reasons"].append("Label distribution shift detected in production data")
    if auc_drop > 0.02:
        recommendation["reasons"].append(
            f"AUC degradation of {auc_drop:.4f} ({auc_drop*100:.1f}%) from reference to production"
        )
    if monitor.get("performance_alerts"):
        recommendation["reasons"].append(
            f"{len(monitor['performance_alerts'])} performance threshold alerts triggered"
        )

    if not recommendation["reasons"]:
        recommendation["reasons"].append("Scheduled monitoring cycle — no urgent issues detected")

    path = os.path.join(output_dir, "retraining_recommendation.json")
    with open(path, "w") as f:
        json.dump(recommendation, f, indent=2)

    print(f"[Reporter] Retraining recommendation → {path}")
    print(f"  Priority: {recommendation['priority']}")
    print(f"  Reasons:  {len(recommendation['reasons'])}")
    return recommendation


def generate_full_report(output_dir: str = "outputs"):
    print("\n[Reporter] Generating executive reports...")
    outputs = load_outputs(output_dir)

    if "training_results" in outputs:
        generate_model_comparison_chart(outputs["training_results"], output_dir)

    if all(k in outputs for k in ["training_results","monitoring_report","drift_report"]):
        generate_executive_summary_chart(outputs, output_dir)
        generate_retraining_recommendation(outputs, output_dir)
    else:
        print("[Reporter] ⚠ Some reports missing — run full pipeline first.")

    print("[Reporter] All executive reports generated.")


if __name__ == "__main__":
    generate_full_report()
