"""
Model Performance Monitor
Tracks prediction quality over time, generates monitoring dashboards,
detects performance degradation, triggers retraining alerts
"""
import os
import json
import warnings
import numpy as np
import pandas as pd
import joblib
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score, f1_score, accuracy_score,
    precision_score, recall_score, roc_curve
)

warnings.filterwarnings("ignore")

FEATURES = [
    "credit_score", "annual_income", "debt_ratio", "employment_years",
    "num_late_payments", "loan_amount", "loan_term", "interest_rate",
    "utilization_rate", "num_accounts"
]

PERFORMANCE_THRESHOLD = {
    "roc_auc":  0.75,   # Alert if AUC drops below
    "f1_score": 0.70,
    "accuracy": 0.72,
}


def load_champion_model(model_path: str = "models/champion_model.pkl"):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Champion model not found: {model_path}\nRun model_trainer.py first.")
    model = joblib.load(model_path)
    print(f"[Monitor] Loaded champion model from {model_path}")
    return model


def generate_predictions(model, data_path: str) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    X  = df[[f for f in FEATURES if f in df.columns]]
    y  = df["default_risk"] if "default_risk" in df.columns else None

    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    results = df.copy()
    results["predicted_label"]    = y_pred
    results["predicted_prob"]     = y_prob
    results["prediction_correct"] = (y_pred == y).astype(int) if y is not None else None

    return results


def compute_performance_metrics(df: pd.DataFrame) -> dict:
    if "default_risk" not in df.columns:
        return {}

    y_true = df["default_risk"].values
    y_pred = df["predicted_label"].values
    y_prob = df["predicted_prob"].values

    return {
        "roc_auc":   round(roc_auc_score(y_true, y_prob), 4),
        "f1_score":  round(f1_score(y_true, y_pred, average="weighted"), 4),
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, average="weighted"), 4),
        "recall":    round(recall_score(y_true, y_pred, average="weighted"), 4),
        "n_samples": int(len(df)),
        "default_rate_actual":    round(float(y_true.mean()), 4),
        "default_rate_predicted": round(float(y_pred.mean()), 4),
    }


def check_performance_alerts(metrics: dict, dataset_label: str) -> list:
    alerts = []
    for metric, threshold in PERFORMANCE_THRESHOLD.items():
        if metric in metrics and metrics[metric] < threshold:
            alerts.append({
                "metric":    metric,
                "value":     metrics[metric],
                "threshold": threshold,
                "severity":  "HIGH" if metrics[metric] < threshold * 0.9 else "MODERATE",
                "message":   f"{metric}={metrics[metric]:.4f} below threshold {threshold} on {dataset_label}",
            })
    return alerts


def generate_monitoring_dashboard(
    baseline_results: pd.DataFrame,
    drift_results: pd.DataFrame,
    baseline_metrics: dict,
    drift_metrics: dict,
    output_dir: str = "outputs"
):
    """
    Comprehensive monitoring dashboard:
    - ROC curves comparison
    - Score distribution shift
    - Performance metrics comparison
    - Prediction confidence histogram
    """
    os.makedirs(output_dir, exist_ok=True)

    fig = plt.figure(figsize=(18, 14))
    fig.suptitle("MLOps Model Monitoring Dashboard\nChampion Model Performance Report",
                 fontsize=16, fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    # ── Panel 1: ROC Curves ──────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    for results, label, color in [
        (baseline_results, "Reference (Training Data)", "#2E75B6"),
        (drift_results,    "Production (Drifted Data)", "#C93828"),
    ]:
        if "default_risk" in results.columns:
            fpr, tpr, _ = roc_curve(results["default_risk"], results["predicted_prob"])
            auc = roc_auc_score(results["default_risk"], results["predicted_prob"])
            ax1.plot(fpr, tpr, color=color, lw=2, label=f"{label} (AUC={auc:.4f})")

    ax1.plot([0,1],[0,1], "k--", lw=1, alpha=0.5, label="Random Classifier")
    ax1.fill_between([0,1],[0,1], alpha=0.05, color="gray")
    ax1.set_title("ROC Curve Comparison", fontsize=12, fontweight="bold")
    ax1.set_xlabel("False Positive Rate"); ax1.set_ylabel("True Positive Rate")
    ax1.legend(fontsize=9); ax1.spines[["top","right"]].set_visible(False)

    # ── Panel 2: Metrics Comparison Bar ─────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    metrics_to_plot = ["roc_auc","f1_score","accuracy","precision","recall"]
    base_vals  = [baseline_metrics.get(m, 0) for m in metrics_to_plot]
    drift_vals = [drift_metrics.get(m, 0) for m in metrics_to_plot]

    x = np.arange(len(metrics_to_plot))
    w = 0.35
    ax2.bar(x - w/2, base_vals,  w, label="Reference", color="#2E75B6", alpha=0.85)
    ax2.bar(x + w/2, drift_vals, w, label="Production", color="#C93828", alpha=0.85)
    ax2.set_title("Metrics Comparison", fontsize=12, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels(metrics_to_plot, rotation=30, ha="right", fontsize=9)
    ax2.set_ylim(0, 1.1); ax2.legend(fontsize=9)
    ax2.axhline(0.75, color="orange", linestyle="--", lw=1, alpha=0.7)
    ax2.spines[["top","right"]].set_visible(False)

    # ── Panel 3: Score Distribution Shift ───────────────────────────────────
    ax3 = fig.add_subplot(gs[1, :2])
    ax3.hist(baseline_results["predicted_prob"], bins=40, alpha=0.6,
             color="#2E75B6", density=True, label="Reference Scores")
    ax3.hist(drift_results["predicted_prob"],    bins=40, alpha=0.6,
             color="#C93828", density=True, label="Production Scores")
    ax3.axvline(0.5, color="black", linestyle="--", lw=1.5, label="Decision Boundary")
    ax3.set_title("Prediction Score Distribution Shift", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Predicted Probability (Default Risk)")
    ax3.set_ylabel("Density"); ax3.legend(fontsize=9)
    ax3.spines[["top","right"]].set_visible(False)

    # ── Panel 4: Default Rate Comparison ────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 2])
    categories  = ["Actual\nReference", "Predicted\nReference", "Actual\nProduction", "Predicted\nProduction"]
    rates = [
        baseline_metrics.get("default_rate_actual", 0),
        baseline_metrics.get("default_rate_predicted", 0),
        drift_metrics.get("default_rate_actual", 0),
        drift_metrics.get("default_rate_predicted", 0),
    ]
    colors_bar = ["#2E75B6","#6FA8DC","#C93828","#E06060"]
    bars = ax4.bar(categories, rates, color=colors_bar, edgecolor="white")
    ax4.set_title("Default Rate: Actual vs Predicted", fontsize=12, fontweight="bold")
    ax4.set_ylabel("Default Rate"); ax4.set_ylim(0, max(rates) * 1.3)
    for bar, val in zip(bars, rates):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax4.spines[["top","right"]].set_visible(False)

    # ── Panel 5: Confidence Distribution ────────────────────────────────────
    ax5 = fig.add_subplot(gs[2, :])
    for results, label, color, ls in [
        (baseline_results, "Reference", "#2E75B6", "-"),
        (drift_results,    "Production", "#C93828", "--"),
    ]:
        # Bin into deciles
        results = results.copy()
        results["confidence_bin"] = pd.cut(results["predicted_prob"], bins=10, labels=False)
        bin_accuracy = results.groupby("confidence_bin")["prediction_correct"].mean()
        bin_centers  = [(i + 0.5) / 10 for i in range(10)]
        ax5.plot(bin_centers[:len(bin_accuracy)], bin_accuracy.values,
                 color=color, ls=ls, lw=2, marker="o", markersize=5, label=f"{label} Accuracy by Confidence")

    ax5.plot([0,1],[0,1], "k--", lw=1, alpha=0.4, label="Perfect Calibration")
    ax5.set_title("Model Calibration: Accuracy by Confidence Decile", fontsize=12, fontweight="bold")
    ax5.set_xlabel("Predicted Probability (Confidence)"); ax5.set_ylabel("Actual Accuracy")
    ax5.set_xlim(0,1); ax5.set_ylim(0,1.05)
    ax5.legend(fontsize=9); ax5.spines[["top","right"]].set_visible(False)
    ax5.fill_between([0,1],[0,1], alpha=0.05, color="green")

    path = os.path.join(output_dir, "monitoring_dashboard.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Monitor] Dashboard saved → {path}")
    return path


def run_monitoring(output_dir: str = "outputs") -> dict:
    os.makedirs(output_dir, exist_ok=True)

    model = load_champion_model()

    # Score both datasets
    print("[Monitor] Scoring reference dataset...")
    baseline_results = generate_predictions(model, "data/baseline_train.csv")

    print("[Monitor] Scoring production (drifted) dataset...")
    drift_results = generate_predictions(model, "data/production_covariate_drift.csv")

    # Metrics
    baseline_metrics = compute_performance_metrics(baseline_results)
    drift_metrics    = compute_performance_metrics(drift_results)

    # Alerts
    baseline_alerts = check_performance_alerts(baseline_metrics, "reference")
    drift_alerts    = check_performance_alerts(drift_metrics,    "production")
    all_alerts      = baseline_alerts + drift_alerts

    print(f"\n[Monitor] Reference metrics: AUC={baseline_metrics.get('roc_auc','N/A')} | "
          f"F1={baseline_metrics.get('f1_score','N/A')}")
    print(f"[Monitor] Production metrics: AUC={drift_metrics.get('roc_auc','N/A')} | "
          f"F1={drift_metrics.get('f1_score','N/A')}")

    if all_alerts:
        print(f"\n[Monitor] ⚠ ALERTS ({len(all_alerts)} triggered):")
        for a in all_alerts:
            print(f"  [{a['severity']}] {a['message']}")
    else:
        print("[Monitor] ✓ No performance alerts triggered.")

    # Dashboard
    generate_monitoring_dashboard(
        baseline_results, drift_results,
        baseline_metrics, drift_metrics,
        output_dir
    )

    # Save monitoring report
    report = {
        "monitoring_timestamp":  datetime.now().isoformat(),
        "reference_metrics":     baseline_metrics,
        "production_metrics":    drift_metrics,
        "performance_alerts":    all_alerts,
        "retraining_triggered":  len(drift_alerts) > 0,
        "auc_degradation":       round(
            baseline_metrics.get("roc_auc", 0) - drift_metrics.get("roc_auc", 0), 4
        ),
    }

    report_path = os.path.join(output_dir, "monitoring_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"[Monitor] Report saved → {report_path}")
    return report


if __name__ == "__main__":
    run_monitoring()
