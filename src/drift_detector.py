"""
Drift Detection Engine
Uses Evidently AI for statistical drift detection (PSI, KS test, Jensen-Shannon divergence)
Detects both covariate drift (feature distribution) and concept drift (label shift)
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
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import jensenshannon

warnings.filterwarnings("ignore")

FEATURES = [
    "credit_score", "annual_income", "debt_ratio", "employment_years",
    "num_late_payments", "loan_amount", "loan_term", "interest_rate",
    "utilization_rate", "num_accounts"
]

# Drift thresholds
PSI_THRESHOLD    = 0.20   # PSI > 0.20 = significant drift
KS_PVALUE        = 0.05   # KS p-value < 0.05 = drift detected
JS_THRESHOLD     = 0.10   # Jensen-Shannon > 0.10 = drift


def calculate_psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """
    Population Stability Index (PSI) — industry standard for feature drift detection
    PSI < 0.10: No drift | 0.10-0.20: Moderate | > 0.20: Significant
    """
    def psi_score(exp, act, buckets):
        breakpoints = np.percentile(exp, np.linspace(0, 100, buckets + 1))
        breakpoints = np.unique(breakpoints)
        if len(breakpoints) < 3:
            return 0.0

        exp_counts = np.histogram(exp, bins=breakpoints)[0] + 1e-6
        act_counts = np.histogram(act, bins=breakpoints)[0] + 1e-6

        exp_pct = exp_counts / exp_counts.sum()
        act_pct = act_counts / act_counts.sum()

        psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
        return round(float(psi), 6)

    return psi_score(expected, actual, buckets)


def calculate_ks_test(reference: np.ndarray, current: np.ndarray) -> dict:
    """Kolmogorov-Smirnov test for distribution shift"""
    stat, pvalue = stats.ks_2samp(reference, current)
    return {
        "statistic": round(float(stat), 6),
        "p_value":   round(float(pvalue), 6),
        "drift":     bool(pvalue < KS_PVALUE),
    }


def calculate_js_divergence(reference: np.ndarray, current: np.ndarray, bins: int = 20) -> float:
    """Jensen-Shannon divergence — symmetric measure of distribution similarity"""
    hist_ref, edges = np.histogram(reference, bins=bins, density=True)
    hist_cur, _     = np.histogram(current,   bins=edges,  density=True)

    hist_ref = hist_ref + 1e-10
    hist_cur = hist_cur + 1e-10
    hist_ref = hist_ref / hist_ref.sum()
    hist_cur = hist_cur / hist_cur.sum()

    return round(float(jensenshannon(hist_ref, hist_cur)), 6)


def detect_drift(reference_path: str, current_path: str, output_dir: str = "outputs") -> dict:
    """
    Full drift detection report comparing reference (training) vs current (production) data.
    Returns comprehensive drift analysis with per-feature statistics.
    """
    os.makedirs(output_dir, exist_ok=True)

    ref_df = pd.read_csv(reference_path)
    cur_df = pd.read_csv(current_path)

    # Strip drift_type column if present
    cur_features = [f for f in FEATURES if f in cur_df.columns]
    ref_features = [f for f in FEATURES if f in ref_df.columns]
    common_feats = list(set(cur_features) & set(ref_features))

    print(f"[DriftDetector] Reference: {len(ref_df)} records")
    print(f"[DriftDetector] Current:   {len(cur_df)} records")
    print(f"[DriftDetector] Features:  {len(common_feats)}")

    drift_results  = {}
    drifted_feats  = []

    for feat in common_feats:
        ref_vals = ref_df[feat].dropna().values
        cur_vals = cur_df[feat].dropna().values

        psi   = calculate_psi(ref_vals, cur_vals)
        ks    = calculate_ks_test(ref_vals, cur_vals)
        js    = calculate_js_divergence(ref_vals, cur_vals)

        # Aggregate drift decision
        is_drifted = (psi > PSI_THRESHOLD) or ks["drift"] or (js > JS_THRESHOLD)

        drift_results[feat] = {
            "psi":            float(psi),
            "psi_drift":      bool(psi > PSI_THRESHOLD),
            "ks_statistic":   float(ks["statistic"]),
            "ks_pvalue":      float(ks["p_value"]),
            "ks_drift":       bool(ks["drift"]),
            "js_divergence":  float(js),
            "js_drift":       bool(js > JS_THRESHOLD),
            "drift_detected": bool(is_drifted),
            "ref_mean":       round(float(ref_vals.mean()), 4),
            "cur_mean":       round(float(cur_vals.mean()), 4),
            "mean_shift_pct": round(float(abs(ref_vals.mean() - cur_vals.mean()) / (abs(ref_vals.mean()) + 1e-9) * 100), 2),
        }

        if is_drifted:
            drifted_feats.append(feat)

    # Label drift check
    label_drift = False
    if "default_risk" in ref_df.columns and "default_risk" in cur_df.columns:
        ref_rate = ref_df["default_risk"].mean()
        cur_rate = cur_df["default_risk"].mean()
        label_drift = abs(ref_rate - cur_rate) > 0.05
        print(f"[DriftDetector] Label rate — Reference: {ref_rate:.3f} | Current: {cur_rate:.3f} | Drift: {label_drift}")

    summary = {
        "detection_timestamp":  datetime.now().isoformat(),
        "reference_dataset":    reference_path,
        "current_dataset":      current_path,
        "total_features":       int(len(common_feats)),
        "drifted_features":     int(len(drifted_feats)),
        "drifted_feature_list": drifted_feats,
        "overall_drift":        bool(len(drifted_feats) > 0),
        "drift_severity":       _severity(len(drifted_feats), len(common_feats)),
        "label_drift":          bool(label_drift),
        "retraining_recommended": bool(len(drifted_feats) >= 3 or label_drift),
        "feature_drift_details": drift_results,
    }

    # Save JSON report
    report_path = os.path.join(output_dir, "drift_report.json")
    with open(report_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Generate visualizations
    _plot_drift_heatmap(drift_results, output_dir)
    _plot_distribution_comparison(ref_df, cur_df, drifted_feats[:4], output_dir)
    _plot_psi_bar(drift_results, output_dir)

    print(f"\n[DriftDetector] ★ Drifted features: {len(drifted_feats)}/{len(common_feats)}")
    print(f"[DriftDetector] ★ Severity: {summary['drift_severity']}")
    print(f"[DriftDetector] ★ Retraining recommended: {summary['retraining_recommended']}")
    print(f"[DriftDetector] Report saved → {report_path}")

    return summary


def _severity(n_drifted: int, n_total: int) -> str:
    pct = n_drifted / n_total if n_total > 0 else 0
    if pct == 0:      return "NONE"
    elif pct < 0.25:  return "LOW"
    elif pct < 0.50:  return "MODERATE"
    elif pct < 0.75:  return "HIGH"
    else:             return "CRITICAL"


def _plot_drift_heatmap(drift_results: dict, output_dir: str):
    """Heatmap of drift metrics per feature"""
    features = list(drift_results.keys())
    data = {
        "PSI":            [drift_results[f]["psi"]           for f in features],
        "KS Stat":        [drift_results[f]["ks_statistic"]  for f in features],
        "JS Divergence":  [drift_results[f]["js_divergence"] for f in features],
    }
    df_heat = pd.DataFrame(data, index=features)

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(df_heat, annot=True, fmt=".3f", cmap="YlOrRd", ax=ax,
                linewidths=0.5, cbar_kws={"label": "Drift Score"})
    ax.set_title("Drift Detection Heatmap — Feature Stability Matrix", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Drift Metric", fontsize=11)
    ax.set_ylabel("Feature", fontsize=11)

    # Add threshold indicators
    ax.axvline(x=0, color="red", alpha=0.3, lw=0.5)

    plt.tight_layout()
    path = os.path.join(output_dir, "drift_heatmap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[DriftDetector] Heatmap saved → {path}")


def _plot_distribution_comparison(ref_df: pd.DataFrame, cur_df: pd.DataFrame,
                                   features: list, output_dir: str):
    """Side-by-side distribution comparison for drifted features"""
    if not features:
        features = FEATURES[:4]

    n = min(len(features), 4)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for i, feat in enumerate(features[:n]):
        ax = axes[i]
        ref_vals = ref_df[feat].dropna()
        cur_vals = cur_df[feat].dropna()

        ax.hist(ref_vals, bins=30, alpha=0.6, color="#2E75B6", label="Reference (Training)", density=True)
        ax.hist(cur_vals, bins=30, alpha=0.6, color="#C93828", label="Current (Production)", density=True)

        ax.set_title(f"{feat} — Distribution Shift", fontsize=12, fontweight="bold")
        ax.set_xlabel(feat, fontsize=10)
        ax.set_ylabel("Density", fontsize=10)
        ax.legend(fontsize=9)
        ax.spines[["top","right"]].set_visible(False)

        # Add mean lines
        ax.axvline(ref_vals.mean(), color="#2E75B6", linestyle="--", alpha=0.8, lw=1.5,
                   label=f"Ref mean: {ref_vals.mean():.2f}")
        ax.axvline(cur_vals.mean(), color="#C93828", linestyle="--", alpha=0.8, lw=1.5,
                   label=f"Cur mean: {cur_vals.mean():.2f}")

    for j in range(n, 4):
        axes[j].set_visible(False)

    fig.suptitle("Feature Distribution Comparison: Reference vs Production",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(output_dir, "distribution_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[DriftDetector] Distribution comparison saved → {path}")


def _plot_psi_bar(drift_results: dict, output_dir: str):
    """PSI bar chart with threshold lines"""
    features = list(drift_results.keys())
    psi_vals = [drift_results[f]["psi"] for f in features]
    colors   = ["#C93828" if v > PSI_THRESHOLD else "#2E75B6" for v in psi_vals]

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(features, psi_vals, color=colors, edgecolor="white", linewidth=0.5)
    ax.axhline(PSI_THRESHOLD, color="orange", linestyle="--", lw=2, label=f"Drift Threshold (PSI={PSI_THRESHOLD})")
    ax.axhline(0.10, color="green", linestyle=":", lw=1.5, label="Mild Drift (PSI=0.10)")

    ax.set_title("Population Stability Index (PSI) — Feature Drift Scores", fontsize=14, fontweight="bold")
    ax.set_xlabel("Feature", fontsize=11)
    ax.set_ylabel("PSI Score", fontsize=11)
    ax.set_xticklabels(features, rotation=35, ha="right")
    ax.legend(fontsize=10)
    ax.spines[["top","right"]].set_visible(False)

    # Value labels
    for bar, val in zip(bars, psi_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    path = os.path.join(output_dir, "psi_scores.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[DriftDetector] PSI chart saved → {path}")


if __name__ == "__main__":
    # Test both drift scenarios
    print("=" * 60)
    print("SCENARIO 1: Covariate Drift (Economic Downturn Simulation)")
    print("=" * 60)
    result1 = detect_drift(
        "data/baseline_train.csv",
        "data/production_covariate_drift.csv",
        "outputs"
    )

    print("\n" + "=" * 60)
    print("SCENARIO 2: Concept Drift (Label Relationship Shift)")
    print("=" * 60)
    detect_drift(
        "data/baseline_train.csv",
        "data/production_concept_drift.csv",
        "outputs"
    )
