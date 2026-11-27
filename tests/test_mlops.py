import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_generator import generate_baseline_dataset, generate_drifted_dataset
from src.drift_detector import calculate_psi, calculate_ks_test, calculate_js_divergence
from src.model_monitor import compute_performance_metrics, check_performance_alerts, PERFORMANCE_THRESHOLD


def test_baseline_shape_and_binary_target():
    df = generate_baseline_dataset(n_samples=500)
    assert len(df) == 500
    assert set(df["default_risk"].unique()) <= {0, 1}
    assert df["credit_score"].between(300, 850).all()


def test_covariate_drift_shifts_credit_scores_down():
    base = generate_baseline_dataset(n_samples=2000)
    drift = generate_drifted_dataset(n_samples=2000, drift_type="covariate")
    assert drift["credit_score"].mean() < base["credit_score"].mean() - 20


def test_psi_near_zero_for_same_distribution():
    a = np.random.default_rng(0).normal(size=5000)
    assert calculate_psi(a, a) < 0.01


def test_psi_flags_large_shift():
    rng = np.random.default_rng(1)
    assert calculate_psi(rng.normal(0, 1, 5000), rng.normal(1.5, 1, 5000)) > 0.2


def test_ks_and_js_detect_shift():
    rng = np.random.default_rng(2)
    ref, cur = rng.normal(0, 1, 3000), rng.normal(1, 1, 3000)
    assert calculate_ks_test(ref, cur)["drift"]
    assert not calculate_ks_test(ref, rng.normal(0, 1, 3000))["drift"]
    assert calculate_js_divergence(ref, cur) > calculate_js_divergence(ref, rng.normal(0, 1, 3000))


def test_metrics_and_alerts():
    df = pd.DataFrame({"default_risk": [0, 1, 0, 1], "predicted_label": [1, 0, 1, 0], "predicted_prob": [0.9, 0.1, 0.8, 0.2]})
    m = compute_performance_metrics(df)
    assert m["roc_auc"] == 0.0 and m["accuracy"] == 0.0
    alerts = check_performance_alerts(m, "test")
    assert {a["metric"] for a in alerts} == set(PERFORMANCE_THRESHOLD) & set(m)
    assert all(a["severity"] == "HIGH" for a in alerts)
