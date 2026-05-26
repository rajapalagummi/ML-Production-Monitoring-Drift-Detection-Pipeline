"""
MLOps Lifecycle Engine — Main Pipeline Orchestrator
Run this single file to execute the complete MLOps lifecycle:
  1. Generate synthetic datasets (baseline + drifted production scenarios)
  2. Train 5 ML models with MLflow experiment tracking
  3. Detect data drift using PSI, KS test, Jensen-Shannon divergence
  4. Monitor champion model performance on production data
  5. Generate executive-ready reports and visualizations
  6. Output retraining recommendation

Usage:
    python3 main.py
    python3 main.py --skip-training    (if models already trained)
    python3 main.py --drift-only       (drift detection only)
"""
import os
import sys
import time
import argparse
import json
from datetime import datetime

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_generator   import generate_baseline_dataset, generate_drifted_dataset
from src.model_trainer    import train_all_models
from src.drift_detector   import detect_drift
from src.model_monitor    import run_monitoring
from src.executive_reporter import generate_full_report

BANNER = """
╔══════════════════════════════════════════════════════════════════╗
║          MLOps Lifecycle Engine — Production ML Platform         ║
║                                                                  ║
║  Stage 1: Synthetic Data Generation (5,000 + 2,000 records)     ║
║  Stage 2: Multi-Model Training (5 algorithms + MLflow)           ║
║  Stage 3: Drift Detection (PSI + KS + Jensen-Shannon)            ║
║  Stage 4: Performance Monitoring (Champion Model)                ║
║  Stage 5: Executive Reporting (Dashboards + Recommendations)     ║
╚══════════════════════════════════════════════════════════════════╝
"""

OUTPUT_DIR  = "outputs"
DATA_DIR    = "data"
MODELS_DIR  = "models"


def print_stage(n: int, title: str):
    print(f"\n{'='*65}")
    print(f"  STAGE {n}: {title}")
    print(f"{'='*65}")


def run_pipeline(skip_training: bool = False, drift_only: bool = False):
    print(BANNER)
    start_time = time.time()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(DATA_DIR,   exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    pipeline_log = {
        "start_time":  datetime.now().isoformat(),
        "stages":      {},
        "outputs":     [],
    }

    # ── STAGE 1: Data Generation ─────────────────────────────────────────────
    print_stage(1, "Synthetic Dataset Generation")
    t = time.time()

    baseline_path  = os.path.join(DATA_DIR, "baseline_train.csv")
    covariate_path = os.path.join(DATA_DIR, "production_covariate_drift.csv")
    concept_path   = os.path.join(DATA_DIR, "production_concept_drift.csv")

    generate_baseline_dataset(5000, baseline_path)
    generate_drifted_dataset(1000, "covariate", covariate_path)
    generate_drifted_dataset(1000, "concept",   concept_path)

    pipeline_log["stages"]["data_generation"] = {
        "status":   "complete",
        "duration": round(time.time() - t, 2),
        "files":    [baseline_path, covariate_path, concept_path],
    }
    print(f"✓ Stage 1 complete ({time.time()-t:.1f}s)")

    if drift_only:
        skip_training = True

    # ── STAGE 2: Model Training ───────────────────────────────────────────────
    if not skip_training:
        print_stage(2, "Multi-Model Training + MLflow Experiment Tracking")
        t = time.time()

        results, champion, auc = train_all_models(baseline_path, OUTPUT_DIR)

        pipeline_log["stages"]["model_training"] = {
            "status":         "complete",
            "duration":       round(time.time() - t, 2),
            "champion_model": champion,
            "champion_auc":   auc,
        }
        print(f"✓ Stage 2 complete ({time.time()-t:.1f}s) | Champion: {champion} | AUC: {auc:.4f}")

    else:
        print("\n[Pipeline] Skipping training (--skip-training flag)")
        pipeline_log["stages"]["model_training"] = {"status": "skipped"}

    # ── STAGE 3: Drift Detection ──────────────────────────────────────────────
    print_stage(3, "Data Drift Detection (PSI + KS Test + Jensen-Shannon)")
    t = time.time()

    drift_result = detect_drift(baseline_path, covariate_path, OUTPUT_DIR)

    pipeline_log["stages"]["drift_detection"] = {
        "status":                   "complete",
        "duration":                 round(time.time() - t, 2),
        "drifted_features":         drift_result.get("drifted_features", 0),
        "drift_severity":           drift_result.get("drift_severity", "UNKNOWN"),
        "retraining_recommended":   drift_result.get("retraining_recommended", False),
    }
    print(f"✓ Stage 3 complete ({time.time()-t:.1f}s) | "
          f"Drifted: {drift_result.get('drifted_features',0)} features | "
          f"Severity: {drift_result.get('drift_severity','N/A')}")

    # ── STAGE 4: Performance Monitoring ──────────────────────────────────────
    if not drift_only:
        if os.path.exists(os.path.join(MODELS_DIR, "champion_model.pkl")):
            print_stage(4, "Champion Model Performance Monitoring")
            t = time.time()

            monitor_result = run_monitoring(OUTPUT_DIR)

            pipeline_log["stages"]["monitoring"] = {
                "status":              "complete",
                "duration":            round(time.time() - t, 2),
                "auc_degradation":     monitor_result.get("auc_degradation", 0),
                "alerts_triggered":    len(monitor_result.get("performance_alerts", [])),
                "retraining_triggered":monitor_result.get("retraining_triggered", False),
            }
            print(f"✓ Stage 4 complete ({time.time()-t:.1f}s) | "
                  f"AUC drop: {monitor_result.get('auc_degradation',0):.4f} | "
                  f"Alerts: {len(monitor_result.get('performance_alerts',[]))}")
        else:
            print("\n[Pipeline] Skipping monitoring (no champion model found — run without --skip-training first)")
            pipeline_log["stages"]["monitoring"] = {"status": "skipped"}

    # ── STAGE 5: Executive Reporting ─────────────────────────────────────────
    print_stage(5, "Executive Reporting + Stakeholder Dashboards")
    t = time.time()

    generate_full_report(OUTPUT_DIR)

    pipeline_log["stages"]["reporting"] = {
        "status":   "complete",
        "duration": round(time.time() - t, 2),
    }
    print(f"✓ Stage 5 complete ({time.time()-t:.1f}s)")

    # ── Final Summary ─────────────────────────────────────────────────────────
    total_time = time.time() - start_time
    pipeline_log["total_duration"] = round(total_time, 2)
    pipeline_log["end_time"]       = datetime.now().isoformat()
    pipeline_log["outputs"]        = _list_outputs(OUTPUT_DIR)

    log_path = os.path.join(OUTPUT_DIR, "pipeline_run_log.json")
    with open(log_path, "w") as f:
        json.dump(pipeline_log, f, indent=2)

    print(f"\n{'='*65}")
    print(f"  ✓ PIPELINE COMPLETE  ({total_time:.1f}s total)")
    print(f"{'='*65}")
    print(f"\n📁 All outputs saved to: {OUTPUT_DIR}/")
    print("\n📊 Generated outputs:")
    for output in pipeline_log["outputs"]:
        print(f"   • {output}")

    print(f"\n🔬 MLflow UI: Run 'mlflow ui' in project root to explore experiments")
    print(f"📋 Pipeline log: {log_path}\n")

    return pipeline_log


def _list_outputs(output_dir: str) -> list:
    outputs = []
    if os.path.exists(output_dir):
        for f in sorted(os.listdir(output_dir)):
            outputs.append(f)
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MLOps Lifecycle Engine — Complete ML Production Pipeline"
    )
    parser.add_argument("--skip-training", action="store_true",
                        help="Skip model training (use existing champion model)")
    parser.add_argument("--drift-only", action="store_true",
                        help="Run drift detection only")
    args = parser.parse_args()

    run_pipeline(
        skip_training = args.skip_training,
        drift_only    = args.drift_only,
    )
