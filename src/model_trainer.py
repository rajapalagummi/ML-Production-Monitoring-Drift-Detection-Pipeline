"""
Model Training Pipeline with MLflow Experiment Tracking & Model Registry
Trains multiple models, logs to MLflow, registers champion model
"""
import os
import json
import warnings
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from datetime import datetime
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, precision_score,
    recall_score, classification_report, confusion_matrix
)
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

FEATURES = [
    "credit_score", "annual_income", "debt_ratio", "employment_years",
    "num_late_payments", "loan_amount", "loan_term", "interest_rate",
    "utilization_rate", "num_accounts"
]
TARGET = "default_risk"
MLFLOW_TRACKING_URI = "mlruns"
EXPERIMENT_NAME = "MLOps-Lifecycle-Engine"


def setup_mlflow():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    print(f"[MLflow] Tracking URI: {MLFLOW_TRACKING_URI}")
    print(f"[MLflow] Experiment:   {EXPERIMENT_NAME}")


def load_data(path: str = "data/baseline_train.csv"):
    df = pd.read_csv(path)
    X = df[FEATURES]
    y = df[TARGET]
    print(f"[Trainer] Loaded {len(df)} records | Class balance: {y.value_counts().to_dict()}")
    return X, y


def get_models():
    """Define model zoo — all sklearn compatible for MLflow auto-logging"""
    return {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42, C=1.0))
        ]),
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1))
        ]),
        "GradientBoosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42))
        ]),
        "NeuralNetwork_MLP": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(128, 64, 32), activation="relu",
                                   max_iter=300, random_state=42, early_stopping=True))
        ]),
        "VotingEnsemble": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", VotingClassifier(estimators=[
                ("lr",  LogisticRegression(max_iter=500, random_state=42)),
                ("rf",  RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
                ("gb",  GradientBoostingClassifier(n_estimators=100, random_state=42)),
            ], voting="soft"))
        ]),
    }


def evaluate_model(model, X_test, y_test, model_name: str, run_id: str) -> dict:
    y_pred      = model.predict(X_test)
    y_prob      = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "f1_score":  round(f1_score(y_test, y_pred, average="weighted"), 4),
        "roc_auc":   round(roc_auc_score(y_test, y_prob), 4),
        "precision": round(precision_score(y_test, y_pred, average="weighted"), 4),
        "recall":    round(recall_score(y_test, y_pred, average="weighted"), 4),
    }
    return metrics


def generate_shap_plot(model, X_train, X_test, model_name: str, output_dir: str):
    """Generate SHAP feature importance — causal attribution of model decisions"""
    try:
        os.makedirs(output_dir, exist_ok=True)

        # Extract the classifier from pipeline
        clf = model.named_steps["clf"]
        scaler = model.named_steps["scaler"]
        X_train_scaled = scaler.transform(X_train)
        X_test_scaled  = scaler.transform(X_test.iloc[:200])  # sample for speed

        if hasattr(clf, "feature_importances_"):
            # Tree-based: use TreeExplainer
            explainer   = shap.TreeExplainer(clf)
            shap_values = explainer.shap_values(X_test_scaled)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
        else:
            # Others: use LinearExplainer or KernelExplainer (faster)
            explainer   = shap.LinearExplainer(clf, X_train_scaled)
            shap_values = explainer.shap_values(X_test_scaled)

        fig, ax = plt.subplots(figsize=(10, 6))
        shap_abs = np.abs(shap_values).mean(axis=0)
        feat_imp = pd.Series(shap_abs, index=FEATURES).sort_values(ascending=True)

        feat_imp.plot(kind="barh", ax=ax, color="#2E75B6")
        ax.set_title(f"SHAP Feature Importance — {model_name}", fontsize=14, fontweight="bold")
        ax.set_xlabel("Mean |SHAP Value|", fontsize=11)
        ax.set_ylabel("Feature", fontsize=11)
        ax.spines[["top","right"]].set_visible(False)

        path = os.path.join(output_dir, f"shap_{model_name.lower().replace(' ','_')}.png")
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[SHAP] Saved → {path}")
        return path
    except Exception as e:
        print(f"[SHAP] Skipped for {model_name}: {e}")
        return None


def generate_confusion_matrix_plot(model, X_test, y_test, model_name: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    y_pred = model.predict(X_test)
    cm     = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Low Risk","High Risk"],
                yticklabels=["Low Risk","High Risk"])
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold")
    ax.set_ylabel("Actual", fontsize=11)
    ax.set_xlabel("Predicted", fontsize=11)

    path = os.path.join(output_dir, f"cm_{model_name.lower().replace(' ','_')}.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def train_all_models(data_path: str = "data/baseline_train.csv", output_dir: str = "outputs"):
    setup_mlflow()
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("models", exist_ok=True)

    X, y = load_data(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"[Trainer] Train: {len(X_train)} | Test: {len(X_test)}")

    models   = get_models()
    results  = {}
    best_auc = 0.0
    champion = None
    champion_name = None

    for model_name, pipeline in models.items():
        print(f"\n[Trainer] Training: {model_name}")
        with mlflow.start_run(run_name=model_name) as run:
            # Cross-validation
            cv_scores = cross_val_score(
                pipeline, X_train, y_train,
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                scoring="roc_auc", n_jobs=-1
            )

            # Fit
            pipeline.fit(X_train, y_train)

            # Evaluate
            metrics = evaluate_model(pipeline, X_test, y_test, model_name, run.info.run_id)
            metrics["cv_auc_mean"] = round(cv_scores.mean(), 4)
            metrics["cv_auc_std"]  = round(cv_scores.std(), 4)

            # Log to MLflow
            mlflow.log_params({
                "model_type":   model_name,
                "n_features":   len(FEATURES),
                "train_size":   len(X_train),
                "test_size":    len(X_test),
                "cv_folds":     5,
                "dataset":      data_path,
            })
            mlflow.log_metrics(metrics)

            # Generate and log artifacts
            shap_path = generate_shap_plot(pipeline, X_train, X_test, model_name, output_dir)
            cm_path   = generate_confusion_matrix_plot(pipeline, X_test, y_test, model_name, output_dir)

            if shap_path:
                mlflow.log_artifact(shap_path, "plots")
            if cm_path:
                mlflow.log_artifact(cm_path, "plots")

            # Log model
            mlflow.sklearn.log_model(
                pipeline,
                artifact_path="model",
                registered_model_name=f"MLOps-{model_name}",
                skops_trusted_types=["sklearn.tree._tree.Tree", "sklearn.ensemble._forest.RandomForestClassifier", "sklearn.pipeline.Pipeline", "numpy.dtype", "numpy.ndarray", "sklearn.neural_network._stochastic_optimizers.AdamOptimizer", "sklearn.utils._bunch.Bunch"]
            )

            results[model_name] = {**metrics, "run_id": run.info.run_id}

            print(f"  AUC={metrics['roc_auc']:.4f} | F1={metrics['f1_score']:.4f} | "
                  f"CV-AUC={metrics['cv_auc_mean']:.4f}±{metrics['cv_auc_std']:.4f}")

            # Track champion
            if metrics["roc_auc"] > best_auc:
                best_auc      = metrics["roc_auc"]
                champion      = pipeline
                champion_name = model_name

    print(f"\n[Trainer] ★ Champion: {champion_name} (AUC={best_auc:.4f})")

    # Save results
    results_path = os.path.join(output_dir, "training_results.json")
    with open(results_path, "w") as f:
        json.dump({
            "champion_model":    champion_name,
            "champion_auc":      best_auc,
            "training_date":     datetime.now().isoformat(),
            "model_results":     results,
            "features":          FEATURES,
        }, f, indent=2)

    # Save champion model
    import joblib
    joblib.dump(champion, "models/champion_model.pkl")
    joblib.dump(X_train,  "models/X_train_reference.pkl")

    print(f"[Trainer] Results saved → {results_path}")
    print(f"[Trainer] Champion model saved → models/champion_model.pkl")

    return results, champion_name, best_auc


if __name__ == "__main__":
    results, champion, auc = train_all_models()
    print(f"\n[Complete] Champion: {champion} | AUC: {auc:.4f}")
