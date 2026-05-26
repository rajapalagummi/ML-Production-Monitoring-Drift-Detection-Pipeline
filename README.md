# MLOps Lifecycle Engine
## Production ML Platform — Drift Detection, Model Registry & Performance Monitoring

---

## Overview

In production machine learning systems, the most dangerous failure is not a model that breaks loudly — it is a model that degrades silently. Features drift. Relationships between features and targets shift. A model trained on last year's data continues producing predictions on today's data, with no one knowing that its accuracy has quietly collapsed.

This project presents a fully production-grade MLOps Lifecycle Engine built to address this problem end to end. Designed around a synthetic financial risk classification dataset of 5,000 training records and 2,000 drifted production records, the system demonstrates the complete lifecycle of a machine learning model — from training and experiment tracking through drift detection, performance monitoring, and automated retraining recommendations.

Every component is modular, containerized, and reproducible. The pipeline runs with a single command and generates 17 analytical outputs documenting every stage of the ML lifecycle.

---

## Project Goals

- Train 5 ML algorithms simultaneously with MLflow experiment tracking and model registry
- Implement automated drift detection using 3 statistical methods: PSI, KS test, Jensen-Shannon divergence
- Monitor champion model performance on production data and detect degradation
- Generate SHAP-based causal attribution explaining why the champion model makes each decision
- Produce executive-ready dashboards translating complex ML outputs into actionable business insights
- Provide structured retraining recommendations with priority scoring and concrete next steps

---

## Architecture and System Flow

```
Stage 1: Synthetic Data Generation
         ↓ 5,000 training records + 2,000 drifted production records
         ↓ Covariate drift (economic downturn simulation)
         ↓ Concept drift (label relationship shift)

Stage 2: Multi-Model Training + MLflow Tracking
         ↓ 5 algorithms: LR, Random Forest, Gradient Boosting, MLP, Voting Ensemble
         ↓ Stratified 80/20 split + 5-fold cross-validation
         ↓ MLflow experiment logging: metrics, parameters, artifacts, model registry
         ↓ SHAP feature importance for causal attribution
         ↓ Champion selection by ROC-AUC

Stage 3: Drift Detection
         ↓ PSI (Population Stability Index) per feature
         ↓ Kolmogorov-Smirnov two-sample test per feature
         ↓ Jensen-Shannon divergence per feature
         ↓ Label distribution shift detection
         ↓ Drift severity classification: NONE / LOW / MODERATE / HIGH / CRITICAL

Stage 4: Performance Monitoring
         ↓ Champion model scored on production data
         ↓ ROC curves: reference vs production comparison
         ↓ Performance degradation quantified per metric
         ↓ Threshold-based alerting (AUC < 0.75, F1 < 0.70, Accuracy < 0.72)
         ↓ Calibration analysis: predicted confidence vs actual accuracy

Stage 5: Executive Reporting
         ↓ Model comparison chart across all algorithms
         ↓ Executive summary dashboard (KPI cards + degradation + drift)
         ↓ Retraining recommendation: priority + reasons + action plan
```

---

## Step-by-Step Technical Process

### 1. Synthetic Data Generation with Drift Injection

The baseline dataset simulates 5,000 loan applicant records with 10 clinical-style financial features:
`credit_score`, `annual_income`, `debt_ratio`, `employment_years`, `num_late_payments`,
`loan_amount`, `loan_term`, `interest_rate`, `utilization_rate`, `num_accounts`

The target variable `default_risk` is derived from a weighted risk formula with realistic class imbalance (22% positive rate):

```python
risk_score = (
    -0.004 * credit_score
    + 0.8   * debt_ratio
    + 0.05  * num_late_payments
    + 0.002 * interest_rate
    + 0.3   * utilization_rate
    - 0.001 * np.log1p(annual_income)
    - 0.02  * employment_years
)
```

**Covariate drift** simulates an economic downturn: credit scores shift from N(680,80) to N(620,90), debt ratios increase from Beta(2,5) to Beta(3,4), interest rates rise from 8.5% mean to 11.0% mean.

**Concept drift** shifts the feature-target relationship: employment_years triples in importance while credit_score halves, without changing feature distributions.

### 2. Multi-Model Training with MLflow

Five algorithms are trained with identical preprocessing (StandardScaler pipeline):

| Model | AUC | F1 | CV-AUC |
|---|---|---|---|
| Logistic Regression | 0.9830 | 0.9401 | 0.9819±0.0018 |
| Random Forest (200 trees) | 0.9760 | 0.9304 | 0.9738±0.0038 |
| Gradient Boosting (200 est.) | 0.9765 | 0.9320 | 0.9755±0.0044 |
| Neural Network MLP | 0.9784 | 0.9406 | 0.9788±0.0019 |
| Voting Ensemble (soft) | 0.9806 | 0.9399 | 0.9796±0.0030 |

Every run is logged to MLflow with full parameter tracking, metric history, and model artifacts. Models are registered in the MLflow Model Registry for versioning.

```python
with mlflow.start_run(run_name=model_name):
    mlflow.log_params({"model_type": model_name, "cv_folds": 5, ...})
    mlflow.log_metrics({"roc_auc": 0.983, "f1_score": 0.940, ...})
    mlflow.sklearn.log_model(pipeline, registered_model_name=f"MLOps-{model_name}")
```

### 3. SHAP Causal Attribution

For tree-based models, SHAP TreeExplainer provides per-feature importance explaining each prediction:

```python
explainer   = shap.TreeExplainer(clf)
shap_values = explainer.shap_values(X_test_scaled)
shap_abs    = np.abs(shap_values).mean(axis=0)
```

This converts "the model says 78% default probability" into "debt_ratio contributes +0.31, credit_score contributes -0.24" — enabling clinical risk-level explainability.

### 4. Drift Detection — Three Statistical Methods

**Population Stability Index (PSI)** — Industry standard for distribution shift:
- PSI < 0.10: No meaningful drift
- PSI 0.10–0.20: Moderate drift, investigate
- PSI > 0.20: Significant drift, action required

```python
exp_pct = exp_counts / exp_counts.sum()
act_pct = act_counts / act_counts.sum()
psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
```

**Kolmogorov-Smirnov Test** — Non-parametric two-sample test:
```python
stat, pvalue = stats.ks_2samp(reference, current)
drift = pvalue < 0.05  # statistically significant shift
```

**Jensen-Shannon Divergence** — Symmetric measure bounded [0,1]:
```python
js = jensenshannon(hist_ref / hist_ref.sum(), hist_cur / hist_cur.sum())
drift = js > 0.10
```

The covariate drift scenario triggers **CRITICAL severity** (10/10 features drifted), correctly detecting the simulated economic downturn.

### 5. Performance Monitoring Alerts

Champion model scored on production data triggers threshold-based alerts:

```
[HIGH] f1_score=0.547 below threshold 0.70 on production
[HIGH] accuracy=0.527 below threshold 0.72 on production
```

F1 collapse from 0.940 → 0.547 despite AUC remaining high (0.983) demonstrates the critical distinction: **AUC measures ranking ability, F1 measures practical classification performance** — the model still rank-orders risk correctly but its decision boundary is completely misaligned with the drifted population.

---

## Tools and Technologies

| Component | Technology | Purpose |
|---|---|---|
| ML Models | Scikit-learn Pipelines | LR, RF, GB, MLP, Voting Ensemble |
| Experiment Tracking | MLflow 3.x | Run logging, model registry, artifact storage |
| Drift Detection | SciPy + custom PSI/JS | PSI, KS test, Jensen-Shannon divergence |
| Causal Attribution | SHAP | Feature importance explaining model decisions |
| Visualization | Matplotlib + Seaborn | 17 analytical outputs |
| Data Generation | NumPy + Pandas | 5,000 + 2,000 synthetic records |
| Containerization | Docker Compose | Reproducible deployment |

---

## Key Metrics

- **5,000** training records + **2,000** production (drifted) records generated
- **5** ML algorithms trained, tracked, and registered in MLflow
- **Champion AUC: 0.9830** (Logistic Regression, 5-fold CV: 0.9819±0.0018)
- **3 drift detection methods** applied per feature (PSI + KS + JS)
- **10/10 features** showing CRITICAL drift in covariate scenario
- **F1 degradation: 0.940 → 0.547** detected and alerted automatically
- **17 output files** generated: dashboards, SHAP plots, JSON reports, confusion matrices
- **MLflow experiment** tracking all 5 runs with full parameter, metric, and artifact history
- **Single command** runs the entire 5-stage pipeline end to end

---

## Generated Outputs

```
outputs/
├── training_results.json          # Champion model + all model metrics
├── drift_report.json              # Per-feature PSI/KS/JS drift scores
├── monitoring_report.json         # Production performance vs reference
├── retraining_recommendation.json # Priority + reasons + action plan
├── pipeline_run_log.json          # Full pipeline execution log
│
├── model_comparison.png           # All 5 models: AUC, F1, Accuracy
├── executive_summary.png          # KPI dashboard for stakeholders
├── monitoring_dashboard.png       # ROC curves, score distribution, calibration
├── drift_heatmap.png              # PSI/KS/JS heatmap across all features
├── distribution_comparison.png    # Reference vs production distributions
├── psi_scores.png                 # PSI bar chart with drift thresholds
│
├── shap_logisticregression.png    # Causal attribution for LR model
├── shap_gradientboosting.png      # Causal attribution for GB model
│
├── cm_logisticregression.png      # Confusion matrices for all 5 models
├── cm_randomforest.png
├── cm_gradientboosting.png
├── cm_neuralnetwork_mlp.png
└── cm_votingensemble.png
```

---

## How to Run

### Option 1: Local Python Environment

```bash
# 1. Clone repository
git clone https://github.com/rajapalagummi/MLOps-Lifecycle-Engine.git
cd MLOps-Lifecycle-Engine

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate  # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run full pipeline (all 5 stages)
python3 main.py

# 5. Explore MLflow experiments
mlflow ui
# Open: http://localhost:5000
```

### Option 2: Docker

```bash
# Run full pipeline in container
docker-compose up mlops-engine

# Run MLflow UI
docker-compose up mlflow-ui
# Open: http://localhost:5000
```

### Options

```bash
python3 main.py                   # Full pipeline (all 5 stages)
python3 main.py --skip-training   # Skip training, use existing champion model
python3 main.py --drift-only      # Drift detection only
```

---

## Real-World Applications

**Financial Services** — Credit card issuers, mortgage lenders, and insurance companies retrain risk models on a quarterly cycle. This pipeline automates what formerly required manual analyst intervention: detect when the population of applicants has shifted (economic conditions, product changes), quantify the degradation, and generate the retraining brief for the modeling team.

**Healthcare** — Replace `default_risk` with `readmission_risk`. The same drift detection detects when patient demographics shift (new hospital catchment area, seasonal disease patterns), automatically flagging when the clinical risk model needs recalibration before it harms patients.

**Retail & E-Commerce** — Replace loan features with customer behavioral signals. Drift detection identifies when purchase patterns shift (seasonal trends, competitive pressure), triggering recommendation model retraining before conversion rates drop.

**Regulatory Compliance** — Financial regulators (CECL, SR 11-7 model risk) require documented evidence that production models are monitored and that performance degradation triggers a defined response. This pipeline generates the audit trail: drift reports, performance logs, and retraining recommendations with timestamps.

---

## MLflow Experiment Tracking

After running the pipeline, explore all experiments:

```bash
mlflow ui
```

Open `http://localhost:5000` to see:
- All 5 training runs with full parameter and metric comparison
- Model artifacts and SHAP plots per run
- Registered model versions in the Model Registry
- Run comparison: filter by AUC, F1, CV score

---

## Future Extensions (Bullet Bank)

- **PyTorch LSTM/Transformer**: Replace MLP with deep learning temporal models for time-series risk
- **Evidently AI reports**: Replace custom PSI/KS with Evidently HTML drift reports
- **Apache Airflow DAGs**: Replace manual pipeline with scheduled retraining DAG
- **AWS SageMaker deployment**: Package champion model as SageMaker endpoint
- **Azure ML integration**: Connect MLflow to Azure ML workspace
- **Feature Store (Feast)**: Centralize feature definitions and historical feature retrieval
- **Weights & Biases**: Add W&B as alternative/complement to MLflow tracking
- **Real-time API serving**: FastAPI endpoint wrapping champion model with live scoring

---

*Built by Raja Palagummi | rajapalagummi.com | github.com/rajapalagummi*
