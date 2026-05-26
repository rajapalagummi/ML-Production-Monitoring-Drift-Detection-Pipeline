"""
Synthetic Dataset Generator for MLOps Lifecycle Engine
Generates realistic credit/financial risk classification data with drift injection
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

np.random.seed(42)

def generate_baseline_dataset(n_samples: int = 5000, output_path: str = None) -> pd.DataFrame:
    """
    Generate baseline training dataset simulating financial risk features.
    Features: credit_score, debt_ratio, annual_income, employment_years,
              num_late_payments, loan_amount, loan_term, interest_rate,
              utilization_rate, num_accounts
    Target: default_risk (0=low risk, 1=high risk)
    """
    np.random.seed(42)

    credit_score      = np.random.normal(680, 80, n_samples).clip(300, 850).astype(int)
    annual_income     = np.random.lognormal(10.8, 0.5, n_samples).round(2)
    debt_ratio        = np.random.beta(2, 5, n_samples).round(4)
    employment_years  = np.random.gamma(3, 2, n_samples).clip(0, 40).round(1)
    num_late_payments = np.random.poisson(1.2, n_samples).clip(0, 20)
    loan_amount       = np.random.lognormal(10.0, 0.7, n_samples).round(2)
    loan_term         = np.random.choice([12, 24, 36, 48, 60, 84], n_samples, p=[0.05,0.10,0.35,0.20,0.25,0.05])
    interest_rate     = np.random.normal(8.5, 3.5, n_samples).clip(2.0, 28.0).round(2)
    utilization_rate  = np.random.beta(2, 4, n_samples).round(4)
    num_accounts      = np.random.poisson(5, n_samples).clip(1, 30)

    # Risk score formula (evidence-backed weights)
    risk_score = (
        -0.004 * credit_score
        + 0.8   * debt_ratio
        + 0.05  * num_late_payments
        + 0.002 * interest_rate
        + 0.3   * utilization_rate
        - 0.001 * np.log1p(annual_income)
        - 0.02  * employment_years
        + np.random.normal(0, 0.1, n_samples)
    )

    threshold        = np.percentile(risk_score, 78)
    default_risk     = (risk_score > threshold).astype(int)

    timestamps = [
        datetime(2024, 1, 1) + timedelta(hours=i * (8760 / n_samples))
        for i in range(n_samples)
    ]

    df = pd.DataFrame({
        "timestamp":        timestamps,
        "credit_score":     credit_score,
        "annual_income":    annual_income,
        "debt_ratio":       debt_ratio,
        "employment_years": employment_years,
        "num_late_payments":num_late_payments,
        "loan_amount":      loan_amount,
        "loan_term":        loan_term,
        "interest_rate":    interest_rate,
        "utilization_rate": utilization_rate,
        "num_accounts":     num_accounts,
        "default_risk":     default_risk,
    })

    if output_path:
        df.to_csv(output_path, index=False)
        print(f"[DataGenerator] Baseline dataset: {n_samples} records → {output_path}")

    return df


def generate_drifted_dataset(n_samples: int = 1000, drift_type: str = "covariate", output_path: str = None) -> pd.DataFrame:
    """
    Generate production dataset with injected drift.
    drift_type: 'covariate' (feature distribution shift) or 'concept' (label relationship shift)
    """
    np.random.seed(99)

    if drift_type == "covariate":
        # Simulate economic downturn: credit scores drop, debt ratios rise
        credit_score      = np.random.normal(620, 90, n_samples).clip(300, 850).astype(int)  # shifted down
        annual_income     = np.random.lognormal(10.5, 0.6, n_samples).round(2)               # lower income
        debt_ratio        = np.random.beta(3, 4, n_samples).round(4)                          # higher debt
        employment_years  = np.random.gamma(2, 2, n_samples).clip(0, 40).round(1)             # less stability
        num_late_payments = np.random.poisson(2.5, n_samples).clip(0, 20)                     # more late payments
        loan_amount       = np.random.lognormal(10.2, 0.8, n_samples).round(2)
        loan_term         = np.random.choice([12,24,36,48,60,84], n_samples, p=[0.03,0.08,0.30,0.22,0.30,0.07])
        interest_rate     = np.random.normal(11.0, 4.0, n_samples).clip(2.0, 28.0).round(2)  # rates up
        utilization_rate  = np.random.beta(3, 3, n_samples).round(4)                          # higher utilization
        num_accounts      = np.random.poisson(4, n_samples).clip(1, 30)
        drift_label       = "covariate_drift_economic_downturn"

    else:  # concept drift
        credit_score      = np.random.normal(680, 80, n_samples).clip(300, 850).astype(int)
        annual_income     = np.random.lognormal(10.8, 0.5, n_samples).round(2)
        debt_ratio        = np.random.beta(2, 5, n_samples).round(4)
        employment_years  = np.random.gamma(3, 2, n_samples).clip(0, 40).round(1)
        num_late_payments = np.random.poisson(1.2, n_samples).clip(0, 20)
        loan_amount       = np.random.lognormal(10.0, 0.7, n_samples).round(2)
        loan_term         = np.random.choice([12,24,36,48,60,84], n_samples, p=[0.05,0.10,0.35,0.20,0.25,0.05])
        interest_rate     = np.random.normal(8.5, 3.5, n_samples).clip(2.0, 28.0).round(2)
        utilization_rate  = np.random.beta(2, 4, n_samples).round(4)
        num_accounts      = np.random.poisson(5, n_samples).clip(1, 30)
        drift_label       = "concept_drift_label_shift"

    # Concept drift: relationship between features and target changes
    if drift_type == "concept":
        # Now employment_years matters MORE, credit score matters LESS
        risk_score = (
            -0.002 * credit_score           # halved credit importance
            + 0.8   * debt_ratio
            + 0.05  * num_late_payments
            + 0.002 * interest_rate
            + 0.3   * utilization_rate
            - 0.001 * np.log1p(annual_income)
            - 0.06  * employment_years      # tripled employment importance
            + np.random.normal(0, 0.1, n_samples)
        )
    else:
        risk_score = (
            -0.004 * credit_score
            + 0.8   * debt_ratio
            + 0.05  * num_late_payments
            + 0.002 * interest_rate
            + 0.3   * utilization_rate
            - 0.001 * np.log1p(annual_income)
            - 0.02  * employment_years
            + np.random.normal(0, 0.1, n_samples)
        )

    threshold    = np.percentile(risk_score, 78)
    default_risk = (risk_score > threshold).astype(int)

    timestamps = [
        datetime(2024, 6, 1) + timedelta(hours=i * (4380 / n_samples))
        for i in range(n_samples)
    ]

    df = pd.DataFrame({
        "timestamp":        timestamps,
        "credit_score":     credit_score,
        "annual_income":    annual_income,
        "debt_ratio":       debt_ratio,
        "employment_years": employment_years,
        "num_late_payments":num_late_payments,
        "loan_amount":      loan_amount,
        "loan_term":        loan_term,
        "interest_rate":    interest_rate,
        "utilization_rate": utilization_rate,
        "num_accounts":     num_accounts,
        "default_risk":     default_risk,
        "drift_type":       drift_label,
    })

    if output_path:
        df.to_csv(output_path, index=False)
        print(f"[DataGenerator] Drifted dataset ({drift_type}): {n_samples} records → {output_path}")

    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    generate_baseline_dataset(5000, "data/baseline_train.csv")
    generate_drifted_dataset(1000, "covariate", "data/production_covariate_drift.csv")
    generate_drifted_dataset(1000, "concept",   "data/production_concept_drift.csv")
    print("[DataGenerator] All datasets generated.")
