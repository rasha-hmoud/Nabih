"""
baselines_30.py
===============
Compares the final XGBoost model with three simpler forecasts on the same
held-out test period (production fold, 2025-03-03 .. 2025-12-01).

    Run-rate persistence   30 x mean daily net cash flow over [t-29, t]
    Seasonal naive         net cash flow of the same 30-day window last year
                           (the yoy_target feature, [t-364, t-335])
    Linear regression      the same 30 features, fitted on the training
                           segment; warm-up gaps filled with training medians

Every forecast uses only information available on day t.

Run:  python3 src/baselines_30.py
"""

from __future__ import annotations

import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

from feature_engineering_30 import HORIZON, SELECTED_FEATURES_30, TARGET, load_dataset
from final_pipeline_30 import (DATA_PATH, MODELS_DIR, RESULTS_DIR, chronological_split,
                               predict, prepare, score)


def run_rate(part: pd.DataFrame) -> np.ndarray:
    """30 x mean daily net cash flow over the last 30 days, [t-29, t]."""
    raw = load_dataset(DATA_PATH).sort_values(["company_id", "date"])
    raw["_net_mean30"] = (raw.groupby("company_id")["net_cash_flow"]
                             .transform(lambda s: s.rolling(30, min_periods=1).mean()))
    merged = part[["company_id", "date"]].merge(
        raw[["company_id", "date", "_net_mean30"]], on=["company_id", "date"], how="left")
    return HORIZON * merged["_net_mean30"].values


def seasonal_naive(part: pd.DataFrame) -> np.ndarray:
    """Same 30-day window one year earlier."""
    return part["yoy_target"].values


def linear_regression(train: pd.DataFrame, part: pd.DataFrame) -> np.ndarray:
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression())
    model.fit(train[SELECTED_FEATURES_30], train[TARGET].values)
    return model.predict(part[SELECTED_FEATURES_30])


def main():
    df = prepare()
    tr, va, te = chronological_split(df)
    y = te[TARGET].values

    xgb = XGBRegressor()
    xgb.load_model(os.path.join(MODELS_DIR, "model_30.json"))

    rows = {
        "Run-rate persistence": run_rate(te),
        "Seasonal naive": seasonal_naive(te),
        "Linear regression": linear_regression(tr, te),
        "XGBoost (final)": predict(xgb, te),
    }
    results = {name: score(y, pred) for name, pred in rows.items()}

    print(f"Test period: {te.date.min().date()} .. {te.date.max().date()}  n={len(te):,}\n")
    print(f"{'Model':24s} {'R2':>7s} {'MAE':>10s} {'WAPE':>7s}")
    for name, s in results.items():
        print(f"{name:24s} {s['R2']:7.3f} {s['MAE']:10,.0f} {s['WAPE']:7.3f}")

    with open(os.path.join(RESULTS_DIR, "baseline_comparison.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved: results/baseline_comparison.json")


if __name__ == "__main__":
    main()
