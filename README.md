![Nabih: AI cash flow forecasting](docs/images/nabih_banner.jpg)

# Nabih (نبيه): SME Cash-Flow Forecasting & Early Liquidity-Risk Detection

Nabih forecasts how much net cash a small or medium-sized business will have over the next 30 days, then turns that forecast into a plain warning: **Safe** or **At Risk** of running short on cash.

**Live demo:** [nabih-cashflow on Azure](https://nabih-cashflow-dtacfaf5gyf2bdhc.westus3-01.azurewebsites.net). Upload a company's daily cash history to get the 30-day forecast and liquidity verdict.

Team project, Saudi Digital Academy Data Science Bootcamp (2026). Team: Farah Alharbi, Maymunah Aljammaz, Fai Aldossery and Rasha Almutairi.

**My contribution (Rasha):** data cleaning and preparation, feature engineering (the 30-feature set), training the XGBoost model, and evaluating it with chronological validation and the leakage audit.

## How it works

![How Nabih works: upload data, validation and preparation, 30-day AI forecast, liquidity classification](docs/images/nabih_how_it_works.jpg)

1. **Upload:** the business uploads its daily cash history (CSV or Excel).
2. **Validate and prepare:** the data is checked and cleaned, and the 30 features are built.
3. **Forecast:** the XGBoost model predicts net cash flow for the next 30 days.
4. **Classify liquidity:** the forecast becomes a Safe / At Risk verdict with a risk score.

## Results

| | |
|---|---|
| Test R² | **0.85** on the final test period (Mar to Dec 2025), **0.66** on average across three test periods |
| Test MAE | **41,627 SAR** per 30-day window |
| Risk warning agreement | **97.4%** of test days get the same Safe / At Risk verdict as the actual cash flow would give (At Risk precision 94.2%, recall 92.1%) |
| Leakage audit | **PASS**, with a control test that proves the audit can catch a leak |

**Compared with simpler forecasts** on the same test period, XGBoost cuts the error by 14% against linear regression and by 44% against "same period last year":

![XGBoost vs baselines](results/figures/baseline_comparison.png)

**Forecast vs actual** for each of the six companies on the test period:

![Forecast vs actual](results/figures/forecast_vs_actual.png)

**The risk layer** turns each forecast into days of cash coverage. Days below 30 days of coverage are flagged At Risk:

![Risk layer example](results/figures/risk_layer_example.png)

## What makes it reliable

- **No look-ahead:** every financial feature uses only data up to day t. The leakage audit corrupts all future data and confirms that no feature changes.
- **Honest evaluation:** the data is split by time, never shuffled, with a 30-day gap between training, validation and test so their forecast windows cannot overlap. The test set was scored once.
- **Saudi business calendar:** features for Ramadan, Eid al-Fitr, paydays, weekends and VAT / zakat dates.
- **Growth-safe target:** the model predicts cash flow relative to recent inflow, so it still works when a business grows beyond the levels seen in training.

## Limitations

- The data is **synthetic** (6 simulated SMEs, 2021 to 2025) because real SME transactions are confidential. The results show the method works, not that it will reach the same accuracy on real businesses.
- Accuracy depends on the period: test R² ranged from 0.49 to 0.85 across three test periods.
- The model sees daily totals, so it cannot point to individual bills.

## Project structure

```
Nabih/
├── data/
│   └── sme_cashflow_dataset.csv        dataset (6 synthetic SMEs, 10,956 daily rows)
├── src/
│   ├── feature_engineering_30.py       builds the 30 features (calendar + financial)
│   ├── final_pipeline_30.py            load → features → split → train → predict → risk layer
│   ├── baselines_30.py                 run-rate, seasonal naive and linear regression baselines
│   ├── compare_30_model.py             three-fold stability evaluation
│   ├── leakage_audit_30.py             four-test leakage audit (exit code 0 = pass)
│   └── verify_final.py                 21-point project checklist
├── models/
│   └── model_30.json                   trained XGBoost production model
├── results/
│   ├── final_model_metrics.json        metrics for all folds, mean and std
│   ├── final_model_metrics_production_fold.json
│   ├── baseline_comparison.json
│   ├── predictions_test_30.csv         test-period forecasts
│   ├── risk_layer_test_30.csv          daily Safe / At Risk verdicts
│   └── figures/                        charts used in this README
├── docs/
│   ├── METHODOLOGY.md                  full technical detail and all metrics
│   ├── final_feature_list.json         the 30 features: type, description, source window
│   └── images/                         banner and poster
├── requirements.txt
└── README.md
```

## Quick start

```bash
pip install -r requirements.txt
python3 src/leakage_audit_30.py     # PASS / FAIL, exit code 0 on pass
python3 src/final_pipeline_30.py    # trains the production model, writes predictions + risk layer
python3 src/baselines_30.py         # compares XGBoost with the three baselines
python3 src/compare_30_model.py     # three-fold stability report
python3 src/verify_final.py         # runs the full project checklist
```

All randomness is seeded, so the same data gives the same results.

**Full technical detail** (target definition, all 30 features, the evaluation protocol, the leakage audit tests and per-company metrics) is in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

<details>
<summary><b>Project poster</b></summary>

![Nabih project poster](docs/images/nabih_poster.jpg)

</details>
