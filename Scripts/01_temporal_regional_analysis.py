"""
01_temporal_regional_analysis.py
--------------------------------
Temporal and regional statistical analysis of Google Trends Relative Search
Volume (RSV) for five fungal infections in Brazil (2015–2025):
Candidiasis, Sporotrichosis, Cryptococcosis, Aspergillosis, and Histoplasmosis.

Methods implemented:
  1. Descriptive statistics (Median and Interquartile Range - IQR).
  2. Regional/state-level comparison via Kruskal-Wallis H-test.
  3. Monthly/seasonal comparison via Friedman test.
  4. Seasonal Autoregressive Integrated Moving Average (SARIMA) modeling.

Expected input files (place inside a `data/` directory):
  - data/rsv_monthly_2015_2025.csv
      Columns: date (YYYY-MM-DD), candidiasis, sporotrichosis,
               cryptococcosis, aspergillosis, histoplasmosis
  - data/rsv_by_state_uf.csv
      Columns: uf, region, candidiasis, sporotrichosis,
               cryptococcosis, aspergillosis, histoplasmosis
"""

import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox

warnings.filterwarnings("ignore")

MYCOSES = [
    "candidiasis",
    "sporotrichosis",
    "cryptococcosis",
    "aspergillosis",
    "histoplasmosis",
]


def descriptive_summary(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Compute Median, Q1, Q3, and IQR for each mycosis."""
    rows = []
    for col in cols:
        series = df[col].dropna()
        q1 = series.quantile(0.25)
        med = series.median()
        q3 = series.quantile(0.75)
        rows.append(
            {
                "Mycosis": col.capitalize(),
                "Median": round(med, 2),
                "Q1": round(q1, 2),
                "Q3": round(q3, 2),
                "IQR": round(q3 - q1, 2),
            }
        )
    return pd.DataFrame(rows)


def run_kruskal_wallis_by_region(df_uf: pd.DataFrame) -> pd.DataFrame:
    """Test regional differences in RSV across the 5 Brazilian macro-regions."""
    results = []
    regions = df_uf["region"].dropna().unique()

    for disease in MYCOSES:
        groups = [
            df_uf.loc[df_uf["region"] == reg, disease].dropna().values
            for reg in regions
        ]
        stat, p_val = stats.kruskal(*groups)
        results.append(
            {
                "Mycosis": disease.capitalize(),
                "Kruskal_Wallis_H": round(stat, 4),
                "p_value": p_val,
            }
        )
    return pd.DataFrame(results)


def run_friedman_seasonality(df_monthly: pd.DataFrame) -> pd.DataFrame:
    """
    Test monthly/seasonal differences across years (blocks = years,
    treatments = 12 calendar months) using the Friedman test.
    """
    df = df_monthly.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month

    results = []
    for disease in MYCOSES:
        pivot = df.pivot_table(index="year", columns="month", values=disease)
        pivot = pivot.dropna()  # Keep complete 12-month years only
        month_arrays = [pivot[m].values for m in range(1, 13)]
        stat, p_val = stats.friedmanchisquare(*month_arrays)
        results.append(
            {
                "Mycosis": disease.capitalize(),
                "Friedman_Chi2": round(stat, 4),
                "p_value": p_val,
                "Complete_Years": len(pivot),
            }
        )
    return pd.DataFrame(results)


def fit_sarima_model(
    series: pd.Series,
    order: tuple = (1, 1, 1),
    seasonal_order: tuple = (1, 1, 1, 12),
) -> dict:
    """Fit a SARIMA model and evaluate goodness-of-fit and residual white noise."""
    model = SARIMAX(
        series,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False)
    lb_test = acorr_ljungbox(fitted.resid.dropna(), lags=[12], return_df=True)

    return {
        "AIC": round(fitted.aic, 2),
        "BIC": round(fitted.bic, 2),
        "LjungBox_p_lag12": round(float(lb_test["lb_pvalue"].iloc[0]), 4),
        "model_fit": fitted,
    }


def main():
    monthly_path = os.path.join("data", "rsv_monthly_2015_2025.csv")
    uf_path = os.path.join("data", "rsv_by_state_uf.csv")

    if os.path.exists(monthly_path):
        df_monthly = pd.read_csv(monthly_path)
        print("=== Descriptive Statistics (Monthly RSV) ===")
        print(descriptive_summary(df_monthly, MYCOSES).to_string(index=False))

        print("\n=== Friedman Test (Monthly Seasonality) ===")
        print(run_friedman_seasonality(df_monthly).to_string(index=False))

        print("\n=== SARIMA Modeling Summary ===")
        df_monthly["date"] = pd.to_datetime(df_monthly["date"])
        df_monthly = df_monthly.sort_values("date").set_index("date")
        for disease in MYCOSES:
            res = fit_sarima_model(df_monthly[disease].dropna())
            print(
                f"{disease.capitalize():15s} | AIC={res['AIC']:7.2f} | "
                f"BIC={res['BIC']:7.2f} | Ljung-Box p(12)={res['LjungBox_p_lag12']:.4f}"
            )
    else:
        print(f"[Info] File not found: {monthly_path}")
        print("Place your monthly Google Trends CSV in `data/` to run temporal analyses.")

    if os.path.exists(uf_path):
        df_uf = pd.read_csv(uf_path)
        print("\n=== Kruskal-Wallis Test (Brazilian Macro-Regions) ===")
        print(run_kruskal_wallis_by_region(df_uf).to_string(index=False))
    else:
        print(f"[Info] File not found: {uf_path}")
        print("Place your state-level CSV in `data/` to run regional analyses.")


if __name__ == "__main__":
    main()
