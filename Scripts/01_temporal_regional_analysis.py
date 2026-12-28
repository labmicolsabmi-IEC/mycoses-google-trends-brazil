"""
01_temporal_regional_analysis.py
--------------------------------
Temporal and regional statistical analysis of Google Trends Relative Search
Volume (RSV) for five fungal infections in Brazil (2015–2025):
Candidiasis, Sporotrichosis, Cryptococcosis, Aspergillosis, and Histoplasmosis.

Validated environment:
  Python 3.10.16 | pandas 2.0.0 | numpy 1.26.3 | scipy 1.12.0 |
  statsmodels 0.14.0 | matplotlib 3.6.0 | seaborn 0.12.2

Methods implemented:
  1. Normality assessment via Shapiro-Wilk test (alpha = 0.05).
  2. Robust descriptive statistics (Median, Q1, Q3, and Interquartile Range - IQR).
  3. Geographic comparison across the five Brazilian macro-regions via
     Kruskal-Wallis H-test.
  4. Monthly seasonality assessment across years via Friedman test.
  5. Diagnostic ACF/PACF plots for seasonal time-series structure.
  6. Seasonal Autoregressive Integrated Moving Average (SARIMA, s = 12)
     order selection via Akaike Information Criterion (AIC) minimization
     and residual white-noise verification via Ljung-Box test.

Expected input files (place inside a `data/` directory):
  - data/rsv_monthly_2015_2025.csv
      Columns: date (YYYY-MM-DD), candidiasis, sporotrichosis,
               cryptococcosis, aspergillosis, histoplasmosis
  - data/rsv_by_state_uf.csv
      Columns: uf, region, candidiasis, sporotrichosis,
               cryptococcosis, aspergillosis, histoplasmosis
"""

import itertools
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

MYCOSES = [
    "candidiasis",
    "sporotrichosis",
    "cryptococcosis",
    "aspergillosis",
    "histoplasmosis",
]


def run_shapiro_wilk(df: pd.DataFrame, cols: list[str], alpha: float = 0.05) -> pd.DataFrame:
    """Assess normality of each RSV distribution using the Shapiro-Wilk test."""
    rows = []
    for col in cols:
        series = df[col].dropna()
        stat, p_val = stats.shapiro(series)
        rows.append(
            {
                "Mycosis": col.capitalize(),
                "N": len(series),
                "Shapiro_W": round(float(stat), 4),
                "p_value": p_val,
                "Normal_at_alpha": "Yes" if p_val >= alpha else "No",
            }
        )
    return pd.DataFrame(rows)


def descriptive_summary(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Compute Median, Q1, Q3, and Interquartile Range (IQR) for each mycosis."""
    rows = []
    for col in cols:
        series = df[col].dropna()
        q1 = series.quantile(0.25)
        med = series.median()
        q3 = series.quantile(0.75)
        rows.append(
            {
                "Mycosis": col.capitalize(),
                "Median": round(float(med), 2),
                "Q1": round(float(q1), 2),
                "Q3": round(float(q3), 2),
                "IQR": round(float(q3 - q1), 2),
            }
        )
    return pd.DataFrame(rows)


def run_kruskal_wallis_by_region(df_uf: pd.DataFrame) -> pd.DataFrame:
    """Test regional differences in RSV across the five Brazilian macro-regions."""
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
                "Kruskal_Wallis_H": round(float(stat), 4),
                "p_value": p_val,
            }
        )
    return pd.DataFrame(results)


def run_friedman_seasonality(df_monthly: pd.DataFrame) -> pd.DataFrame:
    """
    Test monthly/seasonal differences across years (blocks = complete years,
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
                "Friedman_Chi2": round(float(stat), 4),
                "p_value": p_val,
                "Complete_Years": len(pivot),
            }
        )
    return pd.DataFrame(results)


def plot_acf_pacf_diagnostics(
    df_monthly_indexed: pd.DataFrame,
    lags: int = 24,
    output_dir: str = "figures",
) -> None:
    """Generate diagnostic ACF and PACF plots for each monthly RSV series."""
    sns.set_theme(style="whitegrid")
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(len(MYCOSES), 2, figsize=(12, 14), dpi=300)
    for idx, disease in enumerate(MYCOSES):
        series = df_monthly_indexed[disease].dropna()
        max_lags = min(lags, (len(series) // 2) - 1)
        plot_acf(series, lags=max_lags, ax=axes[idx, 0], title=f"{disease.capitalize()} — ACF")
        plot_pacf(series, lags=max_lags, ax=axes[idx, 1], method="ywm", title=f"{disease.capitalize()} — PACF")

    plt.tight_layout()
    out_path = os.path.join(output_dir, "diagnostics_acf_pacf.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved {out_path}")


def select_best_sarima(
    series: pd.Series,
    p_values: tuple = (0, 1),
    d_values: tuple = (0, 1),
    q_values: tuple = (0, 1),
    P_values: tuple = (0, 1),
    D_values: tuple = (0, 1),
    Q_values: tuple = (0, 1),
    s: int = 12,
) -> dict:
    """
    Select SARIMA(p, d, q) x (P, D, Q)_12 orders by minimizing the Akaike
    Information Criterion (AIC) and verify residual white noise via Ljung-Box.
    """
    best_aic = np.inf
    best_order = None
    best_seasonal_order = None
    best_fit = None

    for order in itertools.product(p_values, d_values, q_values):
        for s_order in itertools.product(P_values, D_values, Q_values):
            seasonal_order = (*s_order, s)
            try:
                model = SARIMAX(
                    series,
                    order=order,
                    seasonal_order=seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                fitted = model.fit(disp=False)
                if np.isfinite(fitted.aic) and fitted.aic < best_aic:
                    best_aic = fitted.aic
                    best_order = order
                    best_seasonal_order = seasonal_order
                    best_fit = fitted
            except Exception:
                continue

    if best_fit is None:
        raise RuntimeError("No SARIMA model converged for the provided series.")

    lb_test = acorr_ljungbox(best_fit.resid.dropna(), lags=[12], return_df=True)
    return {
        "order": best_order,
        "seasonal_order": best_seasonal_order,
        "AIC": round(float(best_fit.aic), 2),
        "BIC": round(float(best_fit.bic), 2),
        "LjungBox_p_lag12": round(float(lb_test["lb_pvalue"].iloc[0]), 4),
        "model_fit": best_fit,
    }


def main():
    monthly_path = os.path.join("data", "rsv_monthly_2015_2025.csv")
    uf_path = os.path.join("data", "rsv_by_state_uf.csv")

    if os.path.exists(monthly_path):
        df_monthly = pd.read_csv(monthly_path)

        print("=== Shapiro-Wilk Normality Test (Monthly RSV) ===")
        print(run_shapiro_wilk(df_monthly, MYCOSES).to_string(index=False))

        print("\n=== Descriptive Statistics (Monthly RSV) ===")
        print(descriptive_summary(df_monthly, MYCOSES).to_string(index=False))

        print("\n=== Friedman Test (Monthly Seasonality) ===")
        print(run_friedman_seasonality(df_monthly).to_string(index=False))

        df_indexed = df_monthly.copy()
        df_indexed["date"] = pd.to_datetime(df_indexed["date"])
        df_indexed = df_indexed.sort_values("date").set_index("date")

        print("\n=== ACF/PACF Diagnostic Plots ===")
        plot_acf_pacf_diagnostics(df_indexed)

        print("\n=== SARIMA Model Selection (AIC Minimization, s = 12) ===")
        for disease in MYCOSES:
            res = select_best_sarima(df_indexed[disease].dropna())
            print(
                f"{disease.capitalize():15s} | Order={res['order']}x{res['seasonal_order']} | "
                f"AIC={res['AIC']:7.2f} | BIC={res['BIC']:7.2f} | "
                f"Ljung-Box p(12)={res['LjungBox_p_lag12']:.4f}"
            )
    else:
        print(f"[Info] File not found: {monthly_path}")
        print("Place your monthly Google Trends CSV in `data/` to run temporal analyses.")

    if os.path.exists(uf_path):
        df_uf = pd.read_csv(uf_path)
        print("\n=== Shapiro-Wilk Normality Test (State-level RSV) ===")
        print(run_shapiro_wilk(df_uf, MYCOSES).to_string(index=False))

        print("\n=== Kruskal-Wallis Test (Brazilian Macro-Regions) ===")
        print(run_kruskal_wallis_by_region(df_uf).to_string(index=False))
    else:
        print(f"[Info] File not found: {uf_path}")
        print("Place your state-level CSV in `data/` to run regional analyses.")


if __name__ == "__main__":
    main()
