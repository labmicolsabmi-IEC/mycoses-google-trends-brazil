"""
02_ecological_correlations.py
-----------------------------
Ecological correlation analysis between state-level Google Trends RSV
(N = 27 Brazilian Federative Units, 2015–2025) and socioeconomic,
demographic, environmental, and epidemiological indicators:
  - Pearson's correlation coefficient (r): RSV vs. Human Development Index (HDI).
  - Spearman's rank correlation coefficient (rho): RSV vs. Population Density,
    Mean Precipitation, Mean Temperature, Standardized Mortality Rate, and
    Hospital Morbidity Rate (and non-parametric sensitivity checks).

Validated environment:
  Python 3.10.16 | pandas 2.0.0 | numpy 1.26.3 | scipy 1.12.0 |
  matplotlib 3.6.0 | seaborn 0.12.2

Also reproduces Figure 4 (Ecological Correlation Heatmap) in publication
quality (300 DPI PNG, LZW-compressed TIFF, and vector PDF).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


def compute_correlations(
    df: pd.DataFrame,
    disease_cols: list[str],
    predictor_cols: list[str],
    method: str = "spearman",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute correlation coefficients (Spearman's rho or Pearson's r) and
    two-tailed p-values between disease RSV columns and independent indicators.
    """
    corr_df = pd.DataFrame(index=disease_cols, columns=predictor_cols, dtype=float)
    pval_df = pd.DataFrame(index=disease_cols, columns=predictor_cols, dtype=float)

    for d in disease_cols:
        for pred in predictor_cols:
            sub = df[[d, pred]].dropna()
            if method == "spearman":
                r, p = stats.spearmanr(sub[d], sub[pred])
            elif method == "pearson":
                r, p = stats.pearsonr(sub[d], sub[pred])
            else:
                raise ValueError("method must be 'spearman' or 'pearson'")
            corr_df.loc[d, pred] = r
            pval_df.loc[d, pred] = p

    return corr_df, pval_df


def format_annotation(rho: float, p_val: float) -> str:
    """Format heatmap cell text with significance stars and p-value."""
    if p_val < 0.001:
        stars = "***"
        p_str = "(p<0.001)"
    elif p_val < 0.01:
        stars = "**"
        p_str = f"(p={p_val:.3f})"
    elif p_val < 0.05:
        stars = "*"
        p_str = f"(p={p_val:.3f})"
    else:
        stars = ""
        p_str = f"(p={p_val:.3f})"

    sign = "+" if rho >= 0 else ""
    return f"{sign}{rho:.2f}{stars}\n{p_str}"


def plot_ecological_heatmap(
    corr_matrix: np.ndarray,
    pval_matrix: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
    output_prefix: str = "figure4_ecological_correlations_en",
) -> None:
    """Generate publication-ready ecological correlation heatmap (Figure 4)."""
    sns.set_theme(style="white")

    corr_df = pd.DataFrame(corr_matrix, index=row_labels, columns=col_labels)
    annot_matrix = np.empty(corr_matrix.shape, dtype=object)
    for i in range(corr_matrix.shape[0]):
        for j in range(corr_matrix.shape[1]):
            annot_matrix[i, j] = format_annotation(corr_matrix[i, j], pval_matrix[i, j])

    fig, ax = plt.subplots(figsize=(8.8, 7.2), dpi=300)

    hm = sns.heatmap(
        corr_df,
        annot=annot_matrix,
        fmt="",
        cmap="coolwarm",
        vmin=-0.8,
        vmax=0.8,
        center=0.0,
        linewidths=2.0,
        linecolor="white",
        cbar_kws={"label": "Spearman Coefficient (ρ)", "fraction": 0.046, "pad": 0.04},
        ax=ax,
    )

    # Style cell annotations (bold significant cells, high-contrast text color)
    for idx, text_obj in enumerate(ax.texts):
        i, j = divmod(idx, corr_matrix.shape[1])
        val = corr_matrix[i, j]
        p_val = pval_matrix[i, j]
        text_obj.set_color("white" if abs(val) >= 0.43 else "#1a1a1a")
        text_obj.set_fontsize(10.5)
        text_obj.set_fontweight("bold" if p_val < 0.05 else "normal")

    ax.set_xticklabels(col_labels, fontsize=11, fontweight="bold", rotation=0)
    ax.set_yticklabels(row_labels, fontsize=11, fontweight="bold", rotation=0)
    ax.tick_params(top=False, bottom=False, left=False, right=False)

    cbar = hm.collections[0].colorbar
    cbar.set_label("Spearman Coefficient (ρ)", fontsize=11, fontweight="bold", labelpad=10)
    cbar.ax.tick_params(labelsize=10)
    cbar.outline.set_visible(False)

    ax.set_title(
        "Ecological Correlation: Mycoses RSV vs. Environmental & Demographic Variables (2015–2025)",
        fontsize=12,
        fontweight="bold",
        pad=14,
        color="#1a1a1a",
    )
    fig.text(
        0.14,
        0.02,
        "* p < 0.05 | ** p < 0.01 | *** p < 0.001 (N = 27 Brazilian Federative Units)",
        fontsize=9.5,
        color="#333333",
    )

    plt.tight_layout(rect=[0, 0.05, 1, 1])

    os.makedirs("figures", exist_ok=True)
    plt.savefig(os.path.join("figures", f"{output_prefix}.png"), dpi=300)
    plt.savefig(
        os.path.join("figures", f"{output_prefix}.tif"),
        dpi=300,
        format="tiff",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.savefig(os.path.join("figures", f"{output_prefix}.pdf"), format="pdf")
    plt.close()
    print(f"Saved figures/{output_prefix}.[png|tif|pdf]")


def main():
    # Validated Spearman correlation matrix from the manuscript (N = 27 UFs, 2015–2025)
    row_labels = [
        "Candidiasis",
        "Sporotrichosis",
        "Cryptococcosis",
        "Aspergillosis",
        "Histoplasmosis",
        "Global Mycoses",
    ]
    col_labels = [
        "Population Density",
        "Mean Precipitation",
        "Mean Temperature",
    ]

    rho_values = np.array(
        [
            [-0.48,  0.36,  0.65],
            [ 0.45, -0.11,  0.02],
            [-0.41,  0.49,  0.48],
            [ 0.11, -0.20, -0.43],
            [ 0.06,  0.21,  0.32],
            [-0.19,  0.29,  0.34],
        ]
    )

    p_values = np.array(
        [
            [0.011, 0.064, 0.0005],
            [0.020, 0.576, 0.928],
            [0.035, 0.010, 0.012],
            [0.571, 0.322, 0.025],
            [0.774, 0.284, 0.102],
            [0.337, 0.145, 0.084],
        ]
    )

    plot_ecological_heatmap(rho_values, p_values, row_labels, col_labels)

    # Optional: recompute directly from raw state-level CSV if present
    eco_path = os.path.join("data", "ecological_data_uf.csv")
    if os.path.exists(eco_path):
        df_eco = pd.read_csv(eco_path)
        candidate_diseases = [
            "candidiasis",
            "sporotrichosis",
            "cryptococcosis",
            "aspergillosis",
            "histoplasmosis",
            "global_mycoses",
        ]
        diseases = [c for c in candidate_diseases if c in df_eco.columns]

        # 1. Pearson correlation (r) for RSV vs. HDI
        if diseases and "hdi" in df_eco.columns:
            r_df, p_r_df = compute_correlations(df_eco, diseases, ["hdi"], method="pearson")
            print("\n=== Pearson Correlation (r): RSV vs. HDI ===")
            print(r_df.round(3))
            print("\n=== Pearson Two-Tailed p-values ===")
            print(p_r_df.round(4))

        # 2. Spearman correlation (rho) for demographic, climatic, and epidemiological indicators
        candidate_spearman = [
            "population_density",
            "mean_precipitation",
            "mean_temperature",
            "standardized_mortality_rate",
            "hospital_morbidity_rate",
        ]
        spearman_preds = [c for c in candidate_spearman if c in df_eco.columns]
        if diseases and spearman_preds:
            rho_df, p_rho_df = compute_correlations(
                df_eco, diseases, spearman_preds, method="spearman"
            )
            print("\n=== Spearman Correlations (rho): RSV vs. Ecological/Epidemiological Variables ===")
            print(rho_df.round(3))
            print("\n=== Spearman Two-Tailed p-values ===")
            print(p_rho_df.round(4))


if __name__ == "__main__":
    main()
