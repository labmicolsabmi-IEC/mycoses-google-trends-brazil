"""
02_ecological_correlations.py
-----------------------------
Ecological correlation analysis (Spearman's rho and Pearson's r) between
state-level Google Trends RSV (N = 27 Brazilian Federative Units, 2015–2025)
and socioeconomic/environmental indicators (HDI, Population Density,
Mean Precipitation, and Mean Temperature).

Also reproduces Figure 4 (Ecological Correlation Heatmap) in publication
quality (300 DPI PNG, TIFF, and vector PDF).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


def compute_correlations(
    df: pd.DataFrame,
    disease_cols: list[str],
    env_cols: list[str],
    method: str = "spearman",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute correlation coefficients and two-tailed p-values between
    disease RSV columns and ecological/socioeconomic columns.
    """
    corr_df = pd.DataFrame(index=disease_cols, columns=env_cols, dtype=float)
    pval_df = pd.DataFrame(index=disease_cols, columns=env_cols, dtype=float)

    for d in disease_cols:
        for e in env_cols:
            sub = df[[d, e]].dropna()
            if method == "spearman":
                r, p = stats.spearmanr(sub[d], sub[e])
            elif method == "pearson":
                r, p = stats.pearsonr(sub[d], sub[e])
            else:
                raise ValueError("method must be 'spearman' or 'pearson'")
            corr_df.loc[d, e] = r
            pval_df.loc[d, e] = p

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
    fig, ax = plt.subplots(figsize=(8.8, 7.2), dpi=300)

    im = ax.imshow(corr_matrix, cmap="coolwarm", vmin=-0.8, vmax=0.8, aspect="auto")

    # Configure axes
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_xticklabels(col_labels, fontsize=11, fontweight="bold")
    ax.set_yticklabels(row_labels, fontsize=11, fontweight="bold")
    ax.tick_params(top=False, bottom=False, left=False, right=False)

    # White gridlines separating cells
    ax.set_xticks(np.arange(-0.5, len(col_labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_labels), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=2.0)
    ax.tick_params(which="minor", bottom=False, left=False)

    for spine in ax.spines.values():
        spine.set_visible(False)

    # Annotate cells
    for i in range(corr_matrix.shape[0]):
        for j in range(corr_matrix.shape[1]):
            val = corr_matrix[i, j]
            p_val = pval_matrix[i, j]
            text = format_annotation(val, p_val)
            text_color = "white" if abs(val) >= 0.43 else "#1a1a1a"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color=text_color,
                fontsize=10.5,
                fontweight="bold" if p_val < 0.05 else "normal",
            )

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Spearman Coefficient (ρ)", fontsize=11, fontweight="bold", labelpad=10)
    cbar.ax.tick_params(labelsize=10)
    cbar.outline.set_visible(False)

    # Title and footnote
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
        diseases = [
            "candidiasis",
            "sporotrichosis",
            "cryptococcosis",
            "aspergillosis",
            "histoplasmosis",
            "global_mycoses",
        ]
        env_vars = ["hdi", "population_density", "mean_precipitation", "mean_temperature"]
        rho_df, p_df = compute_correlations(df_eco, diseases, env_vars, method="spearman")
        print("\n=== Recomputed Spearman Correlations ===")
        print(rho_df.round(3))
        print("\n=== Recomputed p-values ===")
        print(p_df.round(4))


if __name__ == "__main__":
    main()
