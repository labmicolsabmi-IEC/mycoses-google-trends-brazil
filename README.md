## Online Search Interest in Mycoses in Brazil (2015–2025)

Python scripts for spatial-temporal analysis, ecological correlations, and semantic network modeling of digital search interest (Google Trends Relative Search Volume, RSV) for five fungal infections in Brazil (2015–2025): **Candidiasis**, **Sporotrichosis**, **Cryptococcosis**, **Aspergillosis**, and **Histoplasmosis**.

## Repository Structure

```text
mycoses-google-trends-brazil/
├── Scripts/
│   ├── 01_temporal_regional_analysis.py   # Descriptive stats, Kruskal-Wallis, Friedman, SARIMA
│   ├── 02_ecological_correlations.py      # Spearman/Pearson correlations & Figure 4 heatmap
│   └── 03_semantic_networks.py            # Ontological semantic networks & Figure 5 panel
├── .gitignore                             # Python gitignore rules
├── LICENSE                                # MIT License
├── README.md                              # Project documentation
└── requirements.txt                       # Exact Python package versions
```

## Requirements

- **Python:** 3.10.16
- **Libraries:** `pandas==2.0.0`, `numpy==1.26.3`, `scipy==1.12.0`, `statsmodels==0.14.0`, `matplotlib==3.6.0`, `seaborn==0.12.2`, `networkx==3.4.2`

Install exact dependencies via pip:

```bash
pip install -r requirements.txt
```

## Methods Summary

- **Temporal & Regional Analysis:** Friedman and Kruskal-Wallis tests, plus SARIMA modeling for seasonal predictability.
- **Ecological Correlations:** Spearman (ρ) and Pearson (r) correlations between state-level RSV (N = 27 Federative Units), Human Development Index (HDI), population density, mean precipitation, and mean temperature.
- **Semantic Networks:** Graph-based mapping of related search queries categorized into four ontological domains (Clinical Signs, Symptoms & Sites; Pharmacotherapy & Management; Reservoir, Vector & Ecological Niche; and Nosological Concept & General Query).

## Data Availability

Google Trends data are publicly available at [trends.google.com](https://trends.google.com/). Socioeconomic, demographic, climatic, and epidemiological indicators were obtained from IBGE/PNUD, INMET, and DATASUS. Processed datasets compiled for this study are available from the corresponding author upon reasonable request.

## Citation

If you use this code or data in your research, please cite the associated manuscript:

> *[Authors]. Regional differences and temporal predictability in digital searches for mycoses in Brazil: infodemiology implications for public health surveillance. [Journal], [Year].*

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
