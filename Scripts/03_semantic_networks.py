"""
03_semantic_networks.py
-----------------------
Generates Figure 5: Semantic architecture of digital queries associated with
five fungal infections in Brazil (2015–2025).

Node sizes are proportional to the Median RSV (2015–2025) of each search term,
grouped into four ontological domains:
  - Clinical Signs, Symptoms & Sites (coral/red)
  - Pharmacotherapy & Management (blue)
  - Reservoir, Vector & Ecological Niche (teal/green)
  - Nosological Concept & General Query (purple)

Outputs high-resolution PNG (300 DPI), TIFF (LZW, 300 DPI), and vector PDF
into the `figures/` directory.
"""

import os
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

COLOR_MAP_CATEGORIES = {
    "Clinical": "#e26d5c",     # Coral/red
    "Pharma": "#2b83ba",       # Blue
    "Environment": "#2a9d8f",  # Teal/green
    "Concept": "#7b3294",      # Purple
}

MYCOSES_SEMANTIC_DATA = {
    "Candidiasis": {
        "nodes": [
            ("Symptoms", 7.2, "Clinical"),
            ("Discharge", 5.2, "Clinical"),
            ("Vaginal", 6.5, "Clinical"),
            ("Male", 5.2, "Clinical"),
            ("Female", 4.1, "Clinical"),
            ("Treatment", 7.6, "Pharma"),
            ("Ointment", 9.8, "Pharma"),
            ("Fluconazole", 8.8, "Pharma"),
            ("Nystatin", 3.8, "Pharma"),
            ("Medication", 10.3, "Pharma"),
            ("Candida", 19.4, "Concept"),
            ("What is it?", 9.0, "Concept"),
        ],
        "edges": [
            ("Symptoms", "Discharge"),
            ("Discharge", "Vaginal"),
            ("Vaginal", "Male"),
            ("Vaginal", "Female"),
            ("Treatment", "Ointment"),
            ("Treatment", "Fluconazole"),
            ("Treatment", "Medication"),
            ("Ointment", "Nystatin"),
            ("Treatment", "Symptoms"),
            ("Candida", "What is it?"),
            ("Candida", "Symptoms"),
            ("Candida", "Treatment"),
        ],
    },
    "Sporotrichosis": {
        "nodes": [
            ("In Cats", 273.5, "Environment"),
            ("In Humans", 133.8, "Clinical"),
            ("Feline", 21.7, "Environment"),
            ("Symptoms", 12.5, "Clinical"),
            ("Photos", 7.1, "Clinical"),
            ("Treatment", 47.5, "Pharma"),
            ("Medication", 1.9, "Pharma"),
            ("Disease", 42.9, "Concept"),
            ("Fungus", 2.8, "Concept"),
            ("What is it?", 2.8, "Concept"),
        ],
        "edges": [
            ("In Cats", "In Humans"),
            ("In Cats", "Feline"),
            ("In Cats", "Treatment"),
            ("In Humans", "Treatment"),
            ("Symptoms", "Photos"),
            ("Symptoms", "In Humans"),
            ("Symptoms", "In Cats"),
            ("Treatment", "Medication"),
            ("Fungus", "Disease"),
            ("Disease", "What is it?"),
            ("Disease", "In Humans"),
            ("Fungus", "In Cats"),
        ],
    },
    "Cryptococcosis": {
        "nodes": [
            ("Pigeon Transm.", 14.5, "Environment"),
            ("Pulmonary", 66.7, "Clinical"),
            ("Cerebral/Neuro", 28.5, "Clinical"),
            ("Symptoms", 61.8, "Clinical"),
            ("In Cats", 63.2, "Environment"),
            ("Feline", 21.7, "Environment"),
            ("In Dogs", 15.5, "Environment"),
            ("In Humans", 21.2, "Clinical"),
            ("What is it?", 48.3, "Concept"),
        ],
        "edges": [
            ("Pigeon Transm.", "Pulmonary"),
            ("Pigeon Transm.", "In Humans"),
            ("Pulmonary", "Cerebral/Neuro"),
            ("Symptoms", "Cerebral/Neuro"),
            ("Symptoms", "Pulmonary"),
            ("In Humans", "Pulmonary"),
            ("In Cats", "Feline"),
            ("In Cats", "In Dogs"),
            ("In Cats", "In Humans"),
            ("Pulmonary", "What is it?"),
        ],
    },
    "Aspergillosis": {
        "nodes": [
            ("Bronchopulm.", 31.3, "Clinical"),
            ("Invasive", 22.2, "Clinical"),
            ("Pulmonary", 18.0, "Clinical"),
            ("Symptoms", 21.4, "Clinical"),
            ("Treatment", 29.6, "Pharma"),
            ("Prevention", 22.4, "Environment"),
            ("Transmission", 22.4, "Environment"),
            ("Precaution", 0.4, "Environment"),
            ("What is it?", 14.6, "Concept"),
            ("Is it curable?", 1.6, "Concept"),
        ],
        "edges": [
            ("Pulmonary", "Bronchopulm."),
            ("Bronchopulm.", "Invasive"),
            ("Invasive", "Treatment"),
            ("Treatment", "Is it curable?"),
            ("Transmission", "Prevention"),
            ("Prevention", "Precaution"),
            ("Symptoms", "Bronchopulm."),
            ("What is it?", "Transmission"),
            ("Transmission", "Pulmonary"),
        ],
    },
    "Histoplasmosis": {
        "nodes": [
            ("Bat", 46.8, "Environment"),
            ("Cave", 32.0, "Environment"),
            ("Pulmonary", 53.9, "Clinical"),
            ("Disseminated", 30.5, "Clinical"),
            ("In the Liver", 10.0, "Clinical"),
            ("Symptoms", 66.7, "Clinical"),
            ("Treatment", 67.8, "Pharma"),
            ("What is it?", 87.3, "Concept"),
            ("Disease", 67.8, "Concept"),
        ],
        "edges": [
            ("Bat", "Cave"),
            ("Cave", "Pulmonary"),
            ("Pulmonary", "Disseminated"),
            ("Disseminated", "In the Liver"),
            ("Symptoms", "Pulmonary"),
            ("Treatment", "Disseminated"),
            ("Disease", "What is it?"),
            ("What is it?", "Pulmonary"),
        ],
    },
}

SEEDS = {
    "Candidiasis": 42,
    "Sporotrichosis": 105,
    "Cryptococcosis": 33,
    "Aspergillosis": 12,
    "Histoplasmosis": 99,
}


def calc_node_size(median_rsv: float) -> float:
    """Scale node area proportionally to median RSV for visual readability."""
    return 1150 + (np.sqrt(median_rsv) * 145)


def generate_semantic_networks(output_prefix: str = "figure5_semantic_networks_en") -> None:
    """Build and export the 2x3 semantic network panel."""
    fig, axes = plt.subplots(2, 3, figsize=(24, 15), dpi=300)
    axes = axes.flatten()

    for idx, (disease, dinfo) in enumerate(MYCOSES_SEMANTIC_DATA.items()):
        ax = axes[idx]
        G = nx.Graph()

        node_sizes = []
        node_colors = []
        for term, rsv, cat in dinfo["nodes"]:
            G.add_node(term, rsv=rsv, cat=cat)
            node_sizes.append(calc_node_size(rsv))
            node_colors.append(COLOR_MAP_CATEGORIES[cat])

        for u, v in dinfo["edges"]:
            G.add_edge(u, v)

        k_val = 1.85 if disease == "Sporotrichosis" else 1.55
        pos = nx.spring_layout(G, seed=SEEDS[disease], k=k_val, iterations=160)
        if disease == "Sporotrichosis":
            pos = {n: (x * 1.25, y) for n, (x, y) in pos.items()}

        nx.draw_networkx_edges(G, pos, ax=ax, width=2.0, edge_color="#888888", alpha=0.65)
        nx.draw_networkx_nodes(
            G,
            pos,
            ax=ax,
            node_size=node_sizes,
            node_color=node_colors,
            edgecolors="#333333",
            linewidths=1.8,
            alpha=0.92,
        )

        for node, (x, y) in pos.items():
            rsv = G.nodes[node]["rsv"]
            lbl = f"{node}\n({rsv:.1f})"
            ax.text(
                x,
                y,
                lbl,
                fontsize=12.5,
                fontweight="bold",
                ha="center",
                va="center",
                color="#111111",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.88),
            )

        ax.set_title(
            f"{chr(65 + idx)}. {disease.upper()}",
            fontsize=19,
            fontweight="bold",
            pad=16,
            color="#1a1a1a",
        )
        ax.axis("off")
        ax.margins(0.18)

    # Legend in the 6th subplot
    ax_leg = axes[5]
    ax_leg.axis("off")

    legend_elements = [
        plt.Line2D(
            [0], [0], marker="o", color="w",
            label="Clinical Signs, Symptoms & Sites",
            markerfacecolor=COLOR_MAP_CATEGORIES["Clinical"],
            markersize=20, markeredgecolor="#333", markeredgewidth=1.5,
        ),
        plt.Line2D(
            [0], [0], marker="o", color="w",
            label="Pharmacotherapy & Management",
            markerfacecolor=COLOR_MAP_CATEGORIES["Pharma"],
            markersize=20, markeredgecolor="#333", markeredgewidth=1.5,
        ),
        plt.Line2D(
            [0], [0], marker="o", color="w",
            label="Reservoir, Vector & Ecological Niche",
            markerfacecolor=COLOR_MAP_CATEGORIES["Environment"],
            markersize=20, markeredgecolor="#333", markeredgewidth=1.5,
        ),
        plt.Line2D(
            [0], [0], marker="o", color="w",
            label="Nosological Concept & General Query",
            markerfacecolor=COLOR_MAP_CATEGORIES["Concept"],
            markersize=20, markeredgecolor="#333", markeredgewidth=1.5,
        ),
        plt.Line2D([0], [0], color="#888888", lw=3.0, label="Direct Functional Semantic Link"),
    ]

    leg = ax_leg.legend(
        handles=legend_elements,
        loc="center",
        fontsize=15,
        frameon=True,
        title="ONTOLOGICAL NODE CATEGORIES\nNode Area ∝ Median RSV (2015–2025)\nLabel: Search Term (Median RSV)",
        title_fontsize=16,
        borderpad=1.8,
        labelspacing=1.6,
    )
    leg.get_frame().set_edgecolor("#777777")
    leg.get_frame().set_linewidth(1.6)
    leg.get_frame().set_facecolor("#ffffff")

    plt.tight_layout(pad=2.2)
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


if __name__ == "__main__":
    generate_semantic_networks()
