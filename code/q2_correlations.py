"""Question 2: how the indicators move together (Figures 2a and 2b)."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

from data_loader import (cross_section, set_style, save_svg, MY_COUNTRIES,
                         FOCUS, NAMES, COLORS, TEXT, TEXT_2, RESULTS_DIR)
from q1_ranking import goalpost_scores, SIX

LABELS = {
    "gdppc_ppp": "GDP per capita (log)",
    "life_exp": "Life expectancy",
    "u5mr": "Under-5 mortality",
    "ter_gross": "Tertiary enrolment",
    "internet": "Internet use",
    "lfp_female": "Women's LFP",
    "fertility": "Fertility rate",
    "urban": "Urban share",
}

SHORT = {
    "gdppc_ppp": "Income\n(log)",
    "life_exp": "Life\nexp.",
    "u5mr": "Child\nsurv.",
    "ter_gross": "Tert.\nenrol.",
    "internet": "Inter-\nnet",
    "lfp_female": "Women's\nLFP",
}

# Diverging palette: blue (negative) - light grey (zero) - red (positive)
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_grey_red", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#8b1a1b"])


def spearman_matrix(cs):
    data = cs.copy()
    data["gdppc_ppp"] = np.log(data["gdppc_ppp"])
    return data.corr(method="spearman")


def cluster_order(rho):
    """Order indicators so that ones that move together sit side by side.

    Distance = 1 - rho (so strongly positive pairs are close), average linkage
    with optimal leaf ordering.
    """
    dist = squareform((1 - rho).values, checks=False)
    tree = linkage(dist, method="average", optimal_ordering=True)
    return list(rho.columns[leaves_list(tree)])


def figure2a(rho, order):
    set_style()
    r = rho.loc[order, order]
    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    im = ax.imshow(r.values, cmap=DIVERGING,
                   norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1))
    for i in range(len(order)):
        for j in range(len(order)):
            v = r.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(v) > 0.6 else TEXT)
    labels = [LABELS[v] for v in order]
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(labels, rotation=40, ha="right", color=TEXT)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(labels, color=TEXT)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(order)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(order)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03,
                      ticks=[-1, -0.5, 0, 0.5, 1])
    cb.set_label("Spearman rank correlation", color=TEXT)
    cb.outline.set_visible(False)
    ax.set_title("Figure 2a. Rank correlations among the eight indicators",
                 loc="left", pad=24)
    ax.text(0, 1.02, "137 countries, latest value 2019-2024. Rows and columns "
            "ordered by clustering (1 - rho).",
            transform=ax.transAxes, fontsize=9, color=TEXT_2, va="bottom")
    save_svg(fig, "fig2a_spearman_heatmap.svg")


def figure2b(scores):
    """Small multiples: one panel per country, other five in grey behind."""
    set_style()
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharex=True,
                             sharey=True)
    x = np.arange(len(SIX))
    for ax, c in zip(axes.flat, MY_COUNTRIES):
        for other in MY_COUNTRIES:
            if other != c:
                ax.plot(x, scores.loc[other, SIX], color="#c8c8c8", lw=1,
                        zorder=1)
        y = scores.loc[c, SIX].values
        ax.plot(x, y, color=COLORS[c], lw=2.6 if c == FOCUS else 2, zorder=3)
        ax.scatter(x, y, s=34, color=COLORS[c], edgecolor="white",
                   linewidth=1.2, zorder=4)
        ax.set_title(NAMES[c] + ("  (focus)" if c == FOCUS else ""),
                     loc="left", fontsize=10.5,
                     fontweight="bold" if c == FOCUS else "normal")
        ax.set_ylim(-0.03, 1.05)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.grid(axis="y")
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[v] for v in SIX], fontsize=8.5, color=TEXT)
        ax.tick_params(axis="x", length=0)
    for ax in axes[:, 0]:
        ax.set_ylabel("Goalpost score (0-1)")
    fig.suptitle("Figure 2b. Profiles of my six countries on the six goalpost "
                 "scores", x=0.01, ha="left", fontsize=11, fontweight="bold",
                 color=TEXT, y=0.995)
    fig.text(0.01, 0.948, "Each panel: one country in colour, the other five "
             "in grey. Score 1 = best (child survival = reversed under-5 "
             "mortality).", fontsize=9, color=TEXT_2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    save_svg(fig, "fig2b_profiles_small_multiples.svg")


def main():
    cs = cross_section()
    rho = spearman_matrix(cs)
    order = cluster_order(rho)

    mean_abs = ((rho.abs().sum() - 1) / (len(rho) - 1)).sort_values()
    RESULTS_DIR.mkdir(exist_ok=True)
    rho.loc[order, order].round(4).to_csv(RESULTS_DIR / "q2_spearman_matrix.csv")

    print("Heatmap order:", order)
    print("\nMean |Spearman rho| with the other seven indicators:")
    print(mean_abs.round(3).to_string())
    print(f"\nFORM  Least correlated indicator: {mean_abs.index[0]} "
          f"({LABELS[mean_abs.index[0]]}), mean |rho| = {mean_abs.iloc[0]:.2f}")

    scores = goalpost_scores(cs)
    print("\nGoalpost scores of my countries:")
    print(scores.loc[MY_COUNTRIES].round(2).to_string())

    figure2a(rho, order)
    figure2b(scores)


if __name__ == "__main__":
    main()
