"""Question 1: ranking the world three ways (Figure 1)."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

from data_loader import (cross_section, set_style, save_svg, spread_labels,
                         MY_COUNTRIES, FOCUS, NAMES, COLORS, TEXT, TEXT_2,
                         RESULTS_DIR)

# Fixed goalposts: (min, max). u5mr is reversed (200 -> 0), GDP is in logs.
GOALPOSTS = {
    "gdppc_ppp": (np.log(100), np.log(75000)),
    "life_exp": (20, 85),
    "u5mr": (200, 0),
    "ter_gross": (0, 100),
    "internet": (0, 100),
    "lfp_female": (0, 100),
}
FIVE = ["gdppc_ppp", "life_exp", "u5mr", "ter_gross", "internet"]
SIX = FIVE + ["lfp_female"]


def goalpost_scores(cs):
    scores = {}
    for var, (lo, hi) in GOALPOSTS.items():
        x = np.log(cs[var]) if var == "gdppc_ppp" else cs[var]
        scores[var] = ((x - lo) / (hi - lo)).clip(0, 1)
    return pd.DataFrame(scores)


def build_indices(scores):
    idx = pd.DataFrame({
        "I1": scores[FIVE].mean(axis=1),
        "I2": np.exp(np.log(scores[FIVE]).mean(axis=1)),  # geometric mean
        "I3": scores[SIX].mean(axis=1),
    })
    ranks = idx.rank(ascending=False, method="min").astype(int)
    return idx, ranks


def figure1(ranks):
    set_style()
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    xs = [0, 1, 2]
    gap = 6.5  # minimum distance between labels, in rank units

    for c in MY_COUNTRIES:
        r = ranks.loc[c, ["I1", "I2", "I3"]].values
        focus = c == FOCUS
        ax.plot(xs, r, color=COLORS[c], lw=3.2 if focus else 1.8,
                zorder=4 if focus else 3, solid_capstyle="round")
        ax.scatter(xs, r, s=70 if focus else 42, color=COLORS[c],
                   edgecolor="white", linewidth=1.5, zorder=5)

    # left labels (I1), middle numbers (I2), right labels (I3)
    for col, x in zip(["I1", "I2", "I3"], xs):
        y_lab = spread_labels(ranks.loc[MY_COUNTRIES, col].values, gap,
                              lower=1, upper=137)
        for c, y in zip(MY_COUNTRIES, y_lab):
            r = ranks.loc[c, col]
            weight = "bold" if c == FOCUS else "normal"
            if col == "I1":
                ax.text(x - 0.07, y, f"{NAMES[c]}  {r}", ha="right",
                        va="center", fontsize=9.5, color=TEXT, fontweight=weight)
            elif col == "I3":
                ax.text(x + 0.07, y, f"{r}  {NAMES[c]}", ha="left",
                        va="center", fontsize=9.5, color=TEXT, fontweight=weight)
            else:
                ax.text(x + 0.07, y, f"{r}", ha="left", va="center",
                        fontsize=9, color=TEXT, fontweight=weight, zorder=6,
                        path_effects=[pe.withStroke(linewidth=3,
                                                    foreground="white")])

    ax.set_ylim(140, -3)  # rank 1 at the top
    ax.set_yticks([1, 20, 40, 60, 80, 100, 120, 137])
    ax.set_ylabel("World rank among 137 countries (1 = highest)")
    ax.set_xlim(-1.35, 3.25)
    ax.set_xticks(xs)
    ax.set_xticklabels(["I1\narithmetic mean\nof 5 scores",
                        "I2\ngeometric mean\nof 5 scores",
                        "I3\narithmetic mean of 6\n(I1 + women's LFP)"],
                       fontsize=9.5, color=TEXT)
    ax.tick_params(axis="x", length=0, pad=8)
    for x in xs:
        ax.axvline(x, color="#d9d9d9", lw=1, zorder=1)
    ax.spines["bottom"].set_visible(False)
    ax.grid(axis="y", zorder=0)
    ax.set_title("Figure 1. World ranks of my six countries under three indices",
                 loc="left", pad=22)
    ax.text(0, 1.015, "Focus country in bold. Rank 1 = highest index value, "
            "137 countries, latest data 2019-2024.",
            transform=ax.transAxes, fontsize=9, color=TEXT_2, va="bottom")
    save_svg(fig, "fig1_ranks_slopegraph.svg")


def main():
    cs = cross_section()
    scores = goalpost_scores(cs)
    idx, ranks = build_indices(scores)

    RESULTS_DIR.mkdir(exist_ok=True)
    out = pd.concat([scores.add_prefix("score_"), idx,
                     ranks.add_prefix("rank_")], axis=1)
    out.round(6).to_csv(RESULTS_DIR / "q1_scores_indices_ranks.csv")

    print("\nScores, indices and ranks for my countries:")
    print(out.loc[MY_COUNTRIES].round(3).to_string())

    shift_formula = (ranks["I2"] - ranks["I1"]).abs()
    shift_inds = (ranks["I3"] - ranks["I1"]).abs()
    print("\nMean absolute rank change, my six countries: "
          f"I1->I2 = {shift_formula[MY_COUNTRIES].mean():.2f}, "
          f"I1->I3 = {shift_inds[MY_COUNTRIES].mean():.2f}")
    print("Mean absolute rank change, all 137 countries: "
          f"I1->I2 = {shift_formula.mean():.2f}, "
          f"I1->I3 = {shift_inds.mean():.2f}")

    r = ranks.loc[FOCUS]
    print(f"\nFORM  Focus country {NAMES[FOCUS]} world ranks: "
          f"I1 = {r['I1']}, I2 = {r['I2']}, I3 = {r['I3']}")

    figure1(ranks)


if __name__ == "__main__":
    main()
