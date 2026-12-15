"""Question 3: one country, four views (Figure 3). Focus country only."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from statsmodels.tsa.filters.hp_filter import hpfilter

from data_loader import (panel, set_style, save_svg, FOCUS, NAMES, COLORS,
                         TEXT, TEXT_2, RESULTS_DIR)

BASE_YEAR = 1950
HP_LAMBDA = 100
MA_WINDOW = 5


def series():
    y = panel()[FOCUS]
    ln_y = np.log(y)
    ma = ln_y.rolling(MA_WINDOW, center=True).mean()  # centred 5-year MA
    cycle, trend = hpfilter(ln_y, lamb=HP_LAMBDA)
    index = 100 * y / y.loc[BASE_YEAR]
    return pd.DataFrame({"gdppc": y, "ln_gdppc": ln_y, "ma5": ma,
                         "hp_trend": trend, "index": index})


def figure3(d):
    set_style()
    col = COLORS[FOCUS]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    years = d.index
    thousands = FuncFormatter(lambda v, _: f"{v:,.0f}")

    ax = axes[0, 0]
    ax.plot(years, d["gdppc"], color=col, lw=2)
    ax.set_ylim(0, d["gdppc"].max() * 1.1)
    ax.yaxis.set_major_formatter(thousands)
    ax.set_ylabel("GDP per capita (2011 int. $)")
    ax.set_title("(a) Level, linear axis", loc="left")

    ax = axes[0, 1]
    ax.plot(years, d["gdppc"], color=col, lw=2)
    ax.set_yscale("log")
    ax.set_yticks([1500, 2000, 3000, 4000, 5000, 6000])
    ax.yaxis.set_major_formatter(thousands)
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.set_ylabel("GDP per capita (log scale)")
    ax.set_title("(b) Level, log axis", loc="left")

    ax = axes[1, 0]
    ax.axhline(100, color="#9c9c9c", lw=1, ls="--")
    ax.plot(years, d["index"], color=col, lw=2)
    ax.scatter([BASE_YEAR], [100], color=col, s=30, zorder=3)
    ax.annotate(f"{BASE_YEAR} = 100", (BASE_YEAR, 100), xytext=(8, -14),
                textcoords="offset points", fontsize=9, color=TEXT)
    ax.set_ylim(0, d["index"].max() * 1.1)
    ax.set_ylabel(f"Index ({BASE_YEAR} = 100)")
    ax.set_title(f"(c) Index, base year {BASE_YEAR}", loc="left")

    ax = axes[1, 1]
    last_ma = d["ma5"].last_valid_index()
    ax.plot(years, d["ln_gdppc"], color="#b3b3b3", lw=1.4,
            label="Actual ln GDP per capita")
    ax.plot(years, d["ma5"], color=col, lw=2.2,
            label=f"Centred 5-year moving average (last value {last_ma})")
    ax.plot(years, d["hp_trend"], color=TEXT, lw=1.6, ls="--",
            label=f"HP trend, \u03bb = {HP_LAMBDA} (runs to 2022)")
    ax.legend(loc="lower right", frameon=False, fontsize=9,
              handlelength=2.4, labelcolor=TEXT)
    ax.set_ylabel("ln GDP per capita")
    ax.set_title("(d) Log level with moving average and HP trend",
                 loc="left")

    for ax in axes.flat:
        ax.set_xlim(1948, 2024)
        ax.grid(axis="y")
    fig.suptitle(f"Figure 3. {NAMES[FOCUS]}: GDP per capita 1950-2022, four "
                 "views", x=0.01, ha="left", fontsize=11, fontweight="bold",
                 color=TEXT, y=1.0)
    fig.text(0.01, 0.966, "Source: Maddison Project Database 2023 "
             "(mpd2023.csv).", fontsize=9, color=TEXT_2, ha="left", va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=2.2, w_pad=2.5)
    save_svg(fig, "fig3_focus_four_views.svg")


def main():
    d = series()
    RESULTS_DIR.mkdir(exist_ok=True)
    d.round(6).to_csv(RESULTS_DIR / "q3_focus_country_series.csv")

    y = d["gdppc"]
    growth = 100 * (np.log(y.loc[2022]) - np.log(y.loc[1950])) / 72
    print(f"{NAMES[FOCUS]}: GDP per capita 1950 = {y.loc[1950]:,.0f}, "
          f"2022 = {y.loc[2022]:,.0f}")
    print(f"Peak: {y.idxmax()} ({y.max():,.0f}); index in 2022 = "
          f"{d.loc[2022, 'index']:.1f}")
    print("\nLast years: actual log, centred MA, HP trend")
    print(d.loc[2016:2022, ["ln_gdppc", "ma5", "hp_trend"]].round(3).to_string())
    print(f"\nFORM  Base year: {BASE_YEAR}")
    print(f"FORM  Average annual growth rate 1950-2022: {growth:.2f}% "
          f"(unrounded {growth:.4f})")
    figure3(d)


if __name__ == "__main__":
    main()
