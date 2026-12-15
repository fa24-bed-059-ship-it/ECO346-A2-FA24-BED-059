"""Question 4: my countries among the world's trajectories (Figures 4a-4c)."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from data_loader import (panel, set_style, save_svg, spread_labels,
                         MY_COUNTRIES, FOCUS, NAMES, COLORS, TEXT, TEXT_2,
                         RESULTS_DIR)

T_MIN, T_MAX = -10, 25


def doubling_year(y):
    """First year after 1950 in which GDP per capita is at least 2 x 1950."""
    target = 2 * y.loc[1950]
    hit = y.loc[1951:][y.loc[1951:] >= target]
    return int(hit.index[0]) if len(hit) else None


def event_series(y, t0):
    t = y.index - t0
    keep = (t >= T_MIN) & (t <= T_MAX)
    return pd.Series(100 * y[keep].values / y.loc[t0], index=t[keep])


def sigma(wide, ddof=1):
    return np.log(wide).std(axis=1, ddof=ddof)


def label_right(ax, x_end, y_end, gap, log=False, x_text=None, fmt=None):
    """Write each country's name at the right end, spread so none overlap."""
    ys = np.log10(y_end) if log else np.asarray(y_end, dtype=float)
    pos = spread_labels(ys, gap)
    if log:
        pos = 10 ** pos
    for c, x, y, p in zip(MY_COUNTRIES, x_end, y_end, pos):
        xt = x_text if x_text is not None else x + 1.2
        ax.plot([x, xt - 0.3], [y, p], color=COLORS[c], lw=0.9)
        label = fmt(c) if fmt else NAMES[c]
        ax.text(xt, p, label, va="center", ha="left", fontsize=9.5,
                color=TEXT, fontweight="bold" if c == FOCUS else "normal")


def figure4a(wide):
    set_style()
    fig, ax = plt.subplots(figsize=(10, 6.4))
    years = wide.index
    others = [c for c in wide.columns if c not in MY_COUNTRIES]
    for c in others:
        ax.plot(years, wide[c], color="#cfcfcf", lw=0.6, zorder=1)
    for c in MY_COUNTRIES:
        focus = c == FOCUS
        ax.plot(years, wide[c], color=COLORS[c], lw=2.8 if focus else 1.9,
                zorder=4 if focus else 3)
    ax.set_yscale("log")
    ticks = [500, 1000, 2000, 5000, 10000, 20000, 50000, 100000]
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.set_xlim(1950, 2038)
    ax.set_xticks(range(1950, 2030, 10))
    ax.spines["bottom"].set_bounds(1950, 2022)
    ax.grid(axis="y")
    end = wide.loc[2022, MY_COUNTRIES].values
    label_right(ax, [2022] * 6, end, gap=0.075, log=True, x_text=2024.5)
    ax.set_ylabel("GDP per capita, 2011 int. $ (log scale)")
    ax.set_title("Figure 4a. GDP per capita of 141 countries, 1950-2022, with "
                 "my six countries in colour", loc="left", pad=22)
    ax.text(0, 1.015, "Grey lines: the other 135 countries in the Maddison "
            "panel. Focus country in bold.", transform=ax.transAxes,
            fontsize=9, color=TEXT_2, va="bottom")
    save_svg(fig, "fig4a_world_trajectories.svg")


def figure4b(wide, dyears):
    set_style()
    fig, ax = plt.subplots(figsize=(10, 6.2))
    ends_x, ends_y = [], []
    for c in MY_COUNTRIES:
        e = event_series(wide[c], dyears[c])
        focus = c == FOCUS
        ax.plot(e.index, e.values, color=COLORS[c], lw=2.8 if focus else 1.9,
                zorder=4 if focus else 3)
        ends_x.append(e.index[-1])
        ends_y.append(e.values[-1])
    ax.axhline(100, color="#9c9c9c", lw=1, ls="--", zorder=1)
    ax.axvline(0, color="#9c9c9c", lw=1, zorder=1)
    ax.text(0.4, 25, "t = 0: first year GDP per capita\nis at least 2 x its "
            "1950 value", fontsize=9, color=TEXT_2, va="bottom")

    # labels: spread in y, each starts after the line's own last point
    pos = spread_labels(ends_y, 13)
    for c, x, y, p in zip(MY_COUNTRIES, ends_x, ends_y, pos):
        ax.plot([x, x + 0.7], [y, p], color=COLORS[c], lw=0.9)
        note = f" (to {1950 + 72})" if x < T_MAX else ""
        ax.text(x + 0.9, p, f"{NAMES[c]}, doubled {dyears[c]}{note}",
                va="center", ha="left", fontsize=9.5, color=TEXT,
                fontweight="bold" if c == FOCUS else "normal")
    ax.set_xlim(T_MIN - 0.5, T_MAX + 15)
    ax.set_xticks(range(T_MIN, T_MAX + 1, 5))
    ax.spines["bottom"].set_bounds(T_MIN, T_MAX)
    ax.set_ylim(0, max(ends_y) * 1.12)
    ax.grid(axis="y")
    ax.set_xlabel("Years from the doubling year (t)")
    ax.set_ylabel("GDP per capita index (t = 0 = 100)")
    ax.set_title("Figure 4b. Event time: growth around each country's "
                 "doubling year", loc="left", pad=22)
    ax.text(0, 1.015, "t = -10 to t = +25, or to the last available year "
            "(2022).", transform=ax.transAxes, fontsize=9, color=TEXT_2,
            va="bottom")
    save_svg(fig, "fig4b_event_time.svg")


def figure4c(sd_mine, sd_world):
    set_style()
    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.plot(sd_world.index, sd_world, color="#7a7a7a", lw=2.2)
    ax.plot(sd_mine.index, sd_mine, color=TEXT, lw=2.6)
    for s, name in [(sd_world, "All 141 countries"),
                    (sd_mine, "My six countries")]:
        ax.text(2023.2, s.loc[2022], f"{name}\n{s.loc[2022]:.2f} in 2022",
                va="center", fontsize=9.5, color=TEXT)
    for s in (sd_world, sd_mine):
        ax.scatter([1950, 2022], [s.loc[1950], s.loc[2022]], s=26,
                   color="#7a7a7a" if s is sd_world else TEXT,
                   zorder=4)
    ax.annotate(f"{sd_mine.loc[1950]:.2f}", (1950, sd_mine.loc[1950]),
                xytext=(6, 6), textcoords="offset points", fontsize=9,
                color=TEXT)
    ax.annotate(f"{sd_world.loc[1950]:.2f}", (1950, sd_world.loc[1950]),
                xytext=(6, -14), textcoords="offset points", fontsize=9,
                color=TEXT)
    lo = min(sd_mine.min(), sd_world.min())
    hi = max(sd_mine.max(), sd_world.max())
    ax.set_ylim(lo - 0.1, hi + 0.1)
    ax.set_xlim(1948, 2036)
    ax.set_xticks(range(1950, 2030, 10))
    ax.spines["bottom"].set_bounds(1950, 2022)
    ax.grid(axis="y")
    ax.set_ylabel("Standard deviation of ln GDP per capita")
    ax.set_title("Figure 4c. Sigma convergence: spread of log GDP per capita, "
                 "1950-2022", loc="left", pad=22)
    ax.text(0, 1.015, "Sample standard deviation (n - 1) across countries in "
            "each year. Falling line = convergence, rising line = divergence.",
            transform=ax.transAxes, fontsize=9, color=TEXT_2, va="bottom")
    save_svg(fig, "fig4c_sigma_convergence.svg")


def main():
    wide = panel()
    dyears = {c: doubling_year(wide[c]) for c in MY_COUNTRIES}
    sd_mine = sigma(wide[MY_COUNTRIES])
    sd_world = sigma(wide)
    sd_mine_n = sigma(wide[MY_COUNTRIES], ddof=0)
    sd_world_n = sigma(wide, ddof=0)

    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame({"sd_my6_n_minus_1": sd_mine, "sd_my6_n": sd_mine_n,
                  "sd_all141_n_minus_1": sd_world,
                  "sd_all141_n": sd_world_n}).round(6).to_csv(
        RESULTS_DIR / "q4_sigma_convergence.csv")
    pd.Series(dyears, name="doubling_year").to_csv(
        RESULTS_DIR / "q4_doubling_years.csv")

    print("Doubling years (first year >= 2 x 1950 value):")
    for c in MY_COUNTRIES:
        y = wide[c]
        print(f"  {NAMES[c]:<20} 1950 = {y.loc[1950]:>8,.0f}   "
              f"doubled in {dyears[c]} ({y.loc[dyears[c]]:,.0f})")
    print("\nSD of ln GDP per capita        1950    2022")
    print(f"  my six, n-1 (sample)      {sd_mine.loc[1950]:.4f}  "
          f"{sd_mine.loc[2022]:.4f}")
    print(f"  my six, n                 {sd_mine_n.loc[1950]:.4f}  "
          f"{sd_mine_n.loc[2022]:.4f}")
    print(f"  all 141, n-1              {sd_world.loc[1950]:.4f}  "
          f"{sd_world.loc[2022]:.4f}")
    print(f"  all 141, n                {sd_world_n.loc[1950]:.4f}  "
          f"{sd_world_n.loc[2022]:.4f}")
    print(f"  my six: lowest {sd_mine.min():.3f} in {sd_mine.idxmin()}, "
          f"highest {sd_mine.max():.3f} in {sd_mine.idxmax()}")
    print(f"\nFORM  Doubling year of {NAMES[FOCUS]}: {dyears[FOCUS]}")
    print(f"FORM  SD of ln GDP pc, my six countries: 1950 = "
          f"{sd_mine.loc[1950]:.2f}, 2022 = {sd_mine.loc[2022]:.2f}")

    figure4a(wide)
    figure4b(wide, dyears)
    figure4c(sd_mine, sd_world)


if __name__ == "__main__":
    main()
