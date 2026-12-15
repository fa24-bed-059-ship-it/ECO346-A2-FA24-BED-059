"""Shared data loader and settings for ECO346 Assignment 2.

All data is read straight from the course repository (no local copies).
Every question script imports the two samples and the country settings from here,
so the samples, colours and labels are the same in every figure.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------
BASE_URL = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/"
WDI_URL = BASE_URL + "wdi_multi.csv"
COUNTRIES_URL = BASE_URL + "countries.csv"
MPD_URL = BASE_URL + "mpd2023.csv"

# ---------------------------------------------------------------------------
# My countries (FA24-BED-059, Section A). First one is the focus country.
# ---------------------------------------------------------------------------
FOCUS = "PSE"
MY_COUNTRIES = ["PSE", "MRT", "ESP", "NZL", "TUR", "PAK"]

NAMES = {
    "PSE": "West Bank and Gaza",
    "MRT": "Mauritania",
    "ESP": "Spain",
    "NZL": "New Zealand",
    "TUR": "Turkiye",
    "PAK": "Pakistan",
}

# One fixed colour per country, used in every figure.
COLORS = {
    "PSE": "#ec4647",  # red (focus country)
    "MRT": "#f2a600",  # yellow
    "ESP": "#257de0",  # blue
    "NZL": "#00b894",  # aqua
    "TUR": "#9b59d0",  # purple
    "PAK": "#008a17",  # green (common benchmark)
}

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

# ---------------------------------------------------------------------------
# Common definitions from the assignment
# ---------------------------------------------------------------------------
INDICATORS = ["gdppc_ppp", "life_exp", "u5mr", "ter_gross",
              "internet", "lfp_female", "fertility", "urban"]
CS_FIRST, CS_LAST = 2019, 2024
N_CROSS_SECTION = 137

PANEL_FIRST, PANEL_LAST = 1950, 2022
PANEL_DROP = ["RUS", "SUN", "CSK", "YUG"]
N_PANEL = 141

FIG_DIR = Path(__file__).resolve().parents[1] / "figures"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


@lru_cache(maxsize=None)
def load_wdi():
    return pd.read_csv(WDI_URL)


@lru_cache(maxsize=None)
def load_countries():
    return pd.read_csv(COUNTRIES_URL)


@lru_cache(maxsize=None)
def load_mpd():
    return pd.read_csv(MPD_URL)


def cross_section():
    """Latest value 2019-2024 for each indicator separately; keep complete rows.

    The latest year can differ between indicators for the same country.
    Returns a DataFrame indexed by iso3 with the eight indicators (137 rows).
    """
    wdi = load_wdi()
    window = wdi[(wdi["year"] >= CS_FIRST) & (wdi["year"] <= CS_LAST)]
    columns = {}
    for var in INDICATORS:
        obs = window.loc[window[var].notna(), ["iso3", "year", var]]
        latest = obs.sort_values("year").groupby("iso3").tail(1)
        columns[var] = latest.set_index("iso3")[var]
    cs = pd.DataFrame(columns).dropna().sort_index()
    assert len(cs) == N_CROSS_SECTION, f"cross-section has {len(cs)} countries"
    for c in MY_COUNTRIES:
        assert c in cs.index, f"{c} missing from cross-section"
    return cs


def panel():
    """Maddison GDP per capita 1950-2022, complete countries only (141).

    Returns a wide DataFrame: rows = years 1950..2022, columns = country codes.
    """
    mpd = load_mpd()
    p = mpd[(mpd["year"] >= PANEL_FIRST) & (mpd["year"] <= PANEL_LAST)]
    p = p[p["gdppc"].notna()]
    n_years = PANEL_LAST - PANEL_FIRST + 1
    counts = p.groupby("countrycode")["year"].nunique()
    keep = counts[counts == n_years].index.difference(PANEL_DROP)
    wide = (p[p["countrycode"].isin(keep)]
            .pivot(index="year", columns="countrycode", values="gdppc")
            .sort_index())
    assert wide.shape == (n_years, N_PANEL), f"panel shape {wide.shape}"
    for c in MY_COUNTRIES:
        assert c in wide.columns, f"{c} missing from panel"
    return wide


# ---------------------------------------------------------------------------
# Small plotting helpers shared by the question scripts
# ---------------------------------------------------------------------------
def set_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": "#b3b3b3",
        "axes.labelcolor": TEXT,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlecolor": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "svg.hashsalt": "eco346-a2",   # same SVG ids on every run
        "svg.fonttype": "path",        # text drawn as shapes, looks the same everywhere
    })


def save_svg(fig, name):
    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, format="svg", bbox_inches="tight", pad_inches=0.15,
                metadata={"Date": None})
    plt.close(fig)
    print(f"saved figures/{name}")
    return path


def spread_labels(y, min_gap, lower=None, upper=None, n_iter=500):
    """Move label positions apart so no two are closer than min_gap.

    Labels keep their order and stay as close as possible to their targets.
    """
    y = np.asarray(y, dtype=float)
    order = np.argsort(y)
    pos = y[order].copy()
    target = pos.copy()
    for _ in range(n_iter):
        moved = False
        for i in range(1, len(pos)):
            overlap = min_gap - (pos[i] - pos[i - 1])
            if overlap > 1e-9:
                pos[i - 1] -= overlap / 2
                pos[i] += overlap / 2
                moved = True
        if lower is not None and pos[0] < lower:
            pos += lower - pos[0]
            moved = True
        if upper is not None and pos[-1] > upper:
            pos -= pos[-1] - upper
            moved = True
        # pull back towards targets where there is room
        for i in range(len(pos)):
            lo = pos[i - 1] + min_gap if i > 0 else -np.inf
            hi = pos[i + 1] - min_gap if i < len(pos) - 1 else np.inf
            new = min(max(target[i], lo), hi)
            if lower is not None:
                new = max(new, lower)
            if upper is not None:
                new = min(new, upper)
            if abs(new - pos[i]) > 1e-9 and lo <= new <= hi:
                pos[i] = new
        if not moved:
            break
    out = np.empty_like(pos)
    out[order] = pos
    return out


if __name__ == "__main__":
    cs = cross_section()
    pn = panel()
    print(f"cross-section: {len(cs)} countries (expected {N_CROSS_SECTION})")
    print(f"panel: {pn.shape[1]} countries x {pn.shape[0]} years (expected {N_PANEL})")
