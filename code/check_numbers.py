"""Second, independent check of every reported number.

This script does not import data_loader or any question script. It reads the
three CSV files with the standard csv module, rebuilds the samples with plain
loops, and recomputes every number with its own code (own ranking, own
Spearman, own HP filter, own standard deviation). At the end it compares its
results with the files in results/ written by the question scripts.

Run the four question scripts first, then: python code/check_numbers.py
"""

import csv
import io
import math
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/"
RESULTS = Path(__file__).resolve().parents[1] / "results"
MINE = ["PSE", "MRT", "ESP", "NZL", "TUR", "PAK"]
FOCUS = "PSE"
VARS = ["gdppc_ppp", "life_exp", "u5mr", "ter_gross", "internet",
        "lfp_female", "fertility", "urban"]


def read_csv(name):
    with urllib.request.urlopen(URL + name) as r:
        text = r.read().decode("utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def num(s):
    return float(s) if s not in ("", None) else None


# ---------------------------------------------------------------- samples
wdi = read_csv("wdi_multi.csv")
latest = {}  # (iso3, var) -> (year, value)
for row in wdi:
    yr = int(row["year"])
    if not 2019 <= yr <= 2024:
        continue
    for v in VARS:
        x = num(row[v])
        if x is None:
            continue
        key = (row["iso3"], v)
        if key not in latest or yr > latest[key][0]:
            latest[key] = (yr, x)
codes = sorted({k[0] for k in latest})
cs = {c: {v: latest[(c, v)][1] for v in VARS}
      for c in codes if all((c, v) in latest for v in VARS)}
print(f"cross-section countries: {len(cs)}")
assert len(cs) == 137

mpd = read_csv("mpd2023.csv")
series = {}
for row in mpd:
    yr = int(row["year"])
    g = num(row["gdppc"])
    if 1950 <= yr <= 2022 and g is not None:
        series.setdefault(row["countrycode"], {})[yr] = g
pnl = {c: s for c, s in series.items()
       if len(s) == 73 and c not in ("RUS", "SUN", "CSK", "YUG")}
print(f"panel countries: {len(pnl)}")
assert len(pnl) == 141

# ---------------------------------------------------------------- Q1
posts = {"gdppc_ppp": (math.log(100), math.log(75000)), "life_exp": (20, 85),
         "u5mr": (200, 0), "ter_gross": (0, 100), "internet": (0, 100),
         "lfp_female": (0, 100)}


def score(v, x):
    lo, hi = posts[v]
    if v == "gdppc_ppp":
        x = math.log(x)
    return min(1.0, max(0.0, (x - lo) / (hi - lo)))


five = ["gdppc_ppp", "life_exp", "u5mr", "ter_gross", "internet"]
idx = {}
for c, d in cs.items():
    s = {v: score(v, d[v]) for v in posts}
    i1 = sum(s[v] for v in five) / 5
    i2 = math.prod(s[v] for v in five) ** (1 / 5)
    i3 = sum(s.values()) / 6
    idx[c] = (i1, i2, i3)


def world_rank(c, k):
    return 1 + sum(1 for o in idx if idx[o][k] > idx[c][k])


my_ranks = {c: tuple(world_rank(c, k) for k in range(3)) for c in MINE}
print("\nQ1 ranks (I1, I2, I3):")
for c in MINE:
    print(f"  {c}: {my_ranks[c]}")

# ---------------------------------------------------------------- Q2
def avg_rank(x):
    x = np.asarray(x)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


ccs = sorted(cs)
cols = {v: [math.log(cs[c][v]) if v == "gdppc_ppp" else cs[c][v] for c in ccs]
        for v in VARS}
R = np.array([avg_rank(cols[v]) for v in VARS])
rho = np.corrcoef(R)
mean_abs = {v: (np.abs(rho[i]).sum() - 1) / 7 for i, v in enumerate(VARS)}
least = min(mean_abs, key=mean_abs.get)
print(f"\nQ2 least correlated: {least} (mean |rho| = {mean_abs[least]:.4f})")

# ---------------------------------------------------------------- Q3
y = np.array([pnl[FOCUS][t] for t in range(1950, 2023)])
growth = 100 * (math.log(y[-1]) - math.log(y[0])) / 72
print(f"\nQ3 growth rate 1950-2022: {growth:.4f} -> {growth:.2f}")

ln = np.log(y)
n = len(ln)
D = np.zeros((n - 2, n))
for i in range(n - 2):
    D[i, i:i + 3] = [1, -2, 1]
hp = np.linalg.solve(np.eye(n) + 100 * D.T @ D, ln)
ma = np.full(n, np.nan)
for i in range(2, n - 2):
    ma[i] = ln[i - 2:i + 3].mean()

# ---------------------------------------------------------------- Q4
def doubling(c):
    base = pnl[c][1950]
    for t in range(1951, 2023):
        if pnl[c][t] >= 2 * base:
            return t
    return None


dbl = {c: doubling(c) for c in MINE}
print(f"\nQ4 doubling years: {dbl}")


def sd(values, ddof):
    m = sum(values) / len(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - ddof))


sd6 = {(t, k): sd([math.log(pnl[c][t]) for c in MINE], k)
       for t in range(1950, 2023) for k in (0, 1)}
sdw = {(t, k): sd([math.log(pnl[c][t]) for c in pnl], k)
       for t in range(1950, 2023) for k in (0, 1)}
for t in (1950, 2022):
    print(f"  SD my six {t}: n-1 = {sd6[(t, 1)]:.4f}, n = {sd6[(t, 0)]:.4f};"
          f"  all 141: n-1 = {sdw[(t, 1)]:.4f}, n = {sdw[(t, 0)]:.4f}")

# ---------------------------------------------------------------- compare
def load(name):
    with open(RESULTS / name) as f:
        return list(csv.DictReader(f))


ok = True


def same(label, a, b, tol=1e-4):
    global ok
    good = (a == b) if isinstance(a, int) else abs(a - b) < tol
    ok &= good
    print(f"  {'OK  ' if good else 'DIFF'} {label}: check = {a}, main = {b}")


print("\nComparison with the main scripts (results/):")
q1 = {r["iso3"]: r for r in load("q1_scores_indices_ranks.csv")}
assert len(q1) == 137
for c in MINE:
    for k, name in enumerate(["I1", "I2", "I3"]):
        same(f"{c} rank {name}", my_ranks[c][k], int(q1[c]["rank_" + name]))
all_ok = all(world_rank(c, k) == int(q1[c]["rank_" + n2])
             for c in idx for k, n2 in enumerate(["I1", "I2", "I3"]))
same("all 137 x 3 ranks identical", int(all_ok), 1)

q2 = load("q2_spearman_matrix.csv")
main_rho = {(r[""], v): float(r[v]) for r in q2 for v in VARS}
diff = max(abs(rho[i, j] - main_rho[(a, b)])
           for i, a in enumerate(VARS) for j, b in enumerate(VARS))
same("max |difference| in Spearman matrix", diff, 0.0, tol=1e-4)

q3 = {int(r["year"]): r for r in load("q3_focus_country_series.csv")}
same("growth rate", round(growth, 2),
     round(100 * (math.log(float(q3[2022]["gdppc"]))
                  - math.log(float(q3[1950]["gdppc"]))) / 72, 2))
same("max |HP trend difference|",
     max(abs(hp[i] - float(q3[1950 + i]["hp_trend"])) for i in range(n)), 0.0)
same("max |MA difference|",
     max(abs(ma[i] - float(q3[1950 + i]["ma5"])) for i in range(2, n - 2)), 0.0)
same("MA missing in 2021 and 2022", 1,
     int(q3[2021]["ma5"] == "" and q3[2022]["ma5"] == ""))

q4d = {r[""]: int(r["doubling_year"]) for r in load("q4_doubling_years.csv")}
for c in MINE:
    same(f"{c} doubling year", dbl[c], q4d[c])
q4s = {int(r["year"]): r for r in load("q4_sigma_convergence.csv")}
for t in (1950, 2022):
    same(f"SD my six {t} (n-1)", sd6[(t, 1)], float(q4s[t]["sd_my6_n_minus_1"]))
    same(f"SD my six {t} (n)", sd6[(t, 0)], float(q4s[t]["sd_my6_n"]))
    same(f"SD all 141 {t} (n-1)", sdw[(t, 1)],
         float(q4s[t]["sd_all141_n_minus_1"]))

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
