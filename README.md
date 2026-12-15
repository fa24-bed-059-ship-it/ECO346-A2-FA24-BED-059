# ECO346 Assignment 2: Data Visualization Techniques for Economists

**Muhammad Shakir** · FA24-BED-059 · Section A · BS Economics with Data Science, COMSATS University Islamabad, Lahore Campus
Course instructor: Dr. Rafi Amir-ud-Din · Fall 2026 · Language: **Python**

## My countries

| | Code | Country |
|---|---|---|
| Focus country | PSE | West Bank and Gaza |
| Country 2 | MRT | Mauritania |
| Country 3 | ESP | Spain |
| Country 4 | NZL | New Zealand |
| Country 5 | TUR | Turkiye |
| Benchmark | PAK | Pakistan |

Every figure uses the same colour for each country, and the focus country is drawn thicker with a bold label.

## Data

The code reads the data directly from the course repository every time it runs (no local copies):

- `https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/wdi_multi.csv`
- `https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/countries.csv`
- `https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/mpd2023.csv`

**Cross-section (Questions 1–2).** For each country and each of the eight indicators (gdppc_ppp, life_exp, u5mr, ter_gross, internet, lfp_female, fertility, urban), I take the latest non-missing value between 2019 and 2024. This is done separately for each indicator, so the latest year can differ between indicators. Countries with all eight values are kept: **137 countries**.

**Panel (Questions 3–4).** From Maddison 2023, years 1950–2022, countries with a gdppc value in all 73 years, minus RUS, SUN, CSK and YUG: **141 countries**.

`code/data_loader.py` checks both counts with `assert`, so the scripts stop if a sample is wrong.

## How to run

You need Python 3.10 or newer and an internet connection.

```bash
pip install -r requirements.txt
python code/q1_ranking.py
python code/q2_correlations.py
python code/q3_focus_country.py
python code/q4_trajectories.py
python code/check_numbers.py
```

Run the commands from the main folder of the repository. Each question script prints its numbers and saves its figures as SVG in `figures/` and its tables in `results/`. `check_numbers.py` is a second, separate check: it does not use `data_loader.py`, reads the CSV files with Python's `csv` module, recomputes every reported number with its own code (own ranking, Spearman, HP filter and standard deviation) and compares them with the files in `results/`.

## Repository layout

```
code/
  data_loader.py        shared: data URLs, the two samples, country colours, plot helpers
  q1_ranking.py         Question 1, Figure 1
  q2_correlations.py    Question 2, Figures 2a and 2b
  q3_focus_country.py   Question 3, Figure 3
  q4_trajectories.py    Question 4, Figures 4a, 4b and 4c
  check_numbers.py      independent re-check of all reported numbers
figures/                all figures (SVG)
results/                tables written by the scripts (CSV)
```

## Numbers reported in the Google Form

| Question | Item | Value |
|---|---|---|
| Q1 | World rank of West Bank and Gaza under I1 / I2 / I3 | **98 / 94 / 110** (out of 137) |
| Q2 | Least correlated indicator | **Women's labour force participation (lfp_female)**, mean absolute Spearman correlation with the other seven = 0.04 |
| Q3 | Base year | **1950** |
| Q3 | Average annual growth rate of GDP per capita, 1950–2022 | **1.56%** (100 × (ln 4,775 − ln 1,549) / 72 = 1.5636) |
| Q4 | Doubling year of West Bank and Gaza | **1971** (1950: 1,549; 1971: 3,338) |
| Q4 | SD of ln GDP per capita across my six countries, 1950 | **1.06** (sample SD, n − 1). With n: 0.96 |
| Q4 | SD of ln GDP per capita across my six countries, 2022 | **1.09** (sample SD, n − 1). With n: 1.00 |

For comparison, the same SD for all 141 countries is 0.94 in 1950 and 1.27 in 2022 (n − 1).

---

## Question 1. Ranking the world three ways

Each indicator is turned into a 0–1 score with the fixed goalposts, score = (x − min) / (max − min), cut at 0 and 1. GDP per capita is scored in logs (ln 100 to ln 75,000) and under-5 mortality is reversed (200 → 0). I1 is the arithmetic mean of the first five scores, I2 their geometric mean, and I3 the arithmetic mean of all six (adding women's labour force participation). Rank 1 = highest value. None of my countries is tied with another country.

![Figure 1](figures/fig1_ranks_slopegraph.svg)

| Country | I1 | I2 | I3 |
|---|---|---|---|
| **West Bank and Gaza** | **98** | **94** | **110** |
| Mauritania | 117 | 125 | 129 |
| Spain | 6 | 6 | 11 |
| New Zealand | 28 | 27 | 16 |
| Turkiye | 22 | 22 | 38 |
| Pakistan | 116 | 117 | 128 |

Average absolute rank change for my six countries: I1 → I2 = 2.3 places, I1 → I3 = 11.5 places. For all 137 countries: 2.5 and 4.4 places.

**Answer.** Changing the indicators moved my countries much more than changing the formula: 11.5 places on average from I1 to I3, but only 2.3 from I1 to I2. The five indicators in I1 are strongly correlated (Spearman 0.72 to 0.88), so a country weak on one is usually weak on all, and the geometric mean keeps almost the same order. It only punishes uneven profiles, like Mauritania (tertiary score 0.06), which fell from 117 to 125. Women's labour force participation is almost uncorrelated with the rest, so adding it reshuffles the table: West Bank and Gaza fell from 98 to 110 and Turkiye from 22 to 38. Caveat: one league table does not prove that one country is more developed than another, since another reasonable index can flip the order.

## Question 2. How the indicators move together

Figure 2a uses Spearman rank correlations among the eight indicators for the 137 countries, with GDP per capita in logs. The rows and columns are reordered by hierarchical clustering (average linkage, distance = 1 − rho), so indicators that move together sit next to each other. The colour scale is diverging (blue negative, grey zero, red positive) and centred on 0.

![Figure 2a](figures/fig2a_spearman_heatmap.svg)

Figure 2b shows the six goalpost scores from Question 1 as small multiples, one panel per country, with the other five countries in grey behind.

![Figure 2b](figures/fig2b_profiles_small_multiples.svg)

Mean absolute Spearman correlation of each indicator with the other seven: women's LFP 0.04, urban 0.56, fertility 0.63, tertiary 0.64, internet 0.66, life expectancy 0.69, under-5 mortality 0.69, log GDP per capita 0.70.

**Answer.** (i) Women's labour force participation is the least correlated indicator: its average absolute Spearman correlation with the other seven is 0.04, against 0.56 to 0.70 for the rest. It measures something separate from general development, so an index that includes it gains new information but becomes less coherent, and ranks swing on it, as in Question 1. (ii) West Bank and Gaza breaks the pattern. Internet use and log GDP move together (0.86), yet its internet score (0.87) equals Turkiye's with about one-ninth of Turkiye's GDP per capita. Its women's participation score (0.19) is the lowest of my six. (iii) I chose small multiples because each country's shape is easy to read against the others in grey, but comparing exact values across countries is harder.

## Question 3. One country, four views (West Bank and Gaza)

Panel (a) shows the level on a linear axis, (b) the level on a log axis, (c) an index with 1950 = 100, and (d) ln GDP per capita with a centred 5-year moving average and an HP trend (λ = 100). The centred moving average needs two years on each side, so it has no values for 1950–51 and 2021–22.

![Figure 3](figures/fig3_focus_four_views.svg)

GDP per capita was 1,549 in 1950, peaked at 6,205 in 1999, fell 38% to 3,842 in 2002 and was 4,775 in 2022 (index 308).

**Answer.** (i) Panel (b), the log axis, gives the truer picture, because the same slope means the same growth rate. On the linear axis the 1950s and 1960s look like slow growth, but on the log axis they are the steepest part, about 4% a year up to 1966. (ii) I chose 1950 because it is the first year, so the index shows how many times bigger GDP per capita is than at the start: 308 in 2022, about three times. Another base year only rescales the line, but the message changes. With 1999, the peak, as the base, 2022 would be 77, so a reader would see a loss, not growth. (iii) The centred moving average needs two years on each side, so it stops in 2020 and misses 2021-22. The HP trend runs to 2022, but with no future data it bends toward the last points and follows the 2020 drop down.

## Question 4. My countries among the world's trajectories

Figure 4a shows all 141 countries as grey lines on a log axis, with my six countries in colour and labelled at the right-hand end.

![Figure 4a](figures/fig4a_world_trajectories.svg)

Figure 4b uses event time. The doubling year is the first year after 1950 in which GDP per capita is at least twice its 1950 value. That year is t = 0 and GDP per capita is shown as an index (t = 0 = 100) from t = −10 to t = +25, or to 2022 if that comes first (New Zealand stops at t = +21). Mauritania's 1965 value (1,358) is exactly twice its 1950 value (679), so 1965 counts as its doubling year.

| Country | 1950 | Doubling year | Index at t = +25 |
|---|---|---|---|
| **West Bank and Gaza** | 1,549 | **1971** | 159 |
| Mauritania | 679 | 1965 | 111 |
| Spain | 3,459 | 1964 | 265 |
| New Zealand | 13,479 | 2001 | 141 (t = +21, 2022) |
| Turkiye | 2,079 | 1969 | 218 |
| Pakistan | 1,025 | 1983 | 203 |

![Figure 4b](figures/fig4b_event_time.svg)

Figure 4c shows the standard deviation of ln GDP per capita across my six countries and across all 141 countries in every year (sample SD, n − 1).

![Figure 4c](figures/fig4c_sigma_convergence.svg)

| SD of ln GDP per capita | 1950 | 2022 |
|---|---|---|
| My six countries, n − 1 | **1.06** | **1.09** |
| My six countries, n | 0.96 | 1.00 |
| All 141 countries, n − 1 | 0.94 | 1.27 |

**Answer.** (i) My six countries diverged slightly. The standard deviation of log GDP per capita rose from 1.06 in 1950 to 1.09 in 2022, after falling to 0.99 in 1970 and peaking at 1.15 in 2002, when West Bank and Gaza's income collapsed. The world diverged much more, from 0.94 to 1.27, so compared with all 141 countries my group stayed fairly stable. (ii) Figure 4b lines each country up at the same stage, its doubling year, so we can compare growth after take-off. Twenty-five years after doubling, Spain was at 265 and Turkiye at 218, but Mauritania was only at 111. In Figure 4a these countries doubled in different years, from 1964 to 2001, and this is hidden among the grey lines. (iii) With six countries one country can drive the result. Without New Zealand, the 1950 spread would be 0.63, not 1.06, and the group would clearly diverge.
