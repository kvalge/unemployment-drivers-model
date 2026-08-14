# Unemployment Drivers Model

A data science project analyzing unemployment rate data from Statistics
Estonia to identify which demographic factors (settlement type, ethnicity/
citizenship, sex, age group, marital status) are most associated with
higher unemployment.

**Pipeline (download → model):** [PIPELINE.md](PIPELINE.md)

**Latest model output:** [results/model_results.txt](results/model_results.txt)
(scheme ranking CSV: [results/scheme_ranking.csv](results/scheme_ranking.csv))

**Model comparison:** [results/model_comparison.txt](results/model_comparison.txt)
(metrics CSV: [results/model_comparison.csv](results/model_comparison.csv))

**Descriptive analysis:** [results/descriptive_analysis.txt](results/descriptive_analysis.txt)
(unemployment by age, sex, ethnicity, marital status, locality, region, year)

**Descriptive charts:** [results/descriptive_charts.png](results/descriptive_charts.png)
(mean / median / IQR for age, sex, ethnicity, marital status, locality, region, year)

## Data source

Statistics Estonia table **TT332** — unemployment rate by population
group, sex, and age group, fetched via the Statistics Estonia API
(`https://andmed.stat.ee/api/v1/et/stat/TT332`) in JSON-stat2 format.
Data covers 1997–2025, though not all population group breakdowns were
reported for the full range (see Data quality below).

## Project structure

```
unemployment-drivers-model/
├── README.md
├── PIPELINE.md                        # download → filter → model explained
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/
│   │   └── raw_data.json              # raw API response (JSON-stat2)
│   └── processed/
│       ├── unemployment_data.csv      # tidy table (group / sex / age_group / year)
│       └── unemployment_data_filtered.csv  # reliable subset after filtering
├── results/
│   ├── descriptive_analysis.txt       # unemployment by age/sex/group/year
│   ├── descriptive_charts.png         # all descriptive charts in one figure
│   ├── model_comparison.txt           # sequential OLS model comparison report
│   ├── model_comparison.csv           # M1-M6 fit metrics table
│   ├── model_results.txt              # full OLS/ANOVA report (same as console)
│   └── scheme_ranking.csv             # scheme comparison metrics table
└── src/
    ├── __init__.py
    ├── config.py                      # API settings and file paths
    ├── data/
    │   ├── __init__.py
    │   ├── loader.py                  # fetch raw data from the API
    │   ├── inspect_data.py            # overview: dimensions, labels, missingness
    │   ├── processing.py              # flatten JSON-stat2 cube → tidy long table
    │   └── filtering.py               # filter tidy table to a reliable modeling subset
    └── analysis/
        ├── __init__.py
        ├── descriptive.py             # descriptive unemployment breakdowns
        ├── descriptive_charts.py      # charts for descriptive breakdowns
        ├── missingness.py             # missing-rate crosstabs by group × age × year
        ├── model.py                   # OLS/ANOVA per group scheme + fit metrics
        └── model_comparison.py        # sequential M1-M6 model comparison
```


## Pipeline

Run in order:

```bash
python -m src.data.loader          # fetch raw data from the API
python -m src.data.inspect_data    # print overview + missing-value breakdown
python -m src.data.processing      # flatten to data/processed/unemployment_data.csv
python -m src.analysis.missingness # inspect missingness patterns by group/age/year
python -m src.data.filtering       # filter to data/processed/unemployment_data_filtered.csv
python -m src.analysis.descriptive # unemployment by age/sex/ethnicity/.../year
python -m src.analysis.descriptive_charts  # one PNG with all descriptive charts
python -m src.analysis.model       # OLS per scheme; rank group/sex/age/year impact
python -m src.analysis.model_comparison  # sequential M1-M6; which block improves fit
```

## Data quality: missing values

The raw dataset is **56% missing** overall, for two distinct reasons:

1. **Reporting changes** — several breakdowns (Estonian citizenship,
   settlement type) were not reported before **2018**; these years show
   100% missing for those groups, then 0% from 2018 onward. This isn't a
   data quality problem, just a shorter usable time range.
2. **Suppression of small groups** — categories with few observations
   (e.g. Russian citizenship, undetermined citizenship) are missing
   60–100% of the time even after 2018, since Statistics Estonia
   suppresses estimates from small samples.

`src/data/filtering.py` handles both: it restricts to 2018+, drops
groups still >40% missing within that range, and drops any remaining
individually-missing rows — logging the row count and composition at
each step. The final filtered dataset keeps **~18%** of the original
cells, spanning 2018–2025 across 10 population-group categories.

## Requirements

```bash
pip install -r requirements.txt
```
