# Data processing pipeline

End-to-end path from Statistics Estonia download to modeling outputs.
For setup and run commands, see the [README](README.md).

## Overview

The project turns table **TT332** (JSON-stat2 cube) into a tidy, filtered
table of unemployment rates, then runs descriptive and regression analysis
**separately per demographic scheme** (ethnicity, marital status, settlement
locality/region) because those schemes overlap in the population and cannot
sit side by side as independent features on the same people.

```mermaid
flowchart TD
    A["Statistics Estonia API<br/>TT332 JSON-stat2"] --> B["loader.py<br/>Download"]
    B --> C["data/raw/raw_data.json"]
    C --> D["inspect_data.py<br/>Structure + missing overview"]
    C --> E["processing.py<br/>Flatten cube → tidy table"]
    E --> F["data/processed/<br/>unemployment_data.csv"]
    F --> G["missingness.py<br/>Missing patterns by group/age/year"]
    F --> H["filtering.py<br/>Reliable modeling subset"]
    G -.->|"informs thresholds"| H
    H --> I["data/processed/<br/>unemployment_data_filtered.csv"]
    I --> J["descriptive.py<br/>+ descriptive_charts.py"]
    I --> K["model.py<br/>OLS / ANOVA per scheme"]
    I --> L["model_comparison.py<br/>Sequential M1–M6"]
    J --> M["results/<br/>descriptive_analysis.txt<br/>descriptive_charts.png"]
    K --> N["results/<br/>model_results.txt<br/>scheme_ranking.csv"]
    L --> O["results/<br/>model_comparison.txt<br/>model_comparison.csv"]
```

## Stage 1 — Download

| | |
|---|---|
| **Module** | `src/data/loader.py` |
| **Config** | `src/config.py` (`API_URL`, `QUERY`) |
| **Output** | `data/raw/raw_data.json` |

POSTs a fixed query to the Statistics Estonia API and saves the raw
JSON-stat2 response. The cube dimensions are indicator (constant
`UNEMP_RATE`), population group, sex, age group, and year.

```bash
python -m src.data.loader
```

## Stage 2 — Inspect raw structure

| | |
|---|---|
| **Module** | `src/data/inspect_data.py` |
| **Input** | `data/raw/raw_data.json` |
| **Output** | Console overview (no file) |

Prints dimension labels, cell counts, and where missing/`status` codes
concentrate. Used to understand reporting gaps before transforming.

```bash
python -m src.data.inspect_data
```

## Stage 3 — Flatten to a tidy table

| | |
|---|---|
| **Module** | `src/data/processing.py` |
| **Input** | `data/raw/raw_data.json` |
| **Output** | `data/processed/unemployment_data.csv` |

JSON-stat2 stores values as one flat array over the Cartesian product of
dimension categories (last dimension varies fastest). Processing:

1. Walks that product in the same order as the API `value` array.
2. Writes one row per `(group, sex, age_group, year)`.
3. Attaches human-readable labels and a `status` flag for suppressed cells.
4. Adds `group_scheme` so mixed population-group codes are labeled as
   `ethnicity`, `marital_status`, `settlement_locality`,
   `settlement_region`, or `citizenship`.

```bash
python -m src.data.processing
```

## Stage 4 — Missingness analysis

| | |
|---|---|
| **Module** | `src/analysis/missingness.py` |
| **Input** | `data/processed/unemployment_data.csv` |
| **Output** | Console crosstabs |

Shows missing rates by group × age × year. Two patterns drive filtering:

1. **Reporting start ~2018** — some schemes are 100% missing before then.
2. **Suppression** — small groups stay sparse even after 2018.

```bash
python -m src.analysis.missingness
```

## Stage 5 — Filter to a modeling subset

| | |
|---|---|
| **Module** | `src/data/filtering.py` |
| **Input** | `data/processed/unemployment_data.csv` |
| **Output** | `data/processed/unemployment_data_filtered.csv` |

Applied in order:

```mermaid
flowchart LR
    P["Processed tidy table"] --> Y["Keep year ≥ 2018"]
    Y --> A["Keep age bands<br/>Y15-24 / Y25-54 / Y55-64"]
    A --> G["Drop groups still<br/>>40% missing"]
    G --> R["Drop remaining<br/>missing rows"]
    R --> F["Filtered CSV"]
```

- **Year ≥ 2018** — avoid fake “missingness” from categories not yet reported.
- **One age scheme** — drop overlapping bands (`Y25-49`, `Y50-74`) so ages
  are not double-counted.
- **Sparse groups** — drop population groups still mostly suppressed.
- **Row cleanup** — drop leftover null cells; drop the `status` column.

```bash
python -m src.data.filtering
```

## Stage 6 — Analysis and modeling

All analysis modules read `unemployment_data_filtered.csv`.

```mermaid
flowchart TD
    F["Filtered CSV"] --> D["Descriptive<br/>means / median / Q1 / Q3"]
    F --> C["Charts<br/>one multi-panel PNG"]
    F --> M["Per-scheme OLS<br/>group + sex + age + year FE"]
    F --> MC["Model comparison<br/>M1→M6 on ethnicity + marital sample"]
    D --> RD["descriptive_analysis.txt"]
    C --> RC["descriptive_charts.png"]
    M --> RM["model_results.txt<br/>scheme_ranking.csv"]
    MC --> RMC["model_comparison.txt<br/>model_comparison.csv"]
```

### Descriptive analysis

- **`descriptive.py`** — unemployment by age, sex, ethnicity, marital status,
  locality, region, year (with median / Q1 / Q3).
- **`descriptive_charts.py`** — same cuts plotted in one vertical PNG.

### Per-scheme models (`model.py`)

Fits, for each `group_scheme` with ≥2 levels:

`unemployment_rate ~ C(group_label) + C(sex) + C(age_group) + C(year)`

Schemes are fit **separately** (overlapping population cuts). Year enters as
fixed effects. Reports partial η² for group / sex / age / year and ranks
schemes by how much the group factor matters.

### Sequential model comparison (`model_comparison.py`)

On a stacked ethnicity + marital_status sample:

| Model | Formula focus |
|-------|----------------|
| M1 | year only (baseline) |
| M2 | year + sex |
| M3 | year + age |
| M4 | year + ethnicity |
| M5 | year + marital_status |
| M6 | year + age + sex + ethnicity + marital_status |

Compares Adj. R², AIC/BIC, RMSE, and nested F-tests vs M1 to see which
block improves fit most.

```bash
python -m src.analysis.descriptive
python -m src.analysis.descriptive_charts
python -m src.analysis.model
python -m src.analysis.model_comparison
```

## Artefact map

| Stage | Path |
|-------|------|
| Raw download | `data/raw/raw_data.json` |
| Tidy table | `data/processed/unemployment_data.csv` |
| Modeling subset | `data/processed/unemployment_data_filtered.csv` |
| Descriptive text | `results/descriptive_analysis.txt` |
| Descriptive charts | `results/descriptive_charts.png` |
| Scheme OLS report | `results/model_results.txt` |
| Scheme ranking | `results/scheme_ranking.csv` |
| Model comparison | `results/model_comparison.txt` |
| Comparison metrics | `results/model_comparison.csv` |

## Design constraints (why the pipeline looks like this)

1. **Aggregate rates, not microdata** — rows are published cells, so results
   are ecological associations, not individual causal effects.
2. **Overlapping group schemes** — ethnicity, marital status, and settlement
   are parallel cuts of the same population; they are never merged as if they
   were columns on one person.
3. **High missingness is structural** — filtering encodes reporting history and
   suppression rules instead of imputing suppressed labour-force estimates.
