"""
Nested / sequential model comparison: how much each demographic block
improves fit over a year-only baseline.

Why this file exists
--------------------
src.analysis.model fits one full factorial per group_scheme. Here we
instead fit a *sequence* of OLS models on a shared sample and compare
R^2, Adj. R^2, AIC, BIC, and RMSE to see which variables buy the most
explanatory power.

Data construction (important)
-----------------------------
Ethnicity and marital status are overlapping Statistics Estonia cuts, so
they are never columns on the same published cell. To put both in one
design matrix on a common sample we stack the ethnicity and
marital_status scheme rows and add:

  ethnicity      = group_label  if scheme == ethnicity,      else "N/A"
  marital_status = group_label  if scheme == marital_status, else "N/A"

"N/A" marks rows from the other scheme. Contrasts among real ethnicity
(or marital) levels are still identified from the rows that carry them.
Settlement schemes are left out of this comparison so the sample stays
focused on the factors in the sequence below.

Model sequence
--------------
  M1  unemployment_rate ~ C(year)
  M2  unemployment_rate ~ C(year) + C(sex)
  M3  unemployment_rate ~ C(year) + C(age_group)
  M4  unemployment_rate ~ C(year) + C(ethnicity)
  M5  unemployment_rate ~ C(year) + C(marital_status)
  M6  unemployment_rate ~ C(year) + C(age_group) + C(sex)
                        + C(ethnicity) + C(marital_status)

Comparison metrics
------------------
- R^2 / Adj. R^2: variance explained (Adj. penalizes extra parameters)
- delta_adj_r2_vs_M1: improvement over the year-only baseline
- AIC / BIC: lower is better; BIC penalizes complexity more
- RMSE: typical residual in percentage points
- Likelihood-ratio F tests vs M1 for nested models (all of M2-M6 nest M1)

To run: python -m src.analysis.model_comparison

Writes results/model_comparison.txt and results/model_comparison.csv.
"""

from __future__ import annotations

import sys
from contextlib import redirect_stdout

import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

from src.config import DATA_PROCESSED_DIR, PROJECT_ROOT, display_path

FILTERED_DATA_FILE = DATA_PROCESSED_DIR / "unemployment_data_filtered.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_REPORT_FILE = RESULTS_DIR / "model_comparison.txt"
RESULTS_TABLE_FILE = RESULTS_DIR / "model_comparison.csv"

NA_LEVEL = "N/A"
SCHEMES_USED = ("ethnicity", "marital_status")

MODELS = [
    ("M1", "baseline (year only)",
     "unemployment_rate ~ C(year)"),
    ("M2", "year + sex",
     "unemployment_rate ~ C(year) + C(sex)"),
    ("M3", "year + age",
     "unemployment_rate ~ C(year) + C(age_group)"),
    ("M4", "year + ethnicity",
     f"unemployment_rate ~ C(year) + C(ethnicity, Treatment(reference='{NA_LEVEL}'))"),
    ("M5", "year + marital_status",
     f"unemployment_rate ~ C(year) + C(marital_status, Treatment(reference='{NA_LEVEL}'))"),
    ("M6", "year + age + sex + ethnicity + marital_status",
     "unemployment_rate ~ C(year) + C(age_group) + C(sex) "
     f"+ C(ethnicity, Treatment(reference='{NA_LEVEL}')) "
     f"+ C(marital_status, Treatment(reference='{NA_LEVEL}'))"),
]


class _Tee:
    """Write the same text to several streams (console + results file)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def load_filtered_data() -> pd.DataFrame:
    return pd.read_csv(FILTERED_DATA_FILE)


def build_comparison_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Stack ethnicity + marital_status rows with scheme-specific factor columns."""
    parts = []
    for scheme in SCHEMES_USED:
        sub = df[df["group_scheme"] == scheme].copy()
        if sub.empty:
            continue
        sub["ethnicity"] = sub["group_label"].where(
            sub["group_scheme"] == "ethnicity", NA_LEVEL
        )
        sub["marital_status"] = sub["group_label"].where(
            sub["group_scheme"] == "marital_status", NA_LEVEL
        )
        parts.append(sub)

    if not parts:
        return pd.DataFrame()

    out = pd.concat(parts, ignore_index=True)
    # Patsy-friendly categorical codes
    for col in ("year", "sex", "age_group", "ethnicity", "marital_status"):
        out[col] = out[col].astype(str)
    return out


def fit_models(data: pd.DataFrame) -> tuple[list[dict], dict]:
    """Fit every model in MODELS; return summary rows and fitted objects."""
    fitted = {}
    rows = []
    for model_id, label, formula in MODELS:
        model = smf.ols(formula, data=data).fit()
        fitted[model_id] = model
        rmse = float((model.resid ** 2).mean() ** 0.5)
        rows.append({
            "model": model_id,
            "label": label,
            "formula": formula,
            "n": int(model.nobs),
            "df_model": int(model.df_model),
            "r_squared": round(float(model.rsquared), 4),
            "adj_r_squared": round(float(model.rsquared_adj), 4),
            "aic": round(float(model.aic), 2),
            "bic": round(float(model.bic), 2),
            "rmse": round(rmse, 3),
        })
    return rows, fitted


def add_deltas_and_lr_tests(rows: list[dict], fitted: dict) -> pd.DataFrame:
    """Attach improvement vs M1 and nested F-test p-values against M1."""
    baseline = fitted["M1"]
    base_adj = float(baseline.rsquared_adj)
    table = pd.DataFrame(rows)
    table["delta_adj_r2_vs_M1"] = (
        table["adj_r_squared"] - round(base_adj, 4)
    ).round(4)
    table["delta_aic_vs_M1"] = (table["aic"] - float(baseline.aic)).round(2)

    lr_pvalues = []
    for model_id, _, _ in MODELS:
        if model_id == "M1":
            lr_pvalues.append(float("nan"))
            continue
        # anova_lm on nested OLS results -> F test for extra terms
        comparison = anova_lm(baseline, fitted[model_id])
        # Second row is the fuller model
        p = float(comparison.iloc[1]["Pr(>F)"])
        lr_pvalues.append(p)
    table["lr_f_pvalue_vs_M1"] = [
        None if pd.isna(p) else round(p, 6) for p in lr_pvalues
    ]
    return table


def print_report(data: pd.DataFrame, table: pd.DataFrame, fitted: dict) -> None:
    print("Model comparison: sequential OLS on ethnicity + marital_status cells")
    print(f"Source: {display_path(FILTERED_DATA_FILE)}")
    print(f"Sample: n={len(data)} rows from schemes {list(SCHEMES_USED)}")
    print(
        "Encoding: ethnicity/marital_status = group label within scheme, "
        f"else '{NA_LEVEL}' (see module docstring)."
    )

    print("\n" + "=" * 72)
    print("MODEL SEQUENCE")
    print("=" * 72)
    for model_id, label, formula in MODELS:
        print(f"  {model_id}  {label}")
        print(f"      {formula}")

    print("\n" + "=" * 72)
    print("FIT COMPARISON (same sample for all models)")
    print("=" * 72)
    show = table[[
        "model", "label", "n", "df_model",
        "r_squared", "adj_r_squared", "delta_adj_r2_vs_M1",
        "aic", "delta_aic_vs_M1", "bic", "rmse", "lr_f_pvalue_vs_M1",
    ]]
    print(show.to_string(index=False))

    print("\nHow to read improvements")
    print("- delta_adj_r2_vs_M1: how much Adj.R^2 rises vs year-only baseline")
    print("- delta_aic_vs_M1: negative = better than baseline (AIC drop)")
    print("- lr_f_pvalue_vs_M1: nested F-test that extra terms beat M1")
    print("- Prefer Adj.R^2 / AIC over raw R^2 when ranking richer models")

    # Rank single-block add-ons (M2-M5) by Adj.R^2 gain
    blocks = table[table["model"].isin(["M2", "M3", "M4", "M5"])].copy()
    blocks = blocks.sort_values("delta_adj_r2_vs_M1", ascending=False)
    print("\n" + "=" * 72)
    print("WHICH SINGLE BLOCK HELPS MOST? (M2-M5 ranked by delta Adj.R^2)")
    print("=" * 72)
    print(blocks[["model", "label", "delta_adj_r2_vs_M1", "aic", "rmse"]]
          .to_string(index=False))

    best = blocks.iloc[0]
    print(
        f"\nBest single add-on vs year: {best['model']} ({best['label']}) "
        f"with delta Adj.R^2 = {best['delta_adj_r2_vs_M1']}"
    )

    m6 = table.loc[table["model"] == "M6"].iloc[0]
    print(
        f"Full model M6: Adj.R^2 = {m6['adj_r_squared']}, "
        f"delta vs M1 = {m6['delta_adj_r2_vs_M1']}, RMSE = {m6['rmse']} pp"
    )

    print("\n" + "=" * 72)
    print("M6 COEFFICIENT SNAPSHOT (pp of unemployment rate)")
    print("=" * 72)
    m6_fit = fitted["M6"]
    params = m6_fit.params.drop(labels=["Intercept"], errors="ignore")
    coef_df = pd.DataFrame({
        "coef": params.round(2),
        "std_err": m6_fit.bse.reindex(params.index).round(2),
        "p_value": m6_fit.pvalues.reindex(params.index).round(4),
    })
    print(coef_df.to_string())
    print(
        "\nNote: N/A is the placeholder level for the scheme a row is not from;"
        "\ninterpret ethnicity/marital contrasts among the non-N/A levels."
    )


def save_table(table: pd.DataFrame) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_TABLE_FILE, index=False, encoding="utf-8")
    print(f"\nSaved comparison table to {display_path(RESULTS_TABLE_FILE)}")
    print(f"Full text report saved to {display_path(RESULTS_REPORT_FILE)}")


if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_REPORT_FILE, "w", encoding="utf-8") as report_file:
        with redirect_stdout(_Tee(sys.stdout, report_file)):
            raw = load_filtered_data()
            data = build_comparison_frame(raw)
            if data.empty:
                print("No ethnicity/marital_status rows available - nothing to fit.")
            else:
                rows, fitted = fit_models(data)
                table = add_deltas_and_lr_tests(rows, fitted)
                print_report(data, table, fitted)
                save_table(table)
