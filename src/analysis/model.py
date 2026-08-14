"""
Fit one OLS / Type-II ANOVA model per demographic group scheme, then
compare how much each scheme's group factor (and sex / age / year)
associates with higher unemployment rates.

Why separate models (not one joint regression)
----------------------------------------------
Statistics Estonia table TT332 does not give individual microdata. Each
row is an aggregate unemployment *rate* for a (group x sex x age x year)
cell. The "group" dimension mixes unrelated classification schemes
(ethnicity, marital status, settlement locality, settlement region,
citizenship). Those schemes are overlapping cuts of the same population,
not orthogonal features on the same units - so they cannot sit side by
side in one design matrix without double-counting people. Citizenship is
skipped when only one level remains after filtering (no contrast).

Model theory (per scheme)
-------------------------
  unemployment_rate ~ C(group_label) + C(sex) + C(age_group) + C(year)

This is ordinary least squares with categorical predictors - equivalent
to a multi-way ANOVA / ANCOVA-style factorial design:

- group_label: the demographic contrast of interest within that scheme
  (e.g. Estonian vs non-Estonian).
- sex, age_group: demographic controls that are crossed with group inside
  the same published table cut; we report their partial eta^2 so we can
  see their impact in every model, not only the scheme factor.
- year as fixed effects: absorbs common macroeconomic shocks (e.g. COVID
  2020-21) that would otherwise inflate residual variance or be mistaken
  for demographic effects. We do *not* treat year as a continuous trend
  here - with only ~8 years, dummies are more flexible and do not assume
  a linear path. With few clusters, year-clustered SEs are unstable, so
  we keep classical OLS SEs but report HC3 (small-sample heteroskedasticity-
  robust) p-values for the overall model F as a sensitivity check.

Interpretation caveat: associations are ecological (cell-level rates),
not individual causal effects.

Goodness-of-fit / quality measures reported
-------------------------------------------
- R^2 / Adj. R^2: share of cell-rate variance explained (Adj. penalizes
  extra dummies).
- Model F p-value: whether the regression beats an intercept-only model.
- RMSE: typical residual size in percentage points of unemployment.
- Durbin-Watson: residual serial correlation along the fitted order;
  values far from ~2 suggest leftover year dependence (year FE should
  push this toward 2).
- Partial eta^2 per factor: SS_factor / (SS_factor + SS_resid) from Type-II
  ANOVA - comparable within a model for ranking group vs sex vs age vs
  year. Prefer this over raw eta^2 = SS_factor / SS_total when other
  factors also explain a lot of variance.
- Group mean contrast: simple difference in mean rates between the two
  group levels (readable effect size in pp).

To run: python -m src.analysis.model

Writes the same console report to results/model_results.txt and a ranking
table to results/scheme_ranking.csv.
"""

from __future__ import annotations

import sys
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.stattools import durbin_watson

from src.config import DATA_PROCESSED_DIR, PROJECT_ROOT, display_path

FILTERED_DATA_FILE = DATA_PROCESSED_DIR / "unemployment_data_filtered.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_REPORT_FILE = RESULTS_DIR / "model_results.txt"
RESULTS_RANKING_FILE = RESULTS_DIR / "scheme_ranking.csv"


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


def save_results(comparison: pd.DataFrame, report_path: Path = RESULTS_REPORT_FILE,
                 ranking_path: Path = RESULTS_RANKING_FILE) -> None:
    """Persist the ranking table as CSV (machine-readable companion to the report)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cols = [
        "scheme", "n_rows", "n_categories",
        "group_partial_eta_sq", "group_p_value",
        "sex_partial_eta_sq", "sex_p_value",
        "age_partial_eta_sq", "age_p_value",
        "year_partial_eta_sq", "year_p_value",
        "group_mean_contrast_pp", "contrast_label",
        "r_squared", "adj_r_squared", "rmse", "durbin_watson",
        "model_f_pvalue", "model_f_pvalue_hc3",
    ]
    comparison[cols].to_csv(ranking_path, index=False, encoding="utf-8")
    print(f"\nSaved ranking CSV to {display_path(ranking_path)}")
    print(f"Full text report saved to {display_path(report_path)}")

# Year enters as C(year) fixed effects - see module docstring.
FORMULA = "unemployment_rate ~ C(group_label) + C(sex) + C(age_group) + C(year)"
MIN_CATEGORIES = 2  # a factor with only 1 category can't explain any variance

# Human-readable notes printed with each scheme's detailed report.
SCHEME_THEORY = {
    "ethnicity": (
        "Compares Estonian vs non-Estonian population groups. "
        "Theory: ethnic majority/minority gaps in unemployment often reflect "
        "language, networks, and sectoral concentration rather than settlement "
        "alone. Sex and age are controlled because youth and gender gaps can "
        "differ by ethnicity."
    ),
    "marital_status": (
        "Compares single vs married/cohabiting (widowed/divorced may be sparse). "
        "Theory: partnership often correlates with employment stability and age "
        "composition; age controls matter a lot here because singles are "
        "younger on average in the population."
    ),
    "settlement_locality": (
        "Compares urban vs rural *localities* (asula). "
        "Theory: rural labour markets may offer fewer jobs, but Estonia's "
        "commuting patterns can shrink raw urban-rural rate gaps once age/sex "
        "and year are held fixed."
    ),
    "settlement_region": (
        "Compares urban/small-urban vs rural *settlement regions* "
        "(asustuspiirkond) - a different typology from locality, so modeled "
        "separately. Same labour-market theory as locality; expect similar "
        "small gaps if both typologies capture the same geography."
    ),
    "citizenship": (
        "Citizenship contrasts (Estonian vs other). Often only one level "
        "survives filtering because non-Estonian citizenship cells are "
        "suppressed - then no between-group model is identified."
    ),
}


def load_filtered_data() -> pd.DataFrame:
    return pd.read_csv(FILTERED_DATA_FILE)


def _partial_eta_squared(aov: pd.DataFrame) -> pd.Series:
    """Partial eta^2 = SS_effect / (SS_effect + SS_resid) for each non-Residual term."""
    ss_resid = aov.loc["Residual", "sum_sq"]
    terms = aov.index[aov.index != "Residual"]
    return pd.Series(
        {term: aov.loc[term, "sum_sq"] / (aov.loc[term, "sum_sq"] + ss_resid)
         for term in terms}
    )


def _factor_row(aov: pd.DataFrame, partial: pd.Series, term: str) -> dict:
    """Pull p-value and partial eta^2 for one ANOVA term (NaN if absent)."""
    if term not in aov.index:
        return {"partial_eta_sq": float("nan"), "p_value": float("nan")}
    return {
        "partial_eta_sq": round(float(partial[term]), 3),
        "p_value": float(aov.loc[term, "PR(>F)"]),
    }


def _group_mean_contrast(sub: pd.DataFrame) -> tuple[str, float]:
    """Largest pairwise difference in mean unemployment_rate across group levels."""
    means = sub.groupby("group_label")["unemployment_rate"].mean().sort_values()
    if len(means) < 2:
        return "", float("nan")
    low_label, high_label = means.index[0], means.index[-1]
    contrast = float(means.iloc[-1] - means.iloc[0])
    label = f"{high_label} - {low_label}"
    return label, round(contrast, 2)


def fit_scheme_model(sub: pd.DataFrame):
    """
    Fit OLS for one scheme subset.

    Returns the classical OLS fit (for ANOVA / R^2 / residuals) and a HC3
    robust covariance refit (for a heteroskedasticity-robust model F check).
    """
    model = smf.ols(FORMULA, data=sub).fit()
    # HC3: small-sample heteroskedasticity-robust SEs; useful because cell
    # rates have unequal sampling variance (youth / small groups noisier).
    model_hc3 = model.get_robustcov_results(cov_type="HC3")
    aov = anova_lm(model, typ=2)
    return model, model_hc3, aov


def summarize_scheme(scheme: str, sub: pd.DataFrame) -> dict:
    """Fit one scheme and return comparison metrics + print a detailed report."""
    model, model_hc3, aov = fit_scheme_model(sub)
    partial = _partial_eta_squared(aov)

    group_stats = _factor_row(aov, partial, "C(group_label)")
    sex_stats = _factor_row(aov, partial, "C(sex)")
    age_stats = _factor_row(aov, partial, "C(age_group)")
    year_stats = _factor_row(aov, partial, "C(year)")
    contrast_label, contrast_pp = _group_mean_contrast(sub)

    # Overall robust F from the model as a secondary global check.
    robust_f_pvalue = float(model_hc3.f_pvalue)

    rmse = float((model.resid ** 2).mean() ** 0.5)
    dw = float(durbin_watson(model.resid))

    summary = {
        "scheme": scheme,
        "n_rows": len(sub),
        "n_categories": int(sub["group_label"].nunique()),
        "group_partial_eta_sq": group_stats["partial_eta_sq"],
        "group_p_value": round(group_stats["p_value"], 4),
        "sex_partial_eta_sq": sex_stats["partial_eta_sq"],
        "sex_p_value": round(sex_stats["p_value"], 4),
        "age_partial_eta_sq": age_stats["partial_eta_sq"],
        "age_p_value": round(age_stats["p_value"], 4),
        "year_partial_eta_sq": year_stats["partial_eta_sq"],
        "year_p_value": round(year_stats["p_value"], 4),
        "group_mean_contrast_pp": contrast_pp,
        "r_squared": round(float(model.rsquared), 3),
        "adj_r_squared": round(float(model.rsquared_adj), 3),
        "rmse": round(rmse, 2),
        "durbin_watson": round(dw, 2),
        "model_f_pvalue": float(model.f_pvalue),
        "model_f_pvalue_hc3": round(robust_f_pvalue, 4),
        "contrast_label": contrast_label,
    }

    _print_scheme_report(scheme, sub, model, aov, partial, summary)
    return summary


def _print_scheme_report(
    scheme: str,
    sub: pd.DataFrame,
    model,
    aov: pd.DataFrame,
    partial: pd.Series,
    summary: dict,
) -> None:
    """Print theory, factor impacts, coefficients, and fit measures for one model."""
    print("\n" + "=" * 72)
    print(f"MODEL: {scheme}")
    print("=" * 72)
    print("Theory:")
    print(" ", SCHEME_THEORY.get(scheme, "No scheme-specific note on file."))
    print("\nSpecification:")
    print(f"  {FORMULA}")
    print("  Year handling: C(year) fixed effects absorb common macro shocks;")
    print("  demographic coefficients are then within-year associations.")
    print(f"\nSample: n={summary['n_rows']}, "
          f"group levels={summary['n_categories']}, "
          f"years={sorted(sub['year'].unique().tolist())}")

    print("\n--- Factor impact (Type-II ANOVA, partial eta^2) ---")
    print("partial eta^2 ~ how much of residual variance that factor uniquely")
    print("explains after the other terms; higher = stronger association.")
    rows = []
    for term, label in [
        ("C(group_label)", "group"),
        ("C(sex)", "sex"),
        ("C(age_group)", "age_group"),
        ("C(year)", "year"),
    ]:
        if term not in aov.index:
            continue
        rows.append({
            "factor": label,
            "df": int(aov.loc[term, "df"]),
            "partial_eta_sq": round(float(partial[term]), 3),
            "F": round(float(aov.loc[term, "F"]), 2),
            "p_value": float(aov.loc[term, "PR(>F)"]),
        })
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n--- How to read sex & age in this model ---")
    print(f"  Sex partial eta^2={summary['sex_partial_eta_sq']} "
          f"(p={summary['sex_p_value']}): "
          "share of leftover variance tied to male/female gaps.")
    print(f"  Age partial eta^2={summary['age_partial_eta_sq']} "
          f"(p={summary['age_p_value']}): "
          "usually large - youth (15-24) rates dominate cell variance.")
    print(f"  Year partial eta^2={summary['year_partial_eta_sq']} "
          f"(p={summary['year_p_value']}): "
          "macro time shocks; high values justify keeping year FE.")

    print("\n--- Coefficient snapshot (pp of unemployment rate) ---")
    print("Positive = higher unemployment vs the reference category.")
    params = model.params.drop(labels=["Intercept"], errors="ignore")
    coef_df = pd.DataFrame({
        "coef": params.round(2),
        "std_err": model.bse.reindex(params.index).round(2),
        "p_value": model.pvalues.reindex(params.index).round(4),
    })
    demog = coef_df[~coef_df.index.str.contains(r"C\(year\)")]
    years = coef_df[coef_df.index.str.contains(r"C\(year\)")]
    print(demog.to_string())
    if len(years):
        print("\nYear fixed effects (vs first year in sample):")
        print(years.to_string())

    print("\n--- Group mean contrast (descriptive, not model-adjusted) ---")
    print(f"  {summary['contrast_label']}: "
          f"{summary['group_mean_contrast_pp']} percentage points")

    print("\n--- Model quality ---")
    print(f"  R^2={summary['r_squared']}  Adj.R^2={summary['adj_r_squared']}  "
          f"RMSE={summary['rmse']} pp")
    print(f"  Model F p-value (classical)={summary['model_f_pvalue']:.4g}")
    print(f"  Model F p-value (HC3 robust)={summary['model_f_pvalue_hc3']}")
    print(f"  Durbin-Watson={summary['durbin_watson']} "
          "(~2 = little residual autocorrelation; <<2 may mean leftover year pattern)")
    print("  Rule of thumb: high Adj.R^2 + low RMSE + DW near 2 => useful")
    print("  description of these aggregate cells; still not individual-level")
    print("  causal proof.")


def compare_schemes(df: pd.DataFrame) -> pd.DataFrame:
    """Fit every eligible scheme and return a ranking table by group partial eta^2."""
    results = []
    for scheme, sub in df.groupby("group_scheme"):
        n_categories = sub["group_label"].nunique()
        if n_categories < MIN_CATEGORIES:
            print(f"\nSkipping '{scheme}': only {n_categories} category "
                  f"(nothing to compare against a baseline).")
            print(" ", SCHEME_THEORY.get(scheme, ""))
            continue
        results.append(summarize_scheme(scheme, sub))

    if not results:
        return pd.DataFrame()

    result_df = pd.DataFrame(results).sort_values(
        "group_partial_eta_sq", ascending=False
    )
    return result_df.reset_index(drop=True)


def print_comparison_table(comparison: pd.DataFrame) -> None:
    print("\n" + "=" * 72)
    print("SCHEME RANKING (which demographic split matters most)")
    print("=" * 72)
    cols = [
        "scheme", "n_rows", "n_categories",
        "group_partial_eta_sq", "group_p_value",
        "sex_partial_eta_sq", "age_partial_eta_sq", "year_partial_eta_sq",
        "group_mean_contrast_pp",
        "adj_r_squared", "rmse", "durbin_watson",
    ]
    print(comparison[cols].to_string(index=False))
    print("""
How to read this table
- group_partial_eta_sq: primary ranking - unique association of the scheme's
  group factor with unemployment after sex, age, and year FE.
- sex_ / age_ / year_partial_eta_sq: impact of those controls in the *same*
  model (age is often largest; year FE capture the cycle).
- group_mean_contrast_pp: raw gap between highest- and lowest-mean group
  (pp). Complements eta^2 with an interpretable magnitude.
- adj_r_squared / rmse / durbin_watson: is the model a good description of
  these cells? High Adj.R^2, low RMSE, DW near 2 => better fit.
""")


if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_REPORT_FILE, "w", encoding="utf-8") as report_file:
        with redirect_stdout(_Tee(sys.stdout, report_file)):
            df = load_filtered_data()
            comparison = compare_schemes(df)
            if comparison.empty:
                print("No schemes with >= 2 group categories - nothing to fit.")
            else:
                print_comparison_table(comparison)
                save_results(comparison)
