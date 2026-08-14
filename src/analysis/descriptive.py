"""
Descriptive analysis of unemployment rates in the filtered TT332 table.

Shows unemployment summary stats (n, mean, std, median, Q1, Q3, min, max) by:
  - age group
  - sex
  - ethnicity          (group_scheme == ethnicity)
  - marital status     (group_scheme == marital_status)
  - locality           (group_scheme == settlement_locality)
  - region             (group_scheme == settlement_region)
  - year

Age / sex / year are summarized over all filtered cells. Those schemes
overlap in the population (the same people appear under ethnicity and
settlement cuts), so these means describe the published cell set - they
are not population-weighted individual averages. Ethnicity, marital
status, locality, and region each use only that scheme's rows.

To run: python -m src.analysis.descriptive

Writes the same console report to results/descriptive_analysis.txt.
Charts: python -m src.analysis.descriptive_charts
"""

from __future__ import annotations

import sys
from contextlib import redirect_stdout

import pandas as pd

from src.config import DATA_PROCESSED_DIR, PROJECT_ROOT, display_path

FILTERED_DATA_FILE = DATA_PROCESSED_DIR / "unemployment_data_filtered.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_REPORT_FILE = RESULTS_DIR / "descriptive_analysis.txt"

# (section title, how to subset / which column to group by)
BREAKDOWNS = [
    # title, scheme filter (None = all rows), code col, label col
    ("AGE", None, "age_group", "age_group_label"),
    ("SEX", None, "sex", "sex_label"),
    ("ETHNICITY", "ethnicity", "group", "group_label"),
    ("MARITAL STATUS", "marital_status", "group", "group_label"),
    ("LOCALITY (settlement asula)", "settlement_locality", "group", "group_label"),
    ("REGION (settlement asustuspiirkond)", "settlement_region", "group", "group_label"),
    ("YEAR", None, "year", None),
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


def summarize_by(
    df: pd.DataFrame,
    code_col: str,
    label_col: str | None,
) -> pd.DataFrame:
    """Summary stats for unemployment_rate by a categorical column."""
    keys = [code_col] if label_col is None or label_col == code_col else [code_col, label_col]
    grouped = (
        df.groupby(keys, dropna=False)["unemployment_rate"]
        .agg(
            n="count",
            mean="mean",
            std="std",
            median="median",
            q1=lambda s: s.quantile(0.25),
            q3=lambda s: s.quantile(0.75),
            min="min",
            max="max",
        )
        .reset_index()
    )
    if code_col == "year":
        grouped = grouped.sort_values(code_col)
    else:
        grouped = grouped.sort_values("mean", ascending=False)
    for col in ("mean", "std", "median", "q1", "q3", "min", "max"):
        grouped[col] = grouped[col].round(2)
    return grouped.reset_index(drop=True)


def _display_name(row: pd.Series, code_col: str, label_col: str | None) -> str:
    if label_col and label_col in row.index and label_col != code_col:
        return str(row[label_col])
    value = row[code_col]
    if code_col == "year":
        return str(int(value))
    return str(value)


def iter_breakdown_frames(df: pd.DataFrame):
    """Yield (title, scheme, code_col, label_col, subset_df) for each breakdown."""
    for title, scheme, code_col, label_col in BREAKDOWNS:
        sub = df if scheme is None else df[df["group_scheme"] == scheme]
        yield title, scheme, code_col, label_col, sub


def run_descriptive(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build and print every breakdown; return tables keyed by section title."""
    print("Descriptive analysis: unemployment rate (%) by demographic cut")
    print(f"Source: {display_path(FILTERED_DATA_FILE)}")
    print(f"Filtered rows: {len(df)}")
    print(
        "Note: age / sex / year pool all schemes (overlapping population cuts).\n"
        "      Ethnicity, marital status, locality, and region use one scheme each."
    )

    tables: dict[str, pd.DataFrame] = {}
    for title, scheme, code_col, label_col, sub in iter_breakdown_frames(df):
        print("\n" + "=" * 72)
        print(f"UNEMPLOYMENT BY {title}")
        print("=" * 72)
        if scheme is not None:
            print(f"Subset: group_scheme == '{scheme}'  (n={len(sub)})")
        if sub.empty:
            print("  (no rows)")
            tables[title] = pd.DataFrame()
            continue
        table = summarize_by(sub, code_col, label_col)
        tables[title] = table
        print(table.to_string(index=False))
        if len(table) >= 2:
            high = table.loc[table["mean"].idxmax()]
            low = table.loc[table["mean"].idxmin()]
            print(
                f"\nHighest mean: {_display_name(high, code_col, label_col)} "
                f"({high['mean']}%)  |  "
                f"Lowest mean: {_display_name(low, code_col, label_col)} "
                f"({low['mean']}%)  |  "
                f"Gap: {round(float(high['mean']) - float(low['mean']), 2)} pp"
            )

    return tables


if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_REPORT_FILE, "w", encoding="utf-8") as report_file:
        with redirect_stdout(_Tee(sys.stdout, report_file)):
            data = load_filtered_data()
            run_descriptive(data)
            print(f"\nFull report saved to {display_path(RESULTS_REPORT_FILE)}")
