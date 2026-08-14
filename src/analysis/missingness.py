"""
Analyze where missing values are concentrated in the tidy unemployment
table, by group, age group, and year.

A single-dimension breakdown (as in inspect_data.py) can hide patterns
that only show up in combination - e.g. a group might look only 50%
missing overall, but be 100% missing for specific age brackets, or
missing entirely before a certain year. This module builds crosstabs
of missing rate to make those patterns visible before deciding what
to drop, coarsen, or keep as-is.

To run: python -m src.analysis.missingness
"""

import pandas as pd

from src.config import PROCESSED_DATA_FILE


def load_processed_data() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DATA_FILE)


def missing_rate_by_group_and_age(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot table of missing rate (%), rows = group, columns = age_group.

    Averages across sex and year, since those are less relevant than
    group/age for deciding which slices are usable. An 'overall_%'
    column (mean across age groups) is added and used to sort rows
    from most to least missing.
    """
    df = df.copy()
    df["missing"] = df["status"].notna()

    pivot = df.pivot_table(
        index="group_label", columns="age_group", values="missing", aggfunc="mean"
    )
    pivot = (pivot * 100).round(0).astype(int)
    pivot["overall_%"] = pivot.mean(axis=1).round(0).astype(int)
    return pivot.sort_values("overall_%", ascending=False)


def missing_rate_by_group_and_year(df: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    """Pivot table of missing rate (%) by year, for the given group labels.

    Used to tell apart two different causes of missingness that look
    similar in the group x age_group view: a group that is missing
    entirely before some year (a methodology/reporting change) versus
    one that is missing unevenly throughout (ongoing suppression of
    small subgroups).
    """
    df = df.copy()
    df["missing"] = df["status"].notna()
    subset = df[df["group_label"].isin(groups)]
    pivot = subset.pivot_table(
        index="group_label", columns="year", values="missing", aggfunc="mean"
    )
    return (pivot * 100).round(0).astype(int)


if __name__ == "__main__":
    df = load_processed_data()
    pivot = missing_rate_by_group_and_age(df)

    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", None)
    print("=== Missing rate (%) by group and age group ===")
    print(pivot)

    high_missing = pivot[pivot["overall_%"] > 50].index.tolist()
    print("\n=== Groups over 50% missing overall (candidates to drop or coarsen) ===")
    print(high_missing)

    print("\n=== Missing rate (%) by year, for those groups ===")
    print("(Distinguishes: 100% -> 0% at one year = reporting change.")
    print(" Uneven throughout = ongoing suppression of small subgroups.)")
    print(missing_rate_by_group_and_year(df, high_missing))