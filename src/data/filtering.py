"""
Filter the tidy unemployment table down to a reliable subset for modeling,
based on the missingness patterns found in src/analysis/missingness.py:

1. Keep only years >= MIN_YEAR (2018), since several group breakdowns
   (citizenship, settlement type) were not reported at all before then -
   including those years would look like "missing data" but is really
   "this category didn't exist yet".
2. Drop any group whose missing rate *within that year range* is still
   above MISSING_THRESHOLD - these are population groups too small to
   be reported reliably even under the current methodology (e.g. some
   citizenship categories), so keeping them would mean mostly nulls.
3. Drop any remaining individual rows that are still missing (isolated
   suppressed cells), since the rest of the data is otherwise usable.

4. Keep only one consistent age-band scheme. The raw data reports two
   overlapping schemes at once (Y15-24/Y25-49/Y50-74 and Y15-24/Y25-54/
   Y55-64) - keeping both would double-count ages 25-49 and 55-64 as if
   they were independent categories. We keep the EU working-age scheme
   (15-24 / 25-54 / 55-64), stopping at 64 since that's roughly when
   people retire, and drop the other scheme's bands entirely.

Each step is logged so it's visible how much data is discarded and why,
rather than silently shrinking the dataset.

To run: python -m src.data.filtering
"""

import pandas as pd

from src.config import DATA_PROCESSED_DIR, PROCESSED_DATA_FILE, display_path

MIN_YEAR = 2018
MISSING_THRESHOLD = 0.4  # drop a group if >40% of its rows are still missing
FILTERED_DATA_FILE = DATA_PROCESSED_DIR / "unemployment_data_filtered.csv"
AGE_GROUPS_KEPT = ["Y15-24", "Y25-54", "Y55-64"]  # EU working-age scheme


def load_processed_data() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DATA_FILE)


def filter_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the year, group-sparsity, and row-level filters, logging the
    dataset's shape and composition after each step."""
    df = df.copy()
    n_start = len(df)
    print(f"Starting rows: {n_start}")

    # 1. Year filter
    df = df[df["year"] >= MIN_YEAR]
    print(f"After year >= {MIN_YEAR} filter: {len(df)} rows "
          f"({n_start - len(df)} dropped)")

    # 2. Keep only one age-band scheme (see module docstring)
    n_before_age_filter = len(df)
    dropped_age_groups = sorted(set(df["age_group"]) - set(AGE_GROUPS_KEPT))
    df = df[df["age_group"].isin(AGE_GROUPS_KEPT)]
    print(f"After keeping only age groups {AGE_GROUPS_KEPT}: {len(df)} rows "
          f"({n_before_age_filter - len(df)} dropped)")
    print(f"  Dropped age groups: {dropped_age_groups}")

    # 3. Drop groups still too sparse within this year range
    missing_rate = df.groupby("group_label")["status"].apply(
        lambda s: s.notna().mean()
    )
    dropped_groups = missing_rate[missing_rate > MISSING_THRESHOLD].index.tolist()
    kept_groups = missing_rate[missing_rate <= MISSING_THRESHOLD].index.tolist()
    n_before_group_filter = len(df)
    df = df[df["group_label"].isin(kept_groups)]
    print(f"After dropping {len(dropped_groups)} sparse group(s) "
          f"(>{MISSING_THRESHOLD:.0%} missing): {len(df)} rows "
          f"({n_before_group_filter - len(df)} dropped)")
    print(f"  Dropped groups: {dropped_groups}")
    print(f"  Kept groups: {kept_groups}")

    # 4. Drop remaining individually-missing rows
    n_before_row_filter = len(df)
    df = df[df["status"].isna()]
    print(f"After dropping remaining missing rows: {len(df)} rows "
          f"({n_before_row_filter - len(df)} dropped)")

    df = df.drop(columns=["status"])

    print(f"\nFinal dataset: {len(df)} rows out of {n_start} original "
          f"({len(df) / n_start:.1%} kept)")
    print("\nRows per group (class balance check):")
    print(df["group_label"].value_counts())

    return df


def save_filtered_data(df: pd.DataFrame) -> None:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(FILTERED_DATA_FILE, index=False, encoding="utf-8")


if __name__ == "__main__":
    raw = load_processed_data()
    filtered = filter_data(raw)
    save_filtered_data(filtered)
    print(f"\nSaved to {display_path(FILTERED_DATA_FILE)}")