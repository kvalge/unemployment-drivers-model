"""
Transform the raw JSON-stat2 API response into a tidy (long-format) table
and save it to data/processed/unemployment_data.csv.

JSON-stat2 stores values as a flat array over the Cartesian product of all
dimension categories, ordered so the last dimension listed in "id" varies
fastest. This module decodes that structure back into one row per
(group, sex, age group, year) combination, which is the shape needed for
further analysis (e.g. as input to a regression or feature-importance step).

To run:  python -m src.data.processing
"""

import itertools

import pandas as pd

from src.config import DATA_PROCESSED_DIR, PROCESSED_DATA_FILE, display_path
from src.data.inspect_data import load_raw_data

# Estonian JSON-stat2 dimension names -> clean English column prefixes.
# "Näitaja" (indicator) is left out on purpose: it's constant (UNEMP_RATE)
# in this dataset, so it carries no information as a feature.
DIMENSION_COLUMNS = {
    "Isikute rühm": "group",
    "Sugu": "sex",
    "Vanuserühm": "age_group",
    "Vaatlusperiood": "year",
}

# The "Isikute rühm" (group) dimension actually mixes several unrelated
# classification schemes into one flat list of 14 codes. Treating "group"
# as a single categorical feature would conflate them - e.g. a model
# couldn't tell whether ethnicity or marital status is driving an effect.
# Settlement itself has two separate typologies reported in parallel -
# "asula" (locality-level, IND_URB/IND_RUR) and "asustuspiirkond"
# (region-level, IND_URBREG/IND_RURREG) - confirmed by checking the raw
# data: for the same sex/age/year, all four codes appear as distinct rows
# with different rates, so they're not levels of one variable either.
# This mapping labels which scheme each code belongs to, so schemes (and
# sub-schemes) can be modeled separately rather than mixed.
GROUP_SCHEME_MAP = {
    "IND_URB": "settlement_locality", "IND_RUR": "settlement_locality",
    "IND_URBREG": "settlement_region", "IND_RURREG": "settlement_region",
    "EST": "ethnicity", "NEST": "ethnicity",
    "C_EST": "citizenship", "C_X_EST": "citizenship", "C_RUS": "citizenship",
    "C_X_EST_RUS": "citizenship", "C_UD": "citizenship",
    "SINGLE": "marital_status", "MARRIED": "marital_status",
    "WID_DIV": "marital_status",
}

def build_tidy_table(data: dict) -> pd.DataFrame:
    """Flatten the JSON-stat2 cube into a long-format DataFrame.

    One row per dimension combination, with both the raw code and the
    human-readable label for each dimension, the unemployment rate, and
    the status flag (non-null means the value is missing/suppressed).
    """
    ids = data["id"]
    sizes = data["size"]
    values = data["value"]
    status = data.get("status", {})

    codes_by_position = {}
    labels_by_code = {}
    for dim in ids:
        category = data["dimension"][dim]["category"]
        ordered = sorted(category["index"].items(), key=lambda kv: kv[1])
        codes_by_position[dim] = [code for code, _ in ordered]
        labels_by_code[dim] = category.get("label", {})

    rows = []
    # Cartesian product in the same row-major order as the flat "value" array
    for flat_index, combo in enumerate(itertools.product(*[range(s) for s in sizes])):
        row = {}
        for dim, position in zip(ids, combo):
            if dim not in DIMENSION_COLUMNS:
                continue
            code = codes_by_position[dim][position]
            column = DIMENSION_COLUMNS[dim]
            row[column] = code
            row[f"{column}_label"] = labels_by_code[dim].get(code, code)
            if column == "group":
                row["group_scheme"] = GROUP_SCHEME_MAP.get(code, "unknown")
        row["unemployment_rate"] = values[flat_index]
        row["status"] = status.get(str(flat_index))
        rows.append(row)

    return pd.DataFrame(rows)


def save_processed_data(df: pd.DataFrame) -> None:
    """Save the tidy table to data/processed/unemployment_data.csv."""
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DATA_FILE, index=False, encoding="utf-8")


if __name__ == "__main__":
    raw = load_raw_data()
    table = build_tidy_table(raw)
    save_processed_data(table)
    print(f"Saved {len(table)} rows to {display_path(PROCESSED_DATA_FILE)}")
    print(table.head())