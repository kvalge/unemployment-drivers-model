"""
Load the saved raw_data.json and print an overview of its structure:
dimensions (with human-readable labels), status codes, and missing-value
rates broken down by category.

Run this after loader.py has produced data/raw/raw_data.json.

To run: python -m src.data.inspect_data
"""

import itertools
import json
from collections import Counter
from src.config import RAW_DATA_FILE


def load_raw_data() -> dict:
    with open(RAW_DATA_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def inspect_data(data: dict) -> None:
    """Print an overview of the JSON-stat2 dataset: structure, labels,
    and where the missing values are concentrated."""
    ids = data["id"]
    sizes = data["size"]
    values = data["value"]
    status = data.get("status", {})
    n_total = len(values)
    n_missing = sum(1 for v in values if v is None)

    print("=== Dataset ===")
    print(data.get("label"))
    print(f"Last updated: {data.get('updated')}")

    print("\n=== Dimensions ===")
    for dim_name in ids:
        dim_info = data["dimension"][dim_name]
        categories = dim_info["category"]["index"]
        labels = dim_info["category"].get("label", {})
        preview = ", ".join(f"{c} ({labels.get(c, c)})" for c in list(categories)[:3])
        more = "" if len(categories) <= 3 else ", ..."
        print(f"- {dim_name}: {len(categories)} categories -> {preview}{more}")

    print(f"\n=== Values ===")
    print(f"Total cells: {n_total}")
    print(f"Missing: {n_missing} ({n_missing / n_total:.1%})")

    print("\n=== Status code breakdown ===")
    print("(Statistics Estonia uses different codes for different reasons a")
    print(" cell is empty, e.g. suppressed for confidentiality vs not collected")
    print(" - check the table's metadata on stat.ee if the distinction matters.)")
    code_counts = Counter(status.values())
    for code, count in sorted(code_counts.items(), key=lambda kv: -kv[1]):
        print(f"  '{code}': {count} cells ({count / n_total:.1%})")

    print("\n=== Missing rate by category ===")
    print("(Helps spot which groups/years are too sparse to model reliably.)")
    codes_by_position = {
        dim: [c for c, _ in sorted(data["dimension"][dim]["category"]["index"].items(),
                                    key=lambda kv: kv[1])]
        for dim in ids
    }
    missing_flat_indices = {int(i) for i in status.keys()}

    for dim in ids:
        if len(codes_by_position[dim]) == 1:
            continue  # skip constant dimensions (e.g. the indicator)
        missing_by_code = Counter()
        total_by_code = Counter()
        dim_position = ids.index(dim)
        for flat_i, combo in enumerate(itertools.product(*[range(s) for s in sizes])):
            code = codes_by_position[dim][combo[dim_position]]
            total_by_code[code] += 1
            if flat_i in missing_flat_indices:
                missing_by_code[code] += 1
        print(f"\n  {dim}:")
        for code in codes_by_position[dim]:
            missing, total = missing_by_code[code], total_by_code[code]
            print(f"    {code}: {missing}/{total} missing ({missing / total:.0%})")


if __name__ == "__main__":
    data = load_raw_data()
    inspect_data(data)