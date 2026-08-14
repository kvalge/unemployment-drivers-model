"""
Fetch unemployment rate data (TT332) from the Statistics Estonia API
and save the raw JSON-stat2 response to disk.

To run: python -m src.data.loader
"""

import json
import requests
from src.config import API_URL, QUERY, DATA_RAW_DIR, RAW_DATA_FILE, display_path


def fetch_data() -> dict:
    """POST the query to the Statistics Estonia API and return parsed JSON."""
    response = requests.post(API_URL, json=QUERY, timeout=30)
    response.raise_for_status()
    return response.json()


def save_raw_data(data: dict) -> None:
    """Save the raw API response to data/raw/raw_data.json."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    with open(RAW_DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    data = fetch_data()
    save_raw_data(data)
    print(f"Saved raw data to {display_path(RAW_DATA_FILE)}")