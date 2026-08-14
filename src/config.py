"""Central configuration: API settings and file paths."""

from pathlib import Path

# --- API ---
API_URL = "https://andmed.stat.ee/api/v1/et/stat/TT332"

QUERY = {
    "query": [
        {
            "code": "Näitaja",
            "selection": {"filter": "item", "values": ["UNEMP_RATE"]},
        },
        {
            "code": "Isikute rühm",
            "selection": {
                "filter": "item",
                "values": [
                    "IND_URB", "IND_RUR", "IND_URBREG", "IND_RURREG",
                    "EST", "NEST", "C_EST", "C_X_EST", "C_RUS",
                    "C_X_EST_RUS", "C_UD", "SINGLE", "MARRIED", "WID_DIV",
                ],
            },
        },
        {
            "code": "Sugu",
            "selection": {"filter": "item", "values": ["M", "F"]},
        },
        {
            "code": "Vanuserühm",
            "selection": {
                "filter": "item",
                "values": ["Y15-24", "Y25-49", "Y50-74", "Y25-54", "Y55-64"],
            },
        },
    ],
    "response": {"format": "json-stat2"},
}

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROJECT_NAME = PROJECT_ROOT.name
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

RAW_DATA_FILE = DATA_RAW_DIR / "raw_data.json"
PROCESSED_DATA_FILE = DATA_PROCESSED_DIR / "unemployment_data.csv"


def display_path(path: Path | str) -> str:
    """Format a path for logs/reports as project-name/relative/path (posix)."""
    path = Path(path).resolve()
    try:
        relative = path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()
    return f"{PROJECT_NAME}/{relative}"
