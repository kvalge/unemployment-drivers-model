"""
Charts for the descriptive unemployment breakdowns.

Builds one multi-panel PNG (results/descriptive_charts.png) with all cuts:
age, sex, ethnicity, marital status, locality, region, and year.

- Category cuts: horizontal bars for mean rate, with a line from Q1 to Q3
  (IQR) and a marker for the median.
- Year: line chart of the mean with a shaded Q1-Q3 band and median markers.

Uses the same subsets and summary logic as src.analysis.descriptive.

To run: python -m src.analysis.descriptive_charts
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.analysis.descriptive import (
    iter_breakdown_frames,
    load_filtered_data,
    summarize_by,
)
from src.config import PROJECT_ROOT, display_path

CHARTS_FILE = PROJECT_ROOT / "results" / "descriptive_charts.png"


def _category_labels(table: pd.DataFrame, code_col: str, label_col: str | None) -> list[str]:
    if label_col and label_col in table.columns and label_col != code_col:
        return table[label_col].astype(str).tolist()
    if code_col == "year":
        return [str(int(v)) for v in table[code_col]]
    return table[code_col].astype(str).tolist()


def _wrap_label(text: str, width: int = 24) -> str:
    """Simple word wrap so long Estonian labels fit on chart axes."""
    words = text.split()
    if not words:
        return text
    lines = [words[0]]
    for word in words[1:]:
        if len(lines[-1]) + 1 + len(word) <= width:
            lines[-1] += " " + word
        else:
            lines.append(word)
    return "\n".join(lines)


def _draw_category(ax, table: pd.DataFrame, title: str, code_col: str,
                   label_col: str | None, show_legend: bool) -> None:
    labels = [_wrap_label(x) for x in _category_labels(table, code_col, label_col)]
    y = range(len(table))
    means = table["mean"].tolist()
    medians = table["median"].tolist()
    q1 = table["q1"].tolist()
    q3 = table["q3"].tolist()

    ax.barh(list(y), means, color="#4C78A8", alpha=0.85,
            label="Mean" if show_legend else None)
    for i, (lo, hi, med) in enumerate(zip(q1, q3, medians)):
        ax.plot(
            [lo, hi], [i, i], color="#333333", linewidth=2, solid_capstyle="round",
            label="Q1-Q3 (IQR)" if show_legend and i == 0 else None,
        )
        ax.plot(
            med, i, "o", color="#F58518", markersize=6,
            label="Median" if show_legend and i == 0 else None,
        )

    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Unemployment rate (%)", fontsize=8)
    ax.set_title(title.title(), fontsize=10)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    if show_legend:
        ax.legend(loc="lower right", fontsize=7)


def _draw_year(ax, table: pd.DataFrame, show_legend: bool) -> None:
    years = [int(v) for v in table["year"]]
    ax.fill_between(
        years, table["q1"], table["q3"], color="#4C78A8", alpha=0.2,
        label="Q1-Q3 (IQR)" if show_legend else None,
    )
    ax.plot(
        years, table["mean"], color="#4C78A8", linewidth=2, marker="o",
        label="Mean" if show_legend else None,
    )
    ax.plot(
        years, table["median"], color="#F58518", linewidth=1.5,
        marker="s", markersize=4,
        label="Median" if show_legend else None,
    )
    ax.set_xlabel("Year", fontsize=8)
    ax.set_ylabel("Unemployment rate (%)", fontsize=8)
    ax.set_title("Year", fontsize=10)
    ax.grid(linestyle=":", alpha=0.5)
    ax.set_xticks(years)
    ax.tick_params(axis="x", labelrotation=45, labelsize=7)
    if show_legend:
        ax.legend(loc="best", fontsize=7)


def generate_charts(df: pd.DataFrame, out_path: Path = CHARTS_FILE) -> Path:
    """Write one multi-panel PNG with every descriptive breakdown."""
    panels: list[tuple[str, str, str | None, pd.DataFrame]] = []
    for title, _scheme, code_col, label_col, sub in iter_breakdown_frames(df):
        if sub.empty:
            continue
        table = summarize_by(sub, code_col, label_col)
        panels.append((title, code_col, label_col, table))

    if not panels:
        raise ValueError("No descriptive panels to plot")

    n = len(panels)
    fig, axes = plt.subplots(
        n, 1, figsize=(10, 3.2 * n), constrained_layout=True
    )
    axes_flat = list(axes) if n > 1 else [axes]

    for i, (title, code_col, label_col, table) in enumerate(panels):
        ax = axes_flat[i]
        show_legend = i == 0
        if code_col == "year":
            _draw_year(ax, table, show_legend=show_legend)
        else:
            _draw_category(
                ax, table, title, code_col, label_col, show_legend=show_legend
            )

    fig.suptitle(
        "Descriptive analysis: unemployment rate (%) by demographic cut",
        fontsize=12,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    data = load_filtered_data()
    path = generate_charts(data)
    print(f"Saved {display_path(path)}")
