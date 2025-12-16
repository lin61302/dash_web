
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd


@dataclass(frozen=True)
class DatasetSchema:
    dataset: str  # civic | rai | mleed
    id_cols: List[str]
    total_cols: List[str]
    base_cols: List[str]       # "event type" raw counts (or raw monthly counts)
    norm_cols: List[str]       # per-article normalized
    shock_cols: List[str]      # shock flags (0/1)
    extra_cols: List[str]      # anything else numeric


def _is_norm_col(c: str) -> bool:
    return c.endswith("Norm") and not c.endswith("NormShock")


def _is_shock_col(c: str) -> bool:
    return c.endswith("NormShock") or c.endswith("_normShock")


def build_schema(df: pd.DataFrame, dataset: str) -> DatasetSchema:
    dataset = dataset.lower().strip()
    if dataset == "civic":
        id_cols = [c for c in ["country", "date", "year", "month"] if c in df.columns]
        total_cols = [c for c in ["total_articles", "ncr_total_articles"] if c in df.columns]

        base_cols = []
        for c in df.columns:
            if c in id_cols or c in total_cols:
                continue
            if _is_norm_col(c) or _is_shock_col(c):
                continue
            # hide "ncr_" derived columns by default (optional advanced toggle)
            if c.startswith("ncr_"):
                continue
            if c.startswith("cs_"):
                continue
            # keep numeric-only (avoid stray text columns)
            if pd.api.types.is_numeric_dtype(df[c]):
                base_cols.append(c)

        norm_cols = [c for c in df.columns if _is_norm_col(c)]
        shock_cols = [c for c in df.columns if _is_shock_col(c)]

    elif dataset == "rai":
        id_cols = [c for c in ["country", "influencer", "date", "year", "month"] if c in df.columns]
        total_cols = [c for c in ["total_articles"] if c in df.columns]

        base_cols = []
        for c in df.columns:
            if c in id_cols or c in total_cols:
                continue
            if _is_norm_col(c) or _is_shock_col(c):
                continue
            if pd.api.types.is_numeric_dtype(df[c]):
                base_cols.append(c)

        norm_cols = [c for c in df.columns if _is_norm_col(c)]
        shock_cols = [c for c in df.columns if _is_shock_col(c)]

    elif dataset == "mleed":
        id_cols = [c for c in ["country", "date", "year", "month"] if c in df.columns]
        total_cols = [c for c in ["total_articles", "total_from_source", "total_label_events", "total_local_docs"] if c in df.columns]

        base_cols = []
        for c in df.columns:
            if c in id_cols or c in total_cols:
                continue
            if _is_norm_col(c) or _is_shock_col(c):
                continue
            if pd.api.types.is_numeric_dtype(df[c]):
                base_cols.append(c)

        norm_cols = [c for c in df.columns if _is_norm_col(c)]
        shock_cols = [c for c in df.columns if _is_shock_col(c)]

    else:
        raise ValueError("dataset must be one of: civic, rai, mleed")

    used = set(id_cols + total_cols + base_cols + norm_cols + shock_cols)
    extra_cols = [c for c in df.columns if c not in used and pd.api.types.is_numeric_dtype(df[c])]

    return DatasetSchema(
        dataset=dataset,
        id_cols=id_cols,
        total_cols=total_cols,
        base_cols=sorted(base_cols),
        norm_cols=sorted(norm_cols),
        shock_cols=sorted(shock_cols),
        extra_cols=sorted(extra_cols),
    )


def pretty_label(col: str) -> str:
    """
    Make column names look nicer for UI.
    Keeps spaces if already present; otherwise adds spacing for some patterns.
    """
    if col.endswith("NormShock"):
        col = col[:-9] + " (Shock flag)"
    elif col.endswith("_normShock"):
        col = col[:-9] + " (Shock flag)"
    elif col.endswith("Norm"):
        col = col[:-4] + " (Normalized)"

    # Specific cleanup
    col = col.replace("_", " ")
    col = col.replace("  ", " ").strip()

    # Special values
    if col in ["-999", "rai 999", "environmental -999"]:
        return "Other / Unclassified"

    # Title-case but preserve acronyms
    return col
