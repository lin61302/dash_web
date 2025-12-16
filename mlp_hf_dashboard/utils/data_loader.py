
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


@dataclass(frozen=True)
class DataConfig:
    """
    Configuration for where to load data from.

    Modes:
      - "local": read CSV/Parquet from a local folder (your laptop paths)
      - "repo": read from ./data inside this repository (useful for quick tests / Spaces with bundled data)
      - "hf": download from a Hugging Face *dataset* repo via huggingface_hub
    """
    mode: str  # "local" | "repo" | "hf"
    local_data_dir: Optional[Path] = None
    hf_repo_id: Optional[str] = None
    hf_revision: Optional[str] = None


FINAL_FILES = {
    "civic": "full-civic-data",
    "rai": "full-rai-data",
    "mleed": "full-mleed-data",
}


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _ensure_datetime(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    if col in df.columns:
        # tolerate strings like "2012-01-01"
        df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def _standard_sort(df: pd.DataFrame) -> pd.DataFrame:
    sort_cols = [c for c in ["country", "influencer", "date"] if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols).reset_index(drop=True)
    return df


def infer_repo_data_dir() -> Path:
    """
    When you bundle data in the Space repo, put it in ./data/
    """
    return Path(__file__).resolve().parents[1] / "data"


def infer_local_default_dir() -> Path:
    """
    Your stated local path. Override with env var MLP_DATA_DIR when running locally.
    """
    return Path("/Users/zungrulin/Documents/GitHub/mlp-data-intro/data/final-counts")


def resolve_local_data_dir(explicit: Optional[Path] = None) -> Path:
    """
    Resolve a usable local data directory, trying:
      1) explicit argument
      2) env var MLP_DATA_DIR
      3) your default path
      4) ./data (repo)
    """
    import os

    candidates: List[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env = os.environ.get("MLP_DATA_DIR")
    if env:
        candidates.append(Path(env))
    candidates.append(infer_local_default_dir())
    candidates.append(infer_repo_data_dir())

    for p in candidates:
        try:
            if p.exists() and p.is_dir():
                return p
        except Exception:
            continue
    # fallback (even if missing) - helps produce a clear error later
    return candidates[0] if candidates else Path(".")


def _pick_best_file(data_dir: Path, stem: str) -> Path:
    """
    Prefer Parquet over CSV if both exist.
    Accepts either:
      - full-civic-data.parquet / .csv
      - full-civic-data.csv (as you described)
    """
    parquet = data_dir / f"{stem}.parquet"
    csv = data_dir / f"{stem}.csv"
    if parquet.exists():
        return parquet
    return csv


def get_paths(cfg: DataConfig) -> Dict[str, str]:
    """
    Returns paths (or hf filenames) for each dataset.
    """
    if cfg.mode in ("local", "repo"):
        data_dir = cfg.local_data_dir or (infer_repo_data_dir() if cfg.mode == "repo" else resolve_local_data_dir())
        return {k: str(_pick_best_file(data_dir, v)) for k, v in FINAL_FILES.items()}
    if cfg.mode == "hf":
        # we store files in a HF dataset repo as:
        #   full-civic-data.parquet (preferred) or .csv
        # We will try parquet first at runtime.
        return {k: v for k, v in FINAL_FILES.items()}
    raise ValueError(f"Unknown mode: {cfg.mode}")


def download_from_hf(repo_id: str, filename: str, revision: Optional[str] = None, prefer_parquet: bool = True) -> Path:
    """
    Download a file from a HF dataset repo and return the local cached path.
    """
    from huggingface_hub import hf_hub_download

    if prefer_parquet:
        try:
            return Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=f"{filename}.parquet", revision=revision))
        except Exception:
            # fall back to csv
            pass
    return Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=f"{filename}.csv", revision=revision))


def load_dataset(cfg: DataConfig, dataset: str) -> pd.DataFrame:
    """
    dataset: "civic" | "rai" | "mleed"
    """
    if dataset not in FINAL_FILES:
        raise ValueError(f"Unknown dataset '{dataset}'. Expected one of: {list(FINAL_FILES)}")

    if cfg.mode in ("local", "repo"):
        paths = get_paths(cfg)
        path = Path(paths[dataset])
        if not path.exists():
            raise FileNotFoundError(
                f"Could not find {path}. "
                f"Set MLP_DATA_DIR to the folder containing full-*-data.csv, or copy files into ./data/"
            )
        df = _read_table(path)
    elif cfg.mode == "hf":
        if not cfg.hf_repo_id:
            raise ValueError("hf_repo_id is required when mode='hf'")
        path = download_from_hf(cfg.hf_repo_id, FINAL_FILES[dataset], revision=cfg.hf_revision, prefer_parquet=True)
        df = _read_table(path)
    else:
        raise ValueError(f"Unknown mode: {cfg.mode}")

    df = _ensure_datetime(df, "date")
    df = _standard_sort(df)
    return df


def compact_numeric_columns(df: pd.DataFrame, id_cols: List[str]) -> List[str]:
    """
    Return numeric columns excluding id_cols (best-effort).
    """
    cols = []
    for c in df.columns:
        if c in id_cols:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols
