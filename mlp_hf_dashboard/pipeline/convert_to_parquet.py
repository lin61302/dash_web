
"""
Convert the "final-counts" CSVs into Parquet for faster loading in dashboards.

Local example:
  python pipeline/convert_to_parquet.py \
    --data-dir "/Users/zungrulin/Documents/GitHub/mlp-data-intro/data/final-counts" \
    --out-dir  "/Users/zungrulin/Documents/GitHub/mlp-data-intro/data/final-counts"

This will create:
  full-civic-data.parquet
  full-rai-data.parquet
  full-mleed-data.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


FILES = [
    "full-civic-data.csv",
    "full-rai-data.csv",
    "full-mleed-data.csv",
]


def convert_one(csv_path: Path, out_dir: Path) -> Path:
    df = pd.read_csv(csv_path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    out_path = out_dir / (csv_path.stem + ".parquet")
    df.to_parquet(out_path, index=False)
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="Folder containing the full-*-data.csv files")
    parser.add_argument("--out-dir", required=False, help="Where to write Parquet files (default: same as data-dir)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir).expanduser()
    out_dir = Path(args.out_dir).expanduser() if args.out_dir else data_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for fname in FILES:
        csv_path = data_dir / fname
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing {csv_path}")
        out_path = convert_one(csv_path, out_dir)
        print(f"Wrote {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
