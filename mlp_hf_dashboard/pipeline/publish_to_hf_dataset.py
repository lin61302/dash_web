
"""
Publish the latest "final-counts" files to a Hugging Face *dataset* repo.

Why a dataset repo?
- Your Space (dashboard) can stay stable.
- You can update data independently (upload new CSV/Parquet files).
- The dashboard can download the latest files at runtime.

Prereqs:
  pip install huggingface_hub
  huggingface-cli login   # or set HF_TOKEN in env

Create a dataset repo on the Hub first (web UI), e.g.:
  <your-org>/mlp-final-counts

Then run:

  python pipeline/publish_to_hf_dataset.py \
    --data-dir "/Users/zungrulin/Documents/GitHub/mlp-data-intro/data/final-counts" \
    --repo-id  "DevLab-Duke/mlp-final-counts"

If you already created Parquet files, they will be uploaded too.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from huggingface_hub import HfApi


TARGET_STEMS = [
    "full-civic-data",
    "full-rai-data",
    "full-mleed-data",
]


def collect_files(data_dir: Path) -> List[Path]:
    files: List[Path] = []
    for stem in TARGET_STEMS:
        csv = data_dir / f"{stem}.csv"
        if csv.exists():
            files.append(csv)
        pq = data_dir / f"{stem}.parquet"
        if pq.exists():
            files.append(pq)
    if not files:
        raise FileNotFoundError(f"No expected files found in {data_dir}")
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="Folder containing full-*-data.csv (and optionally .parquet)")
    parser.add_argument("--repo-id", required=True, help="HF dataset repo id, e.g. 'DevLab-Duke/mlp-final-counts'")
    parser.add_argument("--revision", default=None, help="Optional target revision/branch (default: main)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir).expanduser()
    repo_id = args.repo_id

    api = HfApi()
    files = collect_files(data_dir)

    for f in files:
        print(f"Uploading {f.name} ...")
        api.upload_file(
            path_or_fileobj=str(f),
            path_in_repo=f.name,
            repo_id=repo_id,
            repo_type="dataset",
            revision=args.revision,
            commit_message=f"Update {f.name}",
        )

    print("Upload complete.")


if __name__ == "__main__":
    main()
