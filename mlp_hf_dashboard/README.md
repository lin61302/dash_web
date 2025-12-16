---
title: MLP DevLab Dashboards (Python)
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: "1.37.0"
app_file: app.py
pinned: false
---

# MLP DevLab Dashboards (Python)

This Streamlit Space replicates the core “explorer” functionality of the legacy Shiny dashboards:

- Civic Space explorer
- Foreign Influence (RAI) explorer
- Environmental Events (MLEED) explorer

## Data options

This app supports three ways to load data:

1. **Local folder** (best for development on your laptop)
   - Set env var `MLP_DATA_DIR` to the folder containing:
     - `full-civic-data.csv`
     - `full-rai-data.csv`
     - `full-mleed-data.csv`

2. **Bundled data in the Space repo**
   - Put the same files in `./data/` in this repository.

3. **Hugging Face dataset repo** (**recommended for production updates**)
   - Create a dataset repo (example: `DevLab-Duke/mlp-final-counts`)
   - Upload your CSV/Parquet files there.
   - Set `MLP_HF_DATASET_REPO` as a Space variable (or enter it in the sidebar).

> Streamlit Spaces run on port **8501** (default Streamlit port). Don’t override it in config.  
