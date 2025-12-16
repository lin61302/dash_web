
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from utils.data_loader import DataConfig, load_dataset, resolve_local_data_dir
from utils.schema import build_schema


st.set_page_config(
    page_title="MLP DevLab Dashboards (Python)",
    layout="wide",
)

st.title("MLP DevLab Dashboards (Python)")
st.caption("Local-first + Hugging Face hosting friendly (Streamlit)")

# -----------------------------
# Sidebar: data source config
# -----------------------------
st.sidebar.header("Data source")

mode = st.sidebar.radio(
    "Where should the app load data from?",
    options=["Local folder", "Bundled repo ./data", "Hugging Face dataset repo"],
    index=0,
)

cfg: DataConfig

if mode == "Local folder":
    default_dir = str(resolve_local_data_dir())
    data_dir = st.sidebar.text_input("Local data folder", value=default_dir)
    st.sidebar.caption("Expected files: full-civic-data.csv, full-rai-data.csv, full-mleed-data.csv")
    cfg = DataConfig(mode="local", local_data_dir=Path(data_dir))

elif mode == "Bundled repo ./data":
    st.sidebar.caption("Use this if you copied data files into ./data inside the app repo.")
    cfg = DataConfig(mode="repo", local_data_dir=None)

else:
    st.sidebar.caption("Recommended: store data in a HF *dataset* repo. The Space downloads the latest files on start.")
    hf_repo_id = st.sidebar.text_input("HF dataset repo_id", value=os.environ.get("MLP_HF_DATASET_REPO", ""))
    hf_revision = st.sidebar.text_input("HF revision (optional)", value=os.environ.get("MLP_HF_DATASET_REVISION", ""))
    cfg = DataConfig(mode="hf", hf_repo_id=hf_repo_id.strip() or None, hf_revision=hf_revision.strip() or None)

st.session_state["data_cfg"] = cfg

# Cache reset
if st.sidebar.button("🔄 Refresh data (clear cache)"):
    st.cache_data.clear()
    st.cache_resource.clear()
    st.success("Cache cleared. The next load will re-read (or re-download) the data.")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.markdown("### Quick tips")
st.sidebar.markdown(
    "- For local runs: set `MLP_DATA_DIR` to your folder, then `streamlit run app.py`.\n"
    "- For Spaces: either bundle data in `./data/` or set `MLP_HF_DATASET_REPO`.\n"
)

# -----------------------------
# Cached loaders
# -----------------------------
@st.cache_data(show_spinner=True)
def load_cached(cfg: DataConfig, dataset: str) -> pd.DataFrame:
    return load_dataset(cfg, dataset)


def dataset_summary(df: pd.DataFrame, dataset: str) -> None:
    schema = build_schema(df, dataset)
    cols = st.columns(4)
    cols[0].metric("Rows", f"{len(df):,}")
    cols[1].metric("Countries", f"{df['country'].nunique() if 'country' in df.columns else '—'}")
    cols[2].metric("Date min", str(df['date'].min().date()) if 'date' in df.columns and df['date'].notna().any() else "—")
    cols[3].metric("Date max", str(df['date'].max().date()) if 'date' in df.columns and df['date'].notna().any() else "—")

    st.write(
        f"**Base metrics:** {len(schema.base_cols)} | "
        f"**Normalized:** {len(schema.norm_cols)} | "
        f"**Shock flags:** {len(schema.shock_cols)}"
    )

    with st.expander("Show columns"):
        st.write(df.columns.tolist())


# -----------------------------
# Main content
# -----------------------------
st.markdown(
    """
This app is designed to replicate the **core explorer functionality** of your existing Shiny dashboards:

- pick a **country** (and **influencer** for RAI),
- choose one or more **event/metric types**,
- view **time-series** of counts or normalized values,
- optionally inspect **shock flags**,
- download filtered data.

Use the left sidebar to point the app at your data source.
"""
)

tabs = st.tabs(["Civic summary", "RAI summary", "MLEED summary"])

with tabs[0]:
    st.subheader("Civic")
    try:
        df = load_cached(cfg, "civic")
        dataset_summary(df, "civic")
    except Exception as e:
        st.error(f"Could not load civic data: {e}")

with tabs[1]:
    st.subheader("RAI (Foreign Influence)")
    try:
        df = load_cached(cfg, "rai")
        dataset_summary(df, "rai")
    except Exception as e:
        st.error(f"Could not load RAI data: {e}")

with tabs[2]:
    st.subheader("MLEED (Environmental Events)")
    try:
        df = load_cached(cfg, "mleed")
        dataset_summary(df, "mleed")
    except Exception as e:
        st.error(f"Could not load MLEED data: {e}")

st.info(
    "Use the pages in the sidebar navigation (Civic Explorer / RAI Explorer / MLEED Explorer). "
    "If you don’t see them, make sure the `pages/` folder is present."
)
