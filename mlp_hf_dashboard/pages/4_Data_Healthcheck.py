
from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.data_loader import DataConfig, load_dataset
from utils.schema import build_schema


st.set_page_config(page_title="Data Healthcheck", layout="wide")
st.title("Data Healthcheck")
st.caption("Quick sanity checks so broken updates are caught before publishing.")

cfg: DataConfig = st.session_state.get("data_cfg", DataConfig(mode="local"))

@st.cache_data(show_spinner=True)
def load_all(cfg: DataConfig):
    civic = load_dataset(cfg, "civic")
    rai = load_dataset(cfg, "rai")
    mleed = load_dataset(cfg, "mleed")
    return civic, rai, mleed

try:
    civic, rai, mleed = load_all(cfg)
except Exception as e:
    st.error(f"Could not load data: {e}")
    st.stop()

def summary(df: pd.DataFrame, name: str):
    st.subheader(name)
    schema = build_schema(df, name)
    cols = st.columns(4)
    cols[0].metric("Rows", f"{len(df):,}")
    cols[1].metric("Countries", f"{df['country'].nunique() if 'country' in df.columns else '—'}")
    cols[2].metric("Min date", str(df['date'].min().date()) if 'date' in df.columns else "—")
    cols[3].metric("Max date", str(df['date'].max().date()) if 'date' in df.columns else "—")

    # duplicates
    key_cols = [c for c in schema.id_cols if c in df.columns]
    if key_cols:
        dup = df.duplicated(key_cols).sum()
        st.write(f"Duplicate keys on {key_cols}: **{dup:,}**")
    missing_dates = df["date"].isna().sum() if "date" in df.columns else 0
    if missing_dates:
        st.warning(f"{missing_dates} rows have missing/invalid dates.")

    with st.expander("Schema details"):
        st.write({
            "id_cols": schema.id_cols,
            "total_cols": schema.total_cols,
            "base_cols": len(schema.base_cols),
            "norm_cols": len(schema.norm_cols),
            "shock_cols": len(schema.shock_cols),
        })

summary(civic, "civic")
summary(rai, "rai")
summary(mleed, "mleed")

st.markdown("---")
st.subheader("Cross-dataset consistency")
civic_c = set(civic["country"].unique())
rai_c = set(rai["country"].unique())
mleed_c = set(mleed["country"].unique())

col1, col2, col3 = st.columns(3)
col1.write(f"Civic countries: **{len(civic_c)}**")
col2.write(f"RAI countries: **{len(rai_c)}**")
col3.write(f"MLEED countries: **{len(mleed_c)}**")

st.write("Countries in Civic but not RAI:", sorted(list(civic_c - rai_c))[:50])
st.write("Countries in RAI but not Civic:", sorted(list(rai_c - civic_c))[:50])
st.write("Countries in MLEED (subset):", sorted(list(mleed_c))[:50])
