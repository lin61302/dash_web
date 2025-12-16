
from __future__ import annotations

import pandas as pd
import streamlit as st
import plotly.express as px

from utils.data_loader import DataConfig, load_dataset
from utils.schema import build_schema, pretty_label


st.set_page_config(page_title="MLEED Explorer", layout="wide")
st.title("Environmental Events (MLEED) Explorer")

cfg: DataConfig = st.session_state.get("data_cfg", DataConfig(mode="local"))

@st.cache_data(show_spinner=True)
def load_cached(cfg: DataConfig) -> pd.DataFrame:
    return load_dataset(cfg, "mleed")

try:
    df = load_cached(cfg)
except Exception as e:
    st.error(f"Could not load MLEED data: {e}")
    st.stop()

schema = build_schema(df, "mleed")

base_cols = [c for c in schema.base_cols if c != "-999"]
norm_cols = [c for c in schema.norm_cols if c.replace("Norm", "") != "-999"]

st.sidebar.header("MLEED Explorer controls")

mode = st.sidebar.radio(
    "Explorer mode",
    ["Country explorer", "Compare countries", "Snapshot (one month)"],
    index=0,
)

value_mode = st.sidebar.radio(
    "Value type",
    ["Counts", "Normalized (per article)", "Shock flags (0/1)"],
    index=1,
)

if value_mode == "Counts":
    metric_pool = base_cols
elif value_mode == "Normalized (per article)":
    metric_pool = norm_cols
else:
    metric_pool = schema.shock_cols

search = st.sidebar.text_input("Filter metrics (type to search)", value="")
if search.strip():
    metric_pool = [m for m in metric_pool if search.lower() in m.lower()]

# Date range
date_min = df["date"].min()
date_max = df["date"].max()
start, end = st.sidebar.slider(
    "Date range",
    min_value=date_min.to_pydatetime(),
    max_value=date_max.to_pydatetime(),
    value=(date_min.to_pydatetime(), date_max.to_pydatetime()),
    format="YYYY-MM",
)

scale = 1.0
if value_mode == "Normalized (per article)":
    scale = st.sidebar.selectbox("Scale normalized values by", options=[1, 100, 1000, 10000], index=2)
    st.sidebar.caption("Example: scale=1000 means 'events per 1,000 articles'.")

def filter_dates(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[(frame["date"] >= pd.to_datetime(start)) & (frame["date"] <= pd.to_datetime(end))].copy()

# ----------------------------
# Country explorer
# ----------------------------
if mode == "Country explorer":
    country = st.sidebar.selectbox("Country", sorted(df["country"].unique()))
    metrics = st.sidebar.multiselect(
        "Metrics to plot",
        options=metric_pool,
        default=metric_pool[:2] if len(metric_pool) >= 2 else metric_pool,
    )
    if not metrics:
        st.warning("Select at least one metric.")
        st.stop()

    dff = df[df["country"] == country].copy()
    dff = filter_dates(dff)

    long = dff[["date"] + metrics].melt("date", var_name="series", value_name="value")
    if value_mode == "Normalized (per article)":
        long["value"] = long["value"] * float(scale)
    long["series_label"] = long["series"].map(pretty_label)

    fig = px.line(long, x="date", y="value", color="series_label",
                  title=f"{country}: time series")
    fig.update_layout(legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        "Download filtered (wide) CSV",
        data=dff[["country", "date"] + metrics].to_csv(index=False).encode("utf-8"),
        file_name=f"mleed_{country}_{pd.to_datetime(start).date()}_{pd.to_datetime(end).date()}.csv",
        mime="text/csv",
    )

# ----------------------------
# Compare countries
# ----------------------------
elif mode == "Compare countries":
    metric = st.sidebar.selectbox("Metric", options=metric_pool)
    countries = st.sidebar.multiselect(
        "Countries",
        options=sorted(df["country"].unique()),
        default=sorted(df["country"].unique())[:5],
    )
    if not countries:
        st.warning("Select at least one country.")
        st.stop()

    dff = df[df["country"].isin(countries)].copy()
    dff = filter_dates(dff)

    out = dff[["country", "date", metric]].rename(columns={metric: "value"})
    if value_mode == "Normalized (per article)":
        out["value"] = out["value"] * float(scale)

    fig = px.line(out, x="date", y="value", color="country",
                  title=f"Compare countries: {pretty_label(metric)}")
    st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        "Download filtered CSV",
        data=out.to_csv(index=False).encode("utf-8"),
        file_name=f"mleed_compare_{metric}_{pd.to_datetime(start).date()}_{pd.to_datetime(end).date()}.csv",
        mime="text/csv",
    )

# ----------------------------
# Snapshot
# ----------------------------
else:
    metric = st.sidebar.selectbox("Metric", options=metric_pool)
    month = st.sidebar.selectbox(
        "Month",
        options=sorted(df["date"].dropna().dt.strftime("%Y-%m-%d").unique()),
        index=len(df["date"].dropna().unique()) - 1,
    )
    snap_date = pd.to_datetime(month)

    dff = df[df["date"] == snap_date].copy()
    dff = filter_dates(dff)
    if dff.empty:
        st.warning("No rows for that month (or outside selected date range).")
        st.stop()

    out = dff[["country", metric]].rename(columns={metric: "value"}).sort_values("value", ascending=False)
    if value_mode == "Normalized (per article)":
        out["value"] = out["value"] * float(scale)

    fig = px.bar(out, x="country", y="value", title=f"Snapshot: {pretty_label(metric)} on {snap_date.date()}")
    fig.update_layout(xaxis={"categoryorder": "total descending"})
    st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        "Download snapshot CSV",
        data=out.to_csv(index=False).encode("utf-8"),
        file_name=f"mleed_snapshot_{metric}_{snap_date.date()}.csv",
        mime="text/csv",
    )
