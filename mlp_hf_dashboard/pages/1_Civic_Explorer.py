
from __future__ import annotations

import pandas as pd
import streamlit as st
import plotly.express as px

from utils.data_loader import DataConfig, load_dataset
from utils.schema import build_schema, pretty_label


st.set_page_config(page_title="Civic Explorer", layout="wide")
st.title("Civic Data Explorer")

cfg: DataConfig = st.session_state.get("data_cfg", DataConfig(mode="local"))

@st.cache_data(show_spinner=True)
def load_cached(cfg: DataConfig) -> pd.DataFrame:
    return load_dataset(cfg, "civic")

try:
    df = load_cached(cfg)
except Exception as e:
    st.error(f"Could not load civic data: {e}")
    st.stop()

schema = build_schema(df, "civic")

# Clean up: hide "-999" by default
DEFAULT_HIDE = {"-999", "cs_999"}
base_cols = [c for c in schema.base_cols if c not in DEFAULT_HIDE]
norm_cols = [c for c in schema.norm_cols if c.replace("Norm", "") not in DEFAULT_HIDE]

# ----------------------------
# Controls
# ----------------------------
st.sidebar.header("Civic Explorer controls")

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

# ----------------------------
# Helpers
# ----------------------------
def filter_dates(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame[(frame["date"] >= pd.to_datetime(start)) & (frame["date"] <= pd.to_datetime(end))].copy()
    return out

def metric_to_shock_col(metric: str) -> str | None:
    """
    Find a shock flag column for a selected metric.
    civic sometimes has both *NormShock and *_normShock variants.
    """
    if metric.endswith("Norm"):
        base = metric[:-4]
    elif metric.endswith("NormShock"):
        base = metric[:-9]
    elif metric.endswith("_normShock"):
        base = metric[:-9]
    else:
        base = metric

    candidates = [
        f"{base}NormShock",
        f"{base}_normShock",
        f"{metric}NormShock",
        f"{metric}_normShock",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    return None

# ----------------------------
# Mode: Country explorer
# ----------------------------
if mode == "Country explorer":
    country = st.sidebar.selectbox("Country", sorted(df["country"].unique()))
    st.subheader(f"{country}")

    metrics = st.sidebar.multiselect(
        "Metrics to plot",
        options=metric_pool,
        default=metric_pool[:2] if len(metric_pool) >= 2 else metric_pool,
    )

    dff = df[df["country"] == country].copy()
    dff = filter_dates(dff)

    if not metrics:
        st.warning("Select at least one metric.")
        st.stop()

    # Build long data
    long = dff[["date"] + metrics].melt("date", var_name="series", value_name="value")
    if value_mode == "Normalized (per article)":
        long["value"] = long["value"] * float(scale)

    long["series_label"] = long["series"].map(pretty_label)

    fig = px.line(
        long,
        x="date",
        y="value",
        color="series_label",
        title="Time series",
    )
    fig.update_layout(legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)

    # Shock table (optional)
    with st.expander("Shock months for selected metrics"):
        shock_rows = []
        for m in metrics:
            shock_col = metric_to_shock_col(m)
            if shock_col is None:
                continue
            sub = dff.loc[dff[shock_col] > 0, ["date", shock_col]].copy()
            if sub.empty:
                continue
            for dt in sub["date"].dt.strftime("%Y-%m-%d").tolist():
                shock_rows.append({"metric": pretty_label(m), "shock_col": shock_col, "date": dt})
        if shock_rows:
            st.dataframe(pd.DataFrame(shock_rows).drop_duplicates().sort_values(["metric", "date"]))
        else:
            st.write("No shock flags found (or none triggered in the selected date range).")

    # Download
    st.download_button(
        "Download filtered (wide) CSV",
        data=dff[["country", "date"] + metrics].to_csv(index=False).encode("utf-8"),
        file_name=f"civic_{country}_{pd.to_datetime(start).date()}_{pd.to_datetime(end).date()}.csv",
        mime="text/csv",
    )

# ----------------------------
# Mode: Compare countries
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

    long = dff[["country", "date", metric]].rename(columns={metric: "value"})
    if value_mode == "Normalized (per article)":
        long["value"] = long["value"] * float(scale)

    fig = px.line(
        long,
        x="date",
        y="value",
        color="country",
        title=f"Compare countries: {pretty_label(metric)}",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        "Download filtered CSV",
        data=long.to_csv(index=False).encode("utf-8"),
        file_name=f"civic_compare_{metric}_{pd.to_datetime(start).date()}_{pd.to_datetime(end).date()}.csv",
        mime="text/csv",
    )

# ----------------------------
# Mode: Snapshot
# ----------------------------
else:
    metric = st.sidebar.selectbox("Metric", options=metric_pool)
    # pick one month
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
        file_name=f"civic_snapshot_{metric}_{snap_date.date()}.csv",
        mime="text/csv",
    )
