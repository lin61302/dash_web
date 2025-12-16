# rai_dash_app.py

from pathlib import Path
import pandas as pd
import numpy as np

import dash
from dash import Dash, dcc, html, Input, Output, dash_table
import plotly.express as px

# ---------- CONFIG ----------

DATA_PATH = Path("data") / "rai_monthly.parquet"

# Name of the normalized value column from your pipeline
VALUE_COL = "norm_count"

# Optional raw article counts; if you don't have this column,
# the app will quietly fall back to VALUE_COL for "totals".
RAW_COUNT_COL_CANDIDATES = ["article_count", "articles", "count"]

# ---------- LOAD DATA ----------

df = pd.read_parquet(DATA_PATH)

# Basic cleaning
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date")

# Column sanity checks (adapt if your names differ)
required_cols = {"date", "country", "source", "theme", "indicator", VALUE_COL}
missing = required_cols - set(df.columns)
if missing:
    raise ValueError(f"Missing columns in RAI data: {missing}")

# Determine which column to use for "article totals"
raw_count_col = None
for c in RAW_COUNT_COL_CANDIDATES:
    if c in df.columns:
        raw_count_col = c
        break
if raw_count_col is None:
    raw_count_col = VALUE_COL  # fallback

all_dates = sorted(df["date"].unique())
all_countries = sorted(df["country"].unique())
all_sources = sorted(df["source"].unique())
all_themes = sorted(df["theme"].unique())
all_indicators = sorted(df["indicator"].unique())

# Convenience: dropdown options
date_options = [
    {"label": d.strftime("%Y-%m"), "value": d.strftime("%Y-%m-%d")}
    for d in all_dates
]

country_options = [{"label": c, "value": c} for c in all_countries]
source_options = [{"label": s, "value": s} for s in all_sources]
theme_options = [{"label": t, "value": t} for t in all_themes]
indicator_options = [{"label": i, "value": i} for i in all_indicators]


def filter_by_dates(_df, start_str, end_str):
    """Filter df by inclusive date range given ISO strings."""
    if start_str is None and end_str is None:
        return _df
    start = pd.to_datetime(start_str) if start_str else all_dates[0]
    end = pd.to_datetime(end_str) if end_str else all_dates[-1]
    return _df.loc[(_df["date"] >= start) & (_df["date"] <= end)].copy()


# ---------- DASH APP ----------

app: Dash = dash.Dash(__name__)
server = app.server  # for gunicorn / production

app.title = "RAI Explorer (Dash)"

# --- Layout ---

controls_style = {
    "display": "flex",
    "flexWrap": "wrap",
    "gap": "1rem",
    "marginBottom": "1rem",
}

control_block_style = {"minWidth": "240px", "flex": "1 1 240px"}

app.layout = html.Div(
    style={
        "fontFamily": "system-ui, -apple-system, BlinkMacSystemFont, sans-serif",
        "padding": "1rem 2rem",
    },
    children=[
        html.H2("Resurgent Authoritarian Influence (RAI) Explorer – Dash version"),
        dcc.Tabs(
            id="rai-tabs",
            value="global",
            children=[
                # ----- TAB 1: GLOBAL VIEW -----
                dcc.Tab(
                    label="Global View",
                    value="global",
                    children=[
                        html.Br(),
                        html.Div(
                            style=controls_style,
                            children=[
                                html.Div(
                                    style=control_block_style,
                                    children=[
                                        html.Label("Start Date"),
                                        dcc.Dropdown(
                                            id="rai-global-start",
                                            options=date_options,
                                            value=date_options[0]["value"],
                                            clearable=False,
                                        ),
                                    ],
                                ),
                                html.Div(
                                    style=control_block_style,
                                    children=[
                                        html.Label("End Date"),
                                        dcc.Dropdown(
                                            id="rai-global-end",
                                            options=date_options,
                                            value=date_options[-1]["value"],
                                            clearable=False,
                                        ),
                                    ],
                                ),
                                html.Div(
                                    style=control_block_style,
                                    children=[
                                        html.Label("Countries"),
                                        dcc.Dropdown(
                                            id="rai-global-countries",
                                            options=country_options,
                                            value=[c for c in all_countries],
                                            multi=True,
                                        ),
                                    ],
                                ),
                            ],
                        ),
                        html.Div(
                            style={"display": "flex", "flexWrap": "wrap", "gap": "1rem"},
                            children=[
                                html.Div(
                                    style={"flex": "1 1 350px"},
                                    children=[
                                        html.H4("Influence levels"),
                                        dcc.Graph(
                                            id="rai-global-influence-levels",
                                            style={"height": "380px"},
                                        ),
                                    ],
                                ),
                                html.Div(
                                    style={"flex": "1 1 350px"},
                                    children=[
                                        html.H4("Russia–China influence share"),
                                        dcc.Graph(
                                            id="rai-global-rc-share",
                                            style={"height": "380px"},
                                        ),
                                    ],
                                ),
                            ],
                        ),
                        html.Br(),
                        html.Div(
                            style={"display": "flex", "flexWrap": "wrap", "gap": "1rem"},
                            children=[
                                html.Div(
                                    style={"flex": "1 1 350px"},
                                    children=[
                                        html.H4("Share of RAI influence by theme"),
                                        dcc.Graph(
                                            id="rai-global-theme-share",
                                            style={"height": "380px"},
                                        ),
                                    ],
                                ),
                                html.Div(
                                    style={"flex": "1 1 350px"},
                                    children=[
                                        html.H4("Theme–Indicator Reference"),
                                        dash_table.DataTable(
                                            id="rai-theme-indicator-table",
                                            columns=[
                                                {"name": "Theme", "id": "theme"},
                                                {"name": "Indicator", "id": "indicator"},
                                            ],
                                            page_size=10,
                                            style_table={"overflowX": "auto"},
                                            style_cell={"padding": "4px", "fontSize": 12},
                                        ),
                                    ],
                                ),
                            ],
                        ),
                    ],
                ),
                # ----- TAB 2: COUNTRY VIEW -----
                dcc.Tab(
                    label="Country View",
                    value="country",
                    children=[
                        html.Br(),
                        html.Div(
                            style=controls_style,
                            children=[
                                html.Div(
                                    style=control_block_style,
                                    children=[
                                        html.Label("Country"),
                                        dcc.Dropdown(
                                            id="rai-country-country",
                                            options=country_options,
                                            value=all_countries[0],
                                            clearable=False,
                                        ),
                                    ],
                                ),
                                html.Div(
                                    style=control_block_style,
                                    children=[
                                        html.Label("Start Date"),
                                        dcc.Dropdown(
                                            id="rai-country-start",
                                            options=date_options,
                                            value=date_options[0]["value"],
                                            clearable=False,
                                        ),
                                    ],
                                ),
                                html.Div(
                                    style=control_block_style,
                                    children=[
                                        html.Label("End Date"),
                                        dcc.Dropdown(
                                            id="rai-country-end",
                                            options=date_options,
                                            value=date_options[-1]["value"],
                                            clearable=False,
                                        ),
                                    ],
                                ),
                            ],
                        ),
                        html.Div(
                            style={"display": "flex", "flexWrap": "wrap", "gap": "1rem"},
                            children=[
                                html.Div(
                                    style={"flex": "1 1 350px"},
                                    children=[
                                        html.H4("Levels of RAI influence by source"),
                                        dcc.Graph(
                                            id="rai-country-source-timeseries",
                                            style={"height": "380px"},
                                        ),
                                    ],
                                ),
                                html.Div(
                                    style={"flex": "1 1 350px"},
                                    children=[
                                        html.H4("Relative Russia–China influence"),
                                        dcc.Graph(
                                            id="rai-country-rc-share",
                                            style={"height": "380px"},
                                        ),
                                    ],
                                ),
                            ],
                        ),
                        html.Br(),
                        html.Div(
                            style={"flex": "1 1 350px"},
                            children=[
                                html.H4("Share of RAI influence by theme"),
                                dcc.Graph(
                                    id="rai-country-theme-share", style={"height": "380px"}
                                ),
                            ],
                        ),
                    ],
                ),
                # ----- TAB 3: COUNTRY INDICATORS -----
                dcc.Tab(
                    label="Country Indicators",
                    value="indicators",
                    children=[
                        html.Br(),
                        html.Div(
                            style=controls_style,
                            children=[
                                html.Div(
                                    style=control_block_style,
                                    children=[
                                        html.Label("Start Date"),
                                        dcc.Dropdown(
                                            id="rai-ind-start",
                                            options=date_options,
                                            value=date_options[0]["value"],
                                            clearable=False,
                                        ),
                                    ],
                                ),
                                html.Div(
                                    style=control_block_style,
                                    children=[
                                        html.Label("End Date"),
                                        dcc.Dropdown(
                                            id="rai-ind-end",
                                            options=date_options,
                                            value=date_options[-1]["value"],
                                            clearable=False,
                                        ),
                                    ],
                                ),
                                html.Div(
                                    style=control_block_style,
                                    children=[
                                        html.Label("Countries (comparison)"),
                                        dcc.Dropdown(
                                            id="rai-ind-countries-multi",
                                            options=country_options,
                                            value=all_countries[:5],
                                            multi=True,
                                        ),
                                    ],
                                ),
                                html.Div(
                                    style=control_block_style,
                                    children=[
                                        html.Label(
                                            "Single country (indicator breakdown)"
                                        ),
                                        dcc.Dropdown(
                                            id="rai-ind-country-single",
                                            options=country_options,
                                            value=all_countries[0],
                                            clearable=False,
                                        ),
                                    ],
                                ),
                            ],
                        ),
                        html.Div(
                            style={"marginBottom": "0.5rem"},
                            children=[
                                html.H4("Article total"),
                                html.Div(
                                    id="rai-ind-total-text",
                                    style={"fontWeight": "bold"},
                                ),
                            ],
                        ),
                        html.Div(
                            style={"display": "flex", "flexWrap": "wrap", "gap": "1rem"},
                            children=[
                                html.Div(
                                    style={"flex": "1 1 350px"},
                                    children=[
                                        html.H5(
                                            "Total number of (normalized) articles – comparison across countries"
                                        ),
                                        dcc.Graph(
                                            id="rai-ind-country-comparison",
                                            style={"height": "380px"},
                                        ),
                                    ],
                                ),
                                html.Div(
                                    style={"flex": "1 1 350px"},
                                    children=[
                                        html.H5(
                                            "Single-country view of influence article percentages by indicator"
                                        ),
                                        dcc.Graph(
                                            id="rai-ind-indicator-breakdown",
                                            style={"height": "380px"},
                                        ),
                                    ],
                                ),
                            ],
                        ),
                    ],
                ),
            ],
        ),
    ],
)

# ---------- CALLBACKS ----------

# Global view: influence levels
@app.callback(
    Output("rai-global-influence-levels", "figure"),
    Input("rai-global-start", "value"),
    Input("rai-global-end", "value"),
    Input("rai-global-countries", "value"),
)
def update_global_influence_levels(start_str, end_str, countries):
    if not countries:
        fig = px.bar()
        fig.add_annotation(
            text="Select at least one country.",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
        )
        return fig

    dff = filter_by_dates(df, start_str, end_str)
    dff = dff[dff["country"].isin(countries)]

    if dff.empty:
        fig = px.bar()
        fig.add_annotation(
            text="No data for this selection.",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
        )
        return fig

    agg = (
        dff.groupby("country", as_index=False)[VALUE_COL]
        .mean()
        .rename(columns={VALUE_COL: "avg_norm"})
    )

    # Triage into low/medium/high based on tertiles
    try:
        agg["influence_level"] = pd.qcut(
            agg["avg_norm"],
            q=3,
            labels=["Low", "Medium", "High"],
            duplicates="drop",
        )
    except ValueError:
        # Not enough distinct values – treat all as "Medium"
        agg["influence_level"] = "Medium"

    fig = px.bar(
        agg,
        x="country",
        y="avg_norm",
        color="influence_level",
        labels={"avg_norm": "Average normalized RAI reporting"},
    )
    fig.update_layout(
        xaxis_title="Country",
        yaxis_title="Average normalized RAI reporting",
        margin=dict(l=40, r=20, t=30, b=80),
    )
    return fig


# Global view: Russia–China share
@app.callback(
    Output("rai-global-rc-share", "figure"),
    Input("rai-global-start", "value"),
    Input("rai-global-end", "value"),
    Input("rai-global-countries", "value"),
)
def update_global_rc_share(start_str, end_str, countries):
    if not countries:
        fig = px.bar()
        return fig

    dff = filter_by_dates(df, start_str, end_str)
    dff = dff[dff["country"].isin(countries)]

    if dff.empty:
        fig = px.bar()
        fig.add_annotation(
            text="No data for this selection.",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
        )
        return fig

    agg = dff.groupby("source", as_index=False)[VALUE_COL].sum()

    fig = px.bar(
        agg,
        x="source",
        y=VALUE_COL,
        text_auto=".3f",
        labels={VALUE_COL: "Normalized RAI reporting"},
    )
    fig.update_layout(
        xaxis_title="Source of influence",
        yaxis_title="Normalized RAI reporting (sum over period)",
        margin=dict(l=40, r=20, t=30, b=60),
    )
    return fig


# Global view: theme share
@app.callback(
    Output("rai-global-theme-share", "figure"),
    Input("rai-global-start", "value"),
    Input("rai-global-end", "value"),
    Input("rai-global-countries", "value"),
)
def update_global_theme_share(start_str, end_str, countries):
    if not countries:
        return px.bar()

    dff = filter_by_dates(df, start_str, end_str)
    dff = dff[dff["country"].isin(countries)]

    if dff.empty:
        fig = px.bar()
        fig.add_annotation(
            text="No data for this selection.",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
        )
        return fig

    agg = dff.groupby("theme", as_index=False)[VALUE_COL].sum()
    fig = px.bar(
        agg,
        x="theme",
        y=VALUE_COL,
        labels={VALUE_COL: "Normalized RAI reporting"},
    )
    fig.update_layout(
        xaxis_title="Theme (tool of influence)",
        yaxis_title="Normalized RAI reporting (sum over period)",
        margin=dict(l=40, r=20, t=30, b=80),
    )
    return fig


# Global view: theme–indicator reference table
@app.callback(
    Output("rai-theme-indicator-table", "data"),
    Input("rai-tabs", "value"),
)
def update_theme_indicator_table(tab_value):
    # Static mapping: all unique theme/indicator combos
    dff = df[["theme", "indicator"]].drop_duplicates().sort_values(
        ["theme", "indicator"]
    )
    return dff.to_dict("records")


# Country view: source time series
@app.callback(
    Output("rai-country-source-timeseries", "figure"),
    Input("rai-country-country", "value"),
    Input("rai-country-start", "value"),
    Input("rai-country-end", "value"),
)
def update_country_source_timeseries(country, start_str, end_str):
    dff = filter_by_dates(df, start_str, end_str)
    dff = dff[dff["country"] == country]

    if dff.empty:
        fig = px.line()
        fig.add_annotation(
            text="No data for this country / period.",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
        )
        return fig

    agg = (
        dff.groupby(["date", "source"], as_index=False)[VALUE_COL]
        .sum()
        .rename(columns={VALUE_COL: "value"})
    )

    fig = px.line(
        agg,
        x="date",
        y="value",
        color="source",
        labels={"value": "Normalized RAI reporting"},
    )
    fig.update_layout(
        xaxis_title="Month",
        yaxis_title="Normalized RAI reporting",
        hovermode="x unified",
        margin=dict(l=40, r=20, t=30, b=40),
    )
    return fig


# Country view: RC share for country
@app.callback(
    Output("rai-country-rc-share", "figure"),
    Input("rai-country-country", "value"),
    Input("rai-country-start", "value"),
    Input("rai-country-end", "value"),
)
def update_country_rc_share(country, start_str, end_str):
    dff = filter_by_dates(df, start_str, end_str)
    dff = dff[dff["country"] == country]

    if dff.empty:
        fig = px.bar()
        return fig

    agg = dff.groupby("source", as_index=False)[VALUE_COL].sum()

    fig = px.pie(
        agg,
        names="source",
        values=VALUE_COL,
        hole=0.3,
    )
    fig.update_layout(
        margin=dict(l=40, r=20, t=30, b=40),
    )
    return fig


# Country view: theme share for country
@app.callback(
    Output("rai-country-theme-share", "figure"),
    Input("rai-country-country", "value"),
    Input("rai-country-start", "value"),
    Input("rai-country-end", "value"),
)
def update_country_theme_share(country, start_str, end_str):
    dff = filter_by_dates(df, start_str, end_str)
    dff = dff[dff["country"] == country]

    if dff.empty:
        fig = px.bar()
        return fig

    agg = dff.groupby("theme", as_index=False)[VALUE_COL].sum()

    fig = px.bar(
        agg,
        x="theme",
        y=VALUE_COL,
        labels={VALUE_COL: "Normalized RAI reporting"},
    )
    fig.update_layout(
        xaxis_title="Theme",
        yaxis_title="Normalized RAI reporting (sum over period)",
        margin=dict(l=40, r=20, t=30, b=80),
    )
    return fig


# Country indicators: total text + country comparison
@app.callback(
    Output("rai-ind-total-text", "children"),
    Output("rai-ind-country-comparison", "figure"),
    Input("rai-ind-start", "value"),
    Input("rai-ind-end", "value"),
    Input("rai-ind-countries-multi", "value"),
)
def update_country_indicator_totals(start_str, end_str, countries):
    if not countries:
        return "Select at least one country.", px.bar()

    dff = filter_by_dates(df, start_str, end_str)
    dff = dff[dff["country"].isin(countries)]

    if dff.empty:
        return "No data for this selection.", px.bar()

    total_val = dff[raw_count_col].sum()

    agg = (
        dff.groupby("country", as_index=False)[raw_count_col]
        .sum()
        .rename(columns={raw_count_col: "total"})
    )

    fig = px.bar(
        agg,
        x="country",
        y="total",
        labels={"total": f"Total ({raw_count_col})"},
    )
    fig.update_layout(
        xaxis_title="Country",
        yaxis_title=f"Total {raw_count_col} over period",
        margin=dict(l=40, r=20, t=30, b=80),
    )

    txt = f"Total {raw_count_col} across selected countries and period: {total_val:,.2f}"
    return txt, fig


# Country indicators: single-country indicator breakdown
@app.callback(
    Output("rai-ind-indicator-breakdown", "figure"),
    Input("rai-ind-start", "value"),
    Input("rai-ind-end", "value"),
    Input("rai-ind-country-single", "value"),
)
def update_indicator_breakdown(start_str, end_str, country):
    dff = filter_by_dates(df, start_str, end_str)
    dff = dff[dff["country"] == country]

    if dff.empty:
        fig = px.bar()
        fig.add_annotation(
            text="No data for this country / period.",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
        )
        return fig

    agg = dff.groupby("indicator", as_index=False)[VALUE_COL].sum()
    total = agg[VALUE_COL].sum()
    if total > 0:
        agg["pct"] = 100 * agg[VALUE_COL] / total
    else:
        agg["pct"] = 0

    fig = px.bar(
        agg.sort_values("pct", ascending=False),
        x="indicator",
        y="pct",
        labels={"pct": "Percent of normalized RAI reporting"},
    )
    fig.update_layout(
        xaxis_title="Indicator",
        yaxis_title="Share of normalized RAI reporting (%)",
        margin=dict(l=40, r=20, t=30, b=120),
    )
    return fig


if __name__ == "__main__":
    app.run_server(debug=True)
