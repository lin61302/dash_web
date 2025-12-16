import json
from pathlib import Path

import dash
from dash import Dash, dcc, html, Input, Output
import pandas as pd
import plotly.express as px

# ---------- Paths & data loading ----------

DATA_DIR = Path("data")

# Normalized MLEED counts (see table above)
df = pd.read_parquet(DATA_DIR / "mleed_normalized.parquet")

# Ensure datetime type
df["date"] = pd.to_datetime(df["date"])

# Sort and build helpers
df = df.sort_values("date")
all_countries = sorted(df["country_name"].unique())
all_events = sorted(df["event_category"].unique())
all_dates = sorted(df["date"].unique())

# Map from slider index -> date
index_to_date = {i: d for i, d in enumerate(all_dates)}
date_to_index = {d: i for i, d in enumerate(all_dates)}

# Load pre-simplified Admin2 GeoJSON
with open(DATA_DIR / "mleed_admin2_simplified.geojson", "r") as f:
    admin2_geojson = json.load(f)

# ---------- Dash app setup ----------

app: Dash = dash.Dash(__name__)
server = app.server   # for Gunicorn / Render deployment

app.title = "MLEED Explorer"

app.layout = html.Div(
    style={"fontFamily": "system-ui, -apple-system, BlinkMacSystemFont, sans-serif",
           "padding": "1rem 2rem"},
    children=[
        html.H2("MLEED Environmental Event Explorer"),

        html.Div(
            style={"display": "flex", "gap": "1rem", "flexWrap": "wrap"},
            children=[
                html.Div(
                    style={"minWidth": "260px", "flex": "1 1 260px"},
                    children=[
                        html.Label("Country (multi-select)"),
                        dcc.Dropdown(
                            id="country-filter",
                            options=[{"label": c, "value": c} for c in all_countries],
                            value=all_countries[:3],
                            multi=True,
                            placeholder="Select one or more countries",
                        ),
                    ],
                ),
                html.Div(
                    style={"minWidth": "260px", "flex": "1 1 260px"},
                    children=[
                        html.Label("Event category"),
                        dcc.Dropdown(
                            id="event-filter",
                            options=[{"label": e, "value": e} for e in all_events],
                            value=[all_events[0]],
                            multi=True,
                            placeholder="Select one or more event categories",
                        ),
                    ],
                ),
            ],
        ),

        html.Br(),

        html.Div(
            style={"border": "1px solid #ddd", "padding": "1rem", "borderRadius": "8px"},
            children=[
                html.H4("Time series: normalized counts by month"),

                dcc.Graph(id="timeseries-graph", style={"height": "450px"}),
            ],
        ),

        html.Br(),

        html.Div(
            style={"border": "1px solid #ddd", "padding": "1rem", "borderRadius": "8px"},
            children=[
                html.H4("Global Admin2 map (MLEED)"),

                html.Div(
                    style={"marginBottom": "0.5rem"},
                    children=[
                        html.Label("Map month"),
                        dcc.Slider(
                            id="map-date-slider",
                            min=0,
                            max=len(all_dates) - 1,
                            step=1,
                            value=len(all_dates) - 1,  # latest by default
                            marks={
                                0: all_dates[0].strftime("%Y-%m"),
                                len(all_dates) - 1: all_dates[-1].strftime("%Y-%m"),
                            },
                            tooltip={"always_visible": False},
                        ),
                    ],
                ),

                dcc.Graph(id="mleed-map", style={"height": "550px"}),
            ],
        ),
    ],
)

# ---------- Callbacks ----------

@app.callback(
    Output("timeseries-graph", "figure"),
    Input("country-filter", "value"),
    Input("event-filter", "value"),
)
def update_timeseries(selected_countries, selected_events):
    if not selected_countries or not selected_events:
        # Empty selection -> empty figure with message
        fig = px.line()
        fig.update_layout(
            annotations=[dict(
                text="Select at least one country and one event.",
                x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False
            )]
        )
        return fig

    dff = df[
        df["country_name"].isin(selected_countries)
        & df["event_category"].isin(selected_events)
    ]

    # Aggregate over Admin2s if needed
    dff = (
        dff.groupby(["date", "country_name", "event_category"], as_index=False)
           .agg(norm_count=("norm_count", "sum"))
    )

    fig = px.line(
        dff,
        x="date",
        y="norm_count",
        color="country_name",
        line_dash="event_category",
        hover_data=["event_category"],
        labels={
            "date": "Month",
            "norm_count": "Normalized count",
            "country_name": "Country",
            "event_category": "Event",
        },
    )

    fig.update_layout(
        margin=dict(l=40, r=20, t=40, b=40),
        legend_title_text="Country / Event",
        hovermode="x unified",
    )
    return fig


@app.callback(
    Output("mleed-map", "figure"),
    Input("map-date-slider", "value"),
    Input("event-filter", "value"),
)
def update_map(date_index, selected_events):
    date = index_to_date.get(date_index, all_dates[-1])

    dff = df[df["date"] == date]
    if selected_events:
        dff = dff[dff["event_category"].isin(selected_events)]

    # Aggregate over event categories to one value per Admin2
    dff = (
        dff.groupby(["admin2_code", "admin2_name", "country_name"], as_index=False)
           .agg(norm_count=("norm_count", "sum"))
    )

    if dff.empty:
        fig = px.choropleth_mapbox()
        fig.update_layout(
            annotations=[dict(
                text="No data for this month / event selection.",
                x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False
            )]
        )
        return fig

    fig = px.choropleth_mapbox(
        dff,
        geojson=admin2_geojson,
        locations="admin2_code",
        color="norm_count",
        featureidkey="properties.admin2_code",  # must match your GeoJSON
        hover_name="admin2_name",
        hover_data={"country_name": True, "norm_count": True, "admin2_code": False},
        labels={"norm_count": "Normalized count"},
        color_continuous_scale="Viridis",
        mapbox_style="carto-positron",
        zoom=1,
        center={"lat": 20, "lon": 0},
        opacity=0.6,
    )

    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        coloraxis_colorbar=dict(title="Normalized count"),
    )
    return fig


if __name__ == "__main__":
    app.run_server(debug=True)
