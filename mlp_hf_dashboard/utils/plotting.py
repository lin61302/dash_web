
from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.express as px


def timeseries(
    df_long: pd.DataFrame,
    x: str = "date",
    y: str = "value",
    color: str = "series",
    title: Optional[str] = None,
    hover_data: Optional[list] = None,
):
    if df_long.empty:
        fig = px.line()
        fig.update_layout(title=title or "No data (check filters)")
        return fig
    fig = px.line(
        df_long,
        x=x,
        y=y,
        color=color,
        markers=False,
        hover_data=hover_data,
        title=title,
    )
    fig.update_layout(legend_title_text="")
    return fig


def bar_snapshot(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: Optional[str] = None,
):
    if df.empty:
        fig = px.bar()
        fig.update_layout(title=title or "No data")
        return fig
    fig = px.bar(df, x=x, y=y, title=title)
    return fig
