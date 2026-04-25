import streamlit as st
import pandas as pd
import folium
from folium.plugins import MarkerCluster, Draw
import plotly.graph_objs as go
import plotly.express as px
from constants import BACKEND_URL, DATA_TABLES

# ---------- CREATE MAP FUNCTION ----------
@st.cache_data
def create_map(stations, user_points):
    m = folium.Map(location=[52.52, 13.405], zoom_start=12, tiles="OpenStreetMap")

    # --- Stations layer with MarkerCluster ---
    stations_layer = folium.FeatureGroup(name="Stations", show=True)
    marker_cluster = MarkerCluster().add_to(stations_layer)
    for s in stations:
        popup_text = f"<b>{s['name']}</b><br>Lat: {s['lat']:.5f}<br>Lon: {s['lon']:.5f}"
        popup = folium.Popup(popup_text, max_width=300)
        marker=folium.Marker([s["lat"], s["lon"]], popup=popup, tooltip=s["name"],
                    icon=folium.Icon(color="blue", icon="info-sign"))
        # Add custom click handler
        marker.add_to(marker_cluster)
    stations_layer.add_to(m)

    # --- User-added points layer ---
    user_layer = folium.FeatureGroup(name="User Points", show=True)
    for p in user_points:
        popup_text = f"<b>{p['name']}</b><br>Lat: {p['lat']:.5f}<br>Lon: {p['lon']:.5f}"
        popup = folium.Popup(popup_text, max_width=300)
        folium.Marker([p["lat"], p["lon"]], popup=popup,
                    icon=folium.Icon(color="purple", icon="star")).add_to(user_layer)
    user_layer.add_to(m)

    folium.LayerControl().add_to(m)

    draw = Draw(
    draw_options={"polyline": False, "polygon": False, "circle": False, "rectangle": False, "circlemarker": False, "marker": True},
    edit_options={"edit": True}
    )
    m.add_child(draw)
    return m    

@st.cache_data
def plot_abs_gw_history(df, choice,station_height=None):
    # Get min/max for Y axis
    y_min = df["value"].min()
    y_max = df["value"].max()

    # Expand min/max to include station height
    if station_height is not None:
        y_min = min(y_min, station_height)
        y_max = max(y_max, station_height)

    mean_gwl = df["value"].mean()
    mean_gwl_str = f"{mean_gwl:.2f} m" if not pd.isna(mean_gwl) else "N/A"
    fig = px.line(df, y="value", x=df["date"],
                title=f"Groundwater History — Station {int(choice)}, Mean GWL = {mean_gwl_str}",)

    # Set Y-axis range
    fig.update_yaxes(range=[y_min, y_max])
    # Add station height as horizontal line (if provided)
    if station_height is not None:
        fig.add_hline(
            y=station_height,
            line_dash="solid",  # solid line
            line_color="red",
            line_width=2,  # thickness
            annotation_text=f"Station Height = {station_height}",
            annotation_position="bottom left"
        )
    return fig



@st.cache_data
def create_obs_pred_fig(obs_df, pred_df, y_range=None, title="Observations vs Predictions", station_height=None):
    """
    Plot observations and predictions in different colors in Streamlit.
    Includes 90% confidence interval shading and optional flood-risk reference line.
    """
    fig = go.Figure()

    # Observations trace (past)
    fig.add_trace(
        go.Scatter(
            x=obs_df["date"],
            y=obs_df["value"],
            mode="lines",
            name="Observations",
            line=dict(color="royalblue"),
        )
    )

    # CI shading (upper then lower, filled area)
    if "value_upper" in pred_df.columns and "value_lower" in pred_df.columns:
        ci_upper = pred_df["value_upper"].fillna(pred_df["value"]).infer_objects(copy=False)
        ci_lower = pred_df["value_lower"].fillna(pred_df["value"]).infer_objects(copy=False)
        fig.add_trace(
            go.Scatter(
                x=pd.concat([pred_df["date"], pred_df["date"][::-1]]),
                y=pd.concat([ci_upper, ci_lower[::-1]]),
                fill="toself",
                fillcolor="rgba(255,100,100,0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                name="90% CI",
                showlegend=True,
                hoverinfo="skip",
            )
        )

    # Predictions trace (future)
    fig.add_trace(
        go.Scatter(
            x=pred_df["date"],
            y=pred_df["value"],
            mode="lines+markers",
            name="Predictions",
            line=dict(color="crimson", dash="dash"),
            marker=dict(size=5),
        )
    )

    # Flood risk reference line
    if station_height is not None:
        fig.add_hline(
            y=station_height,
            line_dash="solid",
            line_color="orange",
            line_width=2,
            annotation_text=f"⚠️ Station height {station_height:.2f} m",
            annotation_position="bottom right",
        )

    if y_range:
        fig.update_yaxes(range=y_range)

    fig.update_layout(
        xaxis=dict(
            rangeselector=dict(
                buttons=list(
                    [
                        dict(count=1, label="1m", step="month", stepmode="backward"),
                        dict(count=3, label="3m", step="month", stepmode="backward"),
                        dict(count=6, label="6m", step="month", stepmode="backward"),
                        dict(step="all", label="All"),
                    ]
                )
            ),
            rangeslider=dict(visible=True, thickness=0.15),
            type="date",
        ),
        title=title,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    return fig

@st.cache_data
def plot_multiple_stations(obs_df, pred_df, points, start_date=None, end_date=None, y_range=None, title="Observations vs Predictions", height=600):
    """
    Plot multiple stations with observations and predictions in different colors.

    Parameters
    ----------
    obs_df : pd.DataFrame
        Must have 'station_id', 'timestamp', 'value'.
    pred_df : pd.DataFrame
        Must have 'station_id', 'timestamp', 'value'.
    y_range : tuple (min, max), optional
        Y-axis range to fix. If None, auto-scale.
    title : str
        Chart title.
    """
    obs_df = obs_df.copy()
    pred_df = pred_df.copy()

    obs_df["date"] = pd.to_datetime(obs_df["date"])
    pred_df["date"] = pd.to_datetime(pred_df["date"])
    fig = go.Figure()

    has_ci = "value_lower" in pred_df.columns and "value_upper" in pred_df.columns

    stations = obs_df["station"].unique()

    for station in stations:
        obs_station = obs_df[obs_df["station"] == station].copy()
        pred_station = pred_df[pred_df["station"] == station].copy()

        obs_mean = obs_station["value"].mean()
        obs_station["value"] = obs_station["value"] - obs_mean
        pred_station["value"] = pred_station["value"] - obs_mean

        user_pointname = points[points["Closest Station ID"] == int(station)]["name"].values[0]

        # CI shading
        if has_ci and not pred_station.empty:
            ci_upper = pred_station["value_upper"].fillna(pred_station["value"]).infer_objects(copy=False) - obs_mean
            ci_lower = pred_station["value_lower"].fillna(pred_station["value"]).infer_objects(copy=False) - obs_mean
            fig.add_trace(
                go.Scatter(
                    x=pd.concat([pred_station["date"], pred_station["date"][::-1]]),
                    y=pd.concat([ci_upper, ci_lower[::-1]]),
                    fill="toself",
                    fillcolor="rgba(255,100,100,0.12)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name=f"{user_pointname} 90% CI",
                    legendgroup=f"{station}",
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

        # Observations
        fig.add_trace(
            go.Scatter(
                x=obs_station["date"],
                y=obs_station["value"],
                mode="lines",
                name=f"{user_pointname} (Station {station})",
                line=dict(color=None),
                legendgroup=f"{station}",
            )
        )

        # Predictions
        fig.add_trace(
            go.Scatter(
                x=pred_station["date"],
                y=pred_station["value"],
                mode="lines+markers",
                name=f"{station} - Pred",
                line=dict(dash="dot", color=None),
                marker=dict(size=4),
                legendgroup=f"{station}",
                showlegend=False,
            )
        )

    # --- decide default x-axis range from data ---
    if end_date is None:
        end_date = max(obs_df["date"].max(), pred_df["date"].max())
    if start_date is None:
        start_date = end_date - pd.DateOffset(days=45)

    if y_range:
        fig.update_yaxes(range=y_range)

    fig.update_layout(
        height=height,
        xaxis=dict(
            rangeselector=dict(
                buttons=list(
                    [
                        dict(count=1, label="1m", step="month", stepmode="backward"),
                        dict(count=3, label="3m", step="month", stepmode="backward"),
                        dict(count=6, label="6m", step="month", stepmode="backward"),
                        dict(step="all", label="All"),
                    ]
                )
            ),
            rangeslider=dict(
            visible=True,
            thickness=0.15,
            bgcolor="rgba(200,200,200,0.4)",  # light gray transparent
            bordercolor="rgba(0,0,0,0.1)",    # faint border
            ),
            type="date",
            tickformat="%Y-%m-%d",  # ✅ date format yyyy-mm-dd
            showgrid=True,           # ✅ x-axis grid lines
            gridcolor="LightGray",   # grid color
            gridwidth=1,             # grid line width
            range=[start_date, end_date],  # 👈 default view = last month
        ),
        yaxis=dict(
            title="Relative GW level [m]",
            showgrid=True,           # ✅ y-axis grid lines
            gridcolor="LightGray",
            gridwidth=1,

        ),
        title=title,
    )
    return fig


# ---------------------------------------------------------------------------
# Flood risk helpers
# ---------------------------------------------------------------------------

_RISK_COLORS = {
    "low": ("#2ecc71", "🟢"),
    "medium": ("#f39c12", "🟡"),
    "high": ("#e67e22", "🟠"),
    "critical": ("#e74c3c", "🔴"),
}


def create_risk_badge(risk_level: str, margin_m: float | None = None) -> str:
    """Return an HTML badge string for a flood risk level.

    Parameters
    ----------
    risk_level : str
        One of 'low', 'medium', 'high', 'critical'.
    margin_m : float or None
        Distance between predicted GW peak and station height in metres.
    """
    color, emoji = _RISK_COLORS.get(risk_level.lower(), ("#95a5a6", "⚪"))
    label = risk_level.upper()
    margin_str = f" (margin: {margin_m:+.2f} m)" if margin_m is not None else ""
    return (
        f'<span style="background:{color};color:white;padding:4px 10px;'
        f'border-radius:8px;font-weight:bold;">{emoji} {label}{margin_str}</span>'
    )


# ---------------------------------------------------------------------------
# Feature importance chart
# ---------------------------------------------------------------------------

def create_feature_importance_fig(importances: list, station_id: int) -> "go.Figure":
    """Return a horizontal bar chart of XGBoost feature importances.

    Parameters
    ----------
    importances : list of dict
        Each dict must have 'feature' (str) and 'importance' (float), sorted descending.
    station_id : int
        Used in the chart title.
    """
    if not importances:
        return go.Figure()

    features = [d["feature"] for d in importances]
    values = [d["importance"] for d in importances]

    # Map feature names to readable labels
    _LABEL_MAP = {
        "gw_lag_1": "GW lag 1d",
        "gw_lag_2": "GW lag 2d",
        "gw_lag_3": "GW lag 3d",
        "gw_lag_4": "GW lag 4d",
        "prcp_sum_14": "Precip 14d sum",
        "prcp_sum_30": "Precip 30d sum",
        "month": "Month (seasonality)",
    }
    labels = [_LABEL_MAP.get(f, f) for f in features]

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker=dict(
            color=values,
            colorscale="Blues",
            showscale=False,
        ),
        text=[f"{v:.3f}" for v in values],
        textposition="outside",
    ))
    fig.update_layout(
        title=f"Feature Importance — Station {station_id}",
        xaxis=dict(title="Mean importance (avg over 7-day horizon)"),
        yaxis=dict(autorange="reversed"),
        height=320,
        margin=dict(l=140, r=40, t=50, b=40),
    )
    return fig

