from datetime import datetime
import json
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------- Page Config ----------
st.set_page_config(
    page_title="Yoga Quest - Analytics Dashboard",
    page_icon="🧘",
    layout="wide",
)

# Custom CSS Styling for sleek dark dashboard aesthetic
st.markdown(
    """
    <style>
    .main {
        background-color: #121212;
    }
    .stMetric {
        background-color: #1e1e1e;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #333333;
    }
    </style>
""",
    unsafe_allow_html=True,
)

st.title("🧘 Yoga Quest - Performance Analytics")
st.markdown(
    "Track your workout history, points earned, and posture level consistency."
)

# ---------- Load History Data ----------
HISTORY_FILE = "history.json"


def load_history():
    if not os.path.exists(HISTORY_FILE):
        return pd.DataFrame()
    try:
        with open(HISTORY_FILE, "r") as f:
            data = json.load(f)
        df = pd.DataFrame(data)
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df["date"] = df["timestamp"].dt.date
        return df
    except Exception as e:
        st.error(f"Error loading history: {e}")
        return pd.DataFrame()


df = load_history()

if df.empty:
    st.warning(
        "No workout history found yet! Complete a session in `app.py` to log"
        " your data to `history.json`."
    )
else:
    # ---------- KPI Summary Metrics ----------
    total_sessions = len(df)
    total_points = int(df["final_points"].sum())
    max_level_reached = int(df["max_level"].max())
    avg_points = int(df["final_points"].mean())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Sessions", total_sessions)
    col2.metric("Total Points", f"{total_points:,}")
    col3.metric("Highest Level Reached", f"Level {max_level_reached}")
    col4.metric("Avg Points / Session", avg_points)

    st.divider()

    # ---------- Charts Section ----------
    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("📈 Points Earned Over Time")
        fig_points = px.line(
            df,
            x="timestamp",
            y="final_points",
            markers=True,
            labels={"timestamp": "Session Date", "final_points": "Points"},
            title="Session Score Progression",
        )
        fig_points.update_traces(line_color="#00E676", marker_size=8)
        fig_points.update_layout(
            paper_bgcolor="#121212",
            plot_bgcolor="#1e1e1e",
            font_color="#ffffff",
        )
        st.plotly_chart(fig_points, use_container_width=True)

    with right_col:
        st.subheader("🎯 Max Level Reached per Session")
        fig_levels = px.bar(
            df,
            x="timestamp",
            y="max_level",
            labels={"timestamp": "Session Date", "max_level": "Max Level"},
            title="Highest Level Mastered",
            color="max_level",
            color_continuous_scale="Viridis",
        )
        fig_levels.update_layout(
            paper_bgcolor="#121212",
            plot_bgcolor="#1e1e1e",
            font_color="#ffffff",
        )
        st.plotly_chart(fig_levels, use_container_width=True)

    # ---------- Daily Points Aggregation ----------
    st.divider()
    st.subheader("📅 Daily Practice Summary")

    daily_df = (
        df.groupby("date")
        .agg(
            sessions=("final_points", "count"),
            points_earned=("final_points", "sum"),
            highest_level=("max_level", "max"),
        )
        .reset_index()
    )

    fig_daily = go.Figure(
        data=[
            go.Bar(
                x=daily_df["date"],
                y=daily_df["points_earned"],
                marker_color="#00BCD4",
            )
        ]
    )
    fig_daily.update_layout(
        title="Daily Accumulated Points",
        xaxis_title="Date",
        yaxis_title="Total Points",
        paper_bgcolor="#121212",
        plot_bgcolor="#1e1e1e",
        font_color="#ffffff",
    )
    st.plotly_chart(fig_daily, use_container_width=True)

    # ---------- Raw Data Table ----------
    with st.expander("📄 View Raw Session Logs"):
        st.dataframe(
            df.sort_values(by="timestamp", ascending=False),
            use_container_width=True,
        )