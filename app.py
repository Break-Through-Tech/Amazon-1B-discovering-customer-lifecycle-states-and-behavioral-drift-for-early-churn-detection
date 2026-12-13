from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_data import RISK_LEVELS, load_scores
from customer_detail import render_customer


st.set_page_config(page_title="Retention monitor · Online Retail II", page_icon="📊", layout="wide")
get_scores = st.cache_data(show_spinner="Loading customer snapshots…")(load_scores)

OVERVIEW = "Overview"
EXPLORER = "Customer explorer"
RISK_COLORS = {"High": "#AA5C41", "Medium": "#D6AA58", "Low": "#739D81"}


def risk_mix(held_out: pd.DataFrame, month: pd.Timestamp) -> go.Figure:
    history = held_out.loc[held_out["CustomerMonth"].le(month)]
    counts = (
        history.groupby(["CustomerMonth", "risk_level"]).size()
        .unstack(fill_value=0).reindex(columns=RISK_LEVELS, fill_value=0).sort_index()
    )
    labels = counts.index.strftime("%b %Y").tolist()
    totals = counts.sum(axis=1)
    fig = go.Figure()
    for level in RISK_LEVELS:
        fig.add_bar(
            name=level, x=labels, y=counts[level].tolist(),
            marker_color=RISK_COLORS[level],
            customdata=(counts[level] / totals).tolist(),
            hovertemplate=f"{level} risk · %{{x}}<br>%{{y:,}} customers (%{{customdata:.1%}})<extra></extra>",
        )
    fig.update_layout(
        template="plotly_white", height=228, barmode="stack", bargap=.45,
        margin=dict(l=0, r=0, t=3, b=0), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#465c50", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, traceorder="normal"),
        xaxis=dict(type="category", fixedrange=True, showgrid=False),
        yaxis=dict(rangemode="tozero", gridcolor="#e4e9e1", fixedrange=True, nticks=5),
    )
    return fig


def snapshot_metrics(snapshot: pd.DataFrame) -> None:
    size = len(snapshot)
    flagged = int(snapshot["flagged"].sum())
    median = snapshot["churn_probability"].median()
    month_label = snapshot["CustomerMonth"].iloc[0].strftime("%B %Y")
    metrics = [
        ("Customers scored", f"{size:,}", month_label),
        ("Flagged for review", f"{flagged:,}", f"{flagged / size:.1%} scored 50% or higher"),
        ("Median churn risk", f"{median:.1%}", "Across customers in this snapshot"),
    ]
    cards = "".join(
        f'<div class="snapshot-metric"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>'
        for label, value, note in metrics
    )
    st.html(f'<section class="snapshot-metrics" aria-label="Monthly totals">{cards}</section>')


def panel_header(title: str, description: str) -> None:
    st.html(f'<h2 class="panel-title">{title}</h2><p class="panel-subtitle">{description}</p>')


def open_selected_customer(table_key: str, customer_ids: list[int]) -> None:
    rows = st.session_state[table_key]["selection"]["rows"]
    if rows:
        st.session_state["active_customer"] = customer_ids[rows[0]]
        st.session_state["page"] = EXPLORER


def directory(snapshot: pd.DataFrame, month: pd.Timestamp) -> None:
    st.subheader("Customer directory", anchor=False)
    risk_col, state_col = st.columns(2)
    risk = risk_col.selectbox("Risk level", ["All risk levels", *RISK_LEVELS], key="directory_risk")
    states = sorted(snapshot["lifecycle_state"].unique())
    state = state_col.selectbox("Lifecycle state", ["All lifecycle states", *states], key="directory_state")
    rows = snapshot
    if risk != "All risk levels":
        rows = rows.loc[rows["risk_level"].eq(risk)]
    if state != "All lifecycle states":
        rows = rows.loc[rows["lifecycle_state"].eq(state)]
    if rows.empty:
        st.info("No customers match these filters for this month.")
        return

    rows = rows.sort_values(["churn_probability", "Customer ID"], ascending=[False, True]).reset_index(drop=True)
    st.caption(f"{len(rows):,} customers · Select a row to open the customer’s history.")
    columns = ["Customer ID", "risk_level", "lifecycle_state", "days_since_last_purchase", "order_count_90d"]
    display = rows[columns].copy()
    # Match the saved summaries' rounding at the 50% and 70% boundaries.
    display.insert(1, "score", np.floor(rows["churn_probability"].astype(float) * 1000) / 10)
    table_key = f"directory-{month:%Y-%m}-{risk}-{state}"
    st.dataframe(
        display, key=table_key, width="stretch", hide_index=True,
        height=min(400, 38 + 36 * len(rows)), selection_mode="single-row",
        on_select=lambda: open_selected_customer(table_key, rows["Customer ID"].tolist()),
        column_config={
            "Customer ID": st.column_config.NumberColumn("Customer ID", format="%d"),
            "score": st.column_config.ProgressColumn("Churn risk", format="%.1f%%", min_value=0, max_value=100),
            "risk_level": "Risk level", "lifecycle_state": "Lifecycle state",
            "days_since_last_purchase": st.column_config.NumberColumn("Days since purchase", format="%d"),
            "order_count_90d": st.column_config.NumberColumn("Orders (90 days)", format="%d"),
        },
    )


def overview(held_out: pd.DataFrame, snapshot: pd.DataFrame, month: pd.Timestamp) -> None:
    st.title("Customer risk overview", anchor=False)
    st.write("Estimated likelihood that a customer makes no purchase in the 90 days after month-end.")
    snapshot_metrics(snapshot)
    trend, lifecycle = st.columns([1.3, 1])
    with trend.container(border=True):
        panel_header("Risk levels over time", "Customers by risk level in each held-out month")
        st.plotly_chart(risk_mix(held_out, month), width="stretch", theme=None, config={"displayModeBar": False})
    with lifecycle.container(border=True):
        panel_header("Lifecycle states", f"Share of customers in {month:%B %Y}")
        bars = []
        for state, count in snapshot["lifecycle_state"].value_counts().items():
            share = count / len(snapshot)
            bars.append(
                f'<div class="lifecycle-row"><div class="lifecycle-label"><span>{escape(state)}</span>'
                f'<span>{count:,} · <strong>{share:.1%}</strong></span></div>'
                f'<div class="track"><span style="width:{share:.3%}"></span></div></div>'
            )
        st.html("".join(bars))
    directory(snapshot, month)
    with st.expander("How to read the scores"):
        st.write(
            "The XGBoost model uses purchase activity and changes in behavior. Low risk is below 50%, "
            "Medium is 50% to below 70%, and High is 70% or above. Both Medium and High trigger a flag."
        )
        st.write(
            "The overview covers the five held-out months from April through August 2011. "
            "Each month counts every known customer once, including customers with no recent purchases. "
            "Lifecycle states describe buying patterns identified by K-Means."
        )


def explorer(scores: pd.DataFrame, snapshot: pd.DataFrame, month: pd.Timestamp) -> None:
    customer_ids = sorted(snapshot["Customer ID"].unique().tolist())
    previous = st.session_state.get("active_customer")
    if previous in customer_ids:
        default = previous
    else:
        default = int(snapshot.nlargest(1, "churn_probability")["Customer ID"].iloc[0])
        if previous is not None:
            st.info(f"Customer {previous} has no snapshot in {month:%B %Y}. Showing customer {default}.")
    picker, _ = st.columns([1, 2])
    customer = picker.selectbox("Customer ID", customer_ids, index=customer_ids.index(default), key="profile_customer")
    st.session_state["active_customer"] = customer
    render_customer(scores, customer, month)


def main() -> None:
    st.html(Path(__file__).with_name("app.css"))
    st.html(
        '<div class="masthead"><div class="wordmark"><span class="mark" aria-hidden="true">'
        '<i></i><i></i><i></i></span>Retention monitor</div><span class="dataset">Online Retail II</span></div>'
    )
    try:
        scores = get_scores()
    except (OSError, ValueError) as exc:
        st.error(f"Unable to load the saved customer snapshots. {exc}")
        st.stop()

    held_out = scores.loc[scores["split"].eq("test")]
    months = held_out["CustomerMonth"].drop_duplicates().sort_values(ascending=False).tolist()
    if not months:
        st.info("No held-out snapshots are available.")
        st.stop()
    navigation, period = st.columns([3, 1], vertical_alignment="bottom")
    with navigation.container(key="view_nav"):
        page = st.radio("View", [OVERVIEW, EXPLORER], key="page", horizontal=True, label_visibility="collapsed")
    month = period.selectbox("Snapshot month", months, format_func=lambda date: date.strftime("%B %Y"), key="snapshot_month")
    snapshot = held_out.loc[held_out["CustomerMonth"].eq(month)]
    if page == OVERVIEW:
        overview(held_out, snapshot, month)
    else:
        explorer(scores, snapshot, month)


if __name__ == "__main__":
    main()
