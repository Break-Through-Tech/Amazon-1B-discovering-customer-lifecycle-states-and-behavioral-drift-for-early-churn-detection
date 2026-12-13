from math import floor

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


FEATURE_LABELS = {
    "order_count_90d": "Orders in 90 days",
    "spend_90d": "Spend in 90 days",
    "quantity_90d": "Units bought in 90 days",
    "unique_items_90d": "Distinct products in 90 days",
    "avg_order_value": "Average order value",
    "has_purchase_90d": "Purchase in 90 days",
    "days_since_last_purchase": "Days since last purchase",
    "is_first_month": "First month as a customer",
    "freq_ratio": "Change in order frequency",
    "rev_log_ratio": "Change in purchase spend",
    "items_ratio": "Change in product variety",
    "items_new_share": "Share of new products",
    "has_full_history": "Six months of data available",
}


def _risk_percent(probability: float) -> str:
    # The saved summaries round down so scores below 0.50 display below 50%.
    return f"{floor(float(probability) * 1000) / 10:.1f}%"


def _history_chart(history: pd.DataFrame) -> go.Figure:
    hover_values = pd.DataFrame({
        "probability": history["churn_probability"].map(_risk_percent),
        "state": history["lifecycle_state"],
        "period": history["split"].map({
            "train": "Training period",
            "purged": "Excluded from training and evaluation",
            "test": "Evaluation period",
        }),
    })
    fig = go.Figure(go.Scatter(
        x=history["CustomerMonth"],
        y=history["churn_probability"],
        customdata=hover_values.to_numpy(),
        mode="lines+markers",
        line=dict(color="#226454", width=3),
        marker=dict(size=7, color="#226454"),
        name="Churn risk",
        hovertemplate=(
            "%{x|%B %Y}<br>Churn risk %{customdata[0]}"
            "<br>%{customdata[1]}<br>%{customdata[2]}<extra></extra>"
        ),
    ))
    fig.add_hline(
        y=0.5, line_dash="dot", line_color="#97734C",
        annotation_text="50% alert threshold", annotation_position="top left",
        annotation_font_color="#725536",
    )
    fig.update_layout(
        height=255, margin=dict(l=0, r=12, t=6, b=8), showlegend=False,
        hoverlabel=dict(bgcolor="#ffffff", font_color="#213E36"),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#50635C", size=12),
        xaxis=dict(type="date", tickformat="%b %Y", nticks=7, showgrid=False, fixedrange=True),
        yaxis=dict(range=[-0.025, 1.025], tickformat=".0%", dtick=0.25,
                   gridcolor="#E0E7E2", zeroline=False, fixedrange=True),
    )
    if len(history) == 1:
        month = history["CustomerMonth"].iloc[0]
        fig.update_xaxes(
            range=[month - pd.Timedelta(days=15), month + pd.Timedelta(days=15)],
            tickmode="array", tickvals=[month],
        )
    return fig


def _risk_factors(row: pd.Series) -> list[dict]:
    factors = []
    for rank in range(1, 4):
        feature = row[f"reason_{rank}"]
        effect = row[f"reason_{rank}_shap"]
        direction = "Raises risk" if effect > 0 else "Lowers risk" if effect < 0 else "Neutral"
        factors.append({
            "Factor": FEATURE_LABELS.get(feature, feature),
            "Effect": direction,
            "SHAP (log-odds)": f"{effect:+.3f}",
        })
    return factors


def _purchase_windows(row: pd.Series, month: pd.Timestamp) -> list[dict]:
    windows = []
    end = month.to_period("M")
    for name, end_month in [("prior", end - 3), ("recent", end)]:
        start_month = end_month - 2
        windows.append({
            "Period": f"{start_month:%b %Y} – {end_month:%b %Y}",
            "Orders": int(row[f"freq_{name}"]),
            "Spend": f"£{row[f'rev_{name}']:,.2f}",
            "Products": int(row[f"items_{name}"]),
        })
    return windows


def render_customer(scores: pd.DataFrame, customer_id: int, month: pd.Timestamp) -> None:
    """Show the customer's saved month-end score and the history available by then."""
    month = pd.Timestamp(month)
    history = scores.loc[
        scores["Customer ID"].eq(customer_id) & scores["CustomerMonth"].le(month)
    ].sort_values("CustomerMonth")
    if history.empty or history["CustomerMonth"].iloc[-1] != month:
        st.info("This customer has no score for the selected month.")
        return
    row = history.iloc[-1]

    st.title(f"Customer {customer_id}", anchor=False)
    st.caption(f"{month:%B %Y} · Month-end snapshot")
    with st.container(border=True):
        risk, lifecycle, orders, spend = st.columns(4)
        risk_label = "90-day churn risk"
        if pd.notna(row["risk_level"]):
            risk_label += f" · {row['risk_level']}"
        risk.metric(risk_label, _risk_percent(row["churn_probability"]))
        lifecycle.metric("Lifecycle state", row["lifecycle_state"])
        orders.metric("Orders in 90 days", f"{row['order_count_90d']:,.0f}")
        spend.metric("Spend in 90 days", f"£{row['spend_90d']:,.2f}")

    if pd.notna(row["risk_summary"]):
        st.markdown("#### Risk summary")
        st.write(row["risk_summary"])

    st.markdown("#### Risk history")
    st.plotly_chart(_history_chart(history), theme=None, config={"displayModeBar": False})
    if history["split"].ne("test").any():
        st.caption(
            "Scores before April 2011 include training months and the gap before evaluation. "
            "Hover over a point to see its period."
        )

    reasons, behavior = st.columns(2, gap="large")
    with reasons:
        st.markdown("#### Top risk factors")
        st.dataframe(_risk_factors(row), hide_index=True)
        st.caption("Larger absolute SHAP values have a stronger effect on this score.")
    with behavior:
        st.markdown("#### Purchasing behavior")
        st.dataframe(_purchase_windows(row, month), hide_index=True)
        st.caption(
            "Each period spans three calendar months. Purchase spend excludes returns "
            "and uses capped unit prices and quantities."
        )
        if not row["has_full_history"]:
            st.caption("Part of the earlier period falls before the transaction history begins.")
