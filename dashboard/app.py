"""
Real-time fraud monitoring dashboard.

Run:
    streamlit run dashboard/app.py

The dashboard shows:
    1. Live transaction feed
    2. Fraud probability distribution
    3. Flagged transactions
    4. Fraud type distribution
"""

from __future__ import annotations

import time
from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from fraud_scorer import FraudScorer, score_transactions
from transaction_stream import FRAUD_TYPES, TransactionStream, build_user_pool

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Fraud Monitor",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

FRAUD_COLORS = {
    "card_testing": "#ef4444",
    "burst": "#f59e0b",
    "geo_jump": "#8b5cf6",
    "bot": "#06b6d4",
}

BUFFER_LIMIT = 2_000  # keep the last N transactions in memory


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------

@st.cache_resource
def get_user_pool(n_users: int, seed: int) -> list[dict]:
    return build_user_pool(n_users=n_users, seed=seed)


@st.cache_resource
def get_stream(_users: list[dict], fraud_rate: float) -> TransactionStream:
    # The leading underscore tells Streamlit not to hash this arg.
    return TransactionStream(fraud_rate=fraud_rate, users=_users)


@st.cache_resource
def get_scorer(_users: list[dict]) -> FraudScorer:
    return FraudScorer(_users)


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------

st.sidebar.title("⚙️ Controls")
n_users = st.sidebar.slider("Synthetic user pool size", 50, 1000, 200, step=50)
fraud_rate = st.sidebar.slider(
    "Fraud injection rate",
    min_value=0.0,
    max_value=0.30,
    value=0.06,
    step=0.01,
    help="Probability that a generation event is a fraud burst instead of a normal transaction.",
)
txns_per_tick = st.sidebar.slider("Transactions per refresh", 5, 200, 40, step=5)
refresh_seconds = st.sidebar.slider("Refresh interval (seconds)", 1, 10, 2)
fraud_threshold = st.sidebar.slider(
    "Flag threshold (fraud probability)", 0.0, 1.0, 0.6, step=0.05
)
paused = st.sidebar.toggle("⏸️ Pause stream", value=False)

if st.sidebar.button("🔄 Reset dashboard"):
    st.cache_resource.clear()
    st.session_state.clear()
    st.rerun()

# Rebuild stream if the rate changed (cache key doesn't include mutable attrs).
users = get_user_pool(n_users=n_users, seed=42)
stream = get_stream(users, fraud_rate)
stream.fraud_rate = fraud_rate  # allow live tuning
scorer = get_scorer(users)


# ---------------------------------------------------------------------------
# Session state: rolling transaction buffer
# ---------------------------------------------------------------------------

if "transactions" not in st.session_state:
    st.session_state.transactions = []  # list[dict]
if "last_tick" not in st.session_state:
    st.session_state.last_tick = time.time()

if not paused:
    new_txns = stream.next_batch(txns_per_tick)
    score_transactions(scorer, new_txns)
    st.session_state.transactions.extend(new_txns)
    # Cap the buffer to avoid unbounded memory growth.
    if len(st.session_state.transactions) > BUFFER_LIMIT:
        st.session_state.transactions = st.session_state.transactions[-BUFFER_LIMIT:]
    st.session_state.last_tick = time.time()


# ---------------------------------------------------------------------------
# Build a DataFrame view
# ---------------------------------------------------------------------------

def _txns_to_df(txns: list[dict]) -> pd.DataFrame:
    if not txns:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "transaction_id",
                "user_id",
                "merchant",
                "merchant_category",
                "amount",
                "city",
                "latitude",
                "longitude",
                "fraud_probability",
                "predicted_fraud_type",
                "is_fraud",
                "fraud_type",
            ]
        )
    rows = []
    for t in txns:
        rows.append(
            {
                "timestamp": t["timestamp"],
                "transaction_id": t["transaction_id"],
                "user_id": t["user_id"],
                "merchant": t["merchant"],
                "merchant_category": t["merchant_category"],
                "amount": t["amount"],
                "city": t["location"]["city"],
                "latitude": t["location"]["latitude"],
                "longitude": t["location"]["longitude"],
                "fraud_probability": t.get("fraud_probability", 0.0),
                "predicted_fraud_type": t.get("predicted_fraud_type"),
                "is_fraud": t.get("is_fraud", False),
                "fraud_type": t.get("fraud_type"),
            }
        )
    return pd.DataFrame(rows)


df = _txns_to_df(st.session_state.transactions)


# ---------------------------------------------------------------------------
# Header + KPIs
# ---------------------------------------------------------------------------

st.title("🛡️ Real-Time Fraud Monitoring")
status_dot = "🟢 Live" if not paused else "🟡 Paused"
st.caption(
    f"{status_dot} · last update {datetime.utcnow().strftime('%H:%M:%S UTC')} · "
    f"buffer holds last {len(df):,} transactions"
)

flagged = df[df["fraud_probability"] >= fraud_threshold]

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Transactions", f"{len(df):,}")
k2.metric("Flagged", f"{len(flagged):,}")
flag_rate = (len(flagged) / len(df) * 100) if len(df) else 0.0
k3.metric("Flag rate", f"{flag_rate:.1f}%")
k4.metric(
    "Avg fraud probability",
    f"{df['fraud_probability'].mean():.2f}" if len(df) else "—",
)
k5.metric(
    "Total volume",
    f"${df['amount'].sum():,.0f}" if len(df) else "$0",
)


# ---------------------------------------------------------------------------
# Row 1: Live feed + fraud probability distribution
# ---------------------------------------------------------------------------

left, right = st.columns([1.4, 1])

with left:
    st.subheader("📡 Live transaction feed")
    if df.empty:
        st.info("Waiting for transactions…")
    else:
        recent = df.sort_values("timestamp", ascending=False).head(25).copy()
        recent["timestamp"] = recent["timestamp"].dt.strftime("%H:%M:%S")
        recent["amount"] = recent["amount"].map(lambda x: f"${x:,.2f}")
        recent = recent[
            [
                "timestamp",
                "merchant",
                "merchant_category",
                "amount",
                "city",
                "fraud_probability",
                "predicted_fraud_type",
            ]
        ].rename(
            columns={
                "merchant_category": "category",
                "fraud_probability": "fraud_prob",
                "predicted_fraud_type": "type",
            }
        )
        st.dataframe(
            recent,
            use_container_width=True,
            hide_index=True,
            column_config={
                "fraud_prob": st.column_config.ProgressColumn(
                    "fraud prob",
                    help="Estimated fraud probability",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.2f",
                ),
            },
        )

with right:
    st.subheader("📊 Fraud probability")
    if df.empty:
        st.info("Waiting for data…")
    else:
        avg_prob = float(df["fraud_probability"].mean())
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=avg_prob,
                number={"valueformat": ".2f"},
                title={"text": "Avg probability"},
                gauge={
                    "axis": {"range": [0, 1]},
                    "bar": {"color": "#ef4444" if avg_prob >= fraud_threshold else "#10b981"},
                    "steps": [
                        {"range": [0, 0.4], "color": "#dcfce7"},
                        {"range": [0.4, 0.7], "color": "#fef3c7"},
                        {"range": [0.7, 1.0], "color": "#fee2e2"},
                    ],
                    "threshold": {
                        "line": {"color": "black", "width": 3},
                        "thickness": 0.75,
                        "value": fraud_threshold,
                    },
                },
            )
        )
        gauge.update_layout(height=230, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(gauge, use_container_width=True)

        hist = px.histogram(
            df,
            x="fraud_probability",
            nbins=30,
            title="Distribution across all recent transactions",
            color_discrete_sequence=["#6366f1"],
        )
        hist.add_vline(
            x=fraud_threshold,
            line_dash="dash",
            line_color="#ef4444",
            annotation_text="threshold",
        )
        hist.update_layout(
            height=250,
            margin=dict(l=10, r=10, t=50, b=10),
            xaxis_title="fraud probability",
            yaxis_title="count",
        )
        st.plotly_chart(hist, use_container_width=True)


# ---------------------------------------------------------------------------
# Row 2: Flagged transactions + fraud type distribution
# ---------------------------------------------------------------------------

left2, right2 = st.columns([1.4, 1])

with left2:
    st.subheader(f"🚨 Flagged transactions (prob ≥ {fraud_threshold:.2f})")
    if flagged.empty:
        st.success("No transactions above threshold in the current buffer.")
    else:
        flagged_view = flagged.sort_values("fraud_probability", ascending=False).head(20).copy()
        flagged_view["timestamp"] = flagged_view["timestamp"].dt.strftime("%H:%M:%S")
        flagged_view["amount"] = flagged_view["amount"].map(lambda x: f"${x:,.2f}")
        st.dataframe(
            flagged_view[
                [
                    "timestamp",
                    "merchant",
                    "amount",
                    "city",
                    "fraud_probability",
                    "predicted_fraud_type",
                ]
            ].rename(
                columns={
                    "fraud_probability": "fraud_prob",
                    "predicted_fraud_type": "predicted_type",
                }
            ),
            use_container_width=True,
            hide_index=True,
            column_config={
                "fraud_prob": st.column_config.ProgressColumn(
                    "fraud prob",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.2f",
                ),
            },
        )

with right2:
    st.subheader("🎯 Fraud type distribution")
    typed = df.dropna(subset=["predicted_fraud_type"])
    typed = typed[typed["fraud_probability"] >= fraud_threshold]
    if typed.empty:
        st.info("No flagged fraud types yet.")
    else:
        type_counts = (
            typed["predicted_fraud_type"]
            .value_counts()
            .reindex(FRAUD_TYPES, fill_value=0)
            .reset_index()
        )
        type_counts.columns = ["fraud_type", "count"]
        donut = px.pie(
            type_counts,
            names="fraud_type",
            values="count",
            hole=0.55,
            color="fraud_type",
            color_discrete_map=FRAUD_COLORS,
        )
        donut.update_traces(textinfo="label+percent")
        donut.update_layout(
            height=380,
            margin=dict(l=10, r=10, t=20, b=10),
            showlegend=True,
        )
        st.plotly_chart(donut, use_container_width=True)


# ---------------------------------------------------------------------------
# Row 3: Geographic map + volume-over-time
# ---------------------------------------------------------------------------

st.subheader("🗺️ Where are the flagged transactions?")
if flagged.empty:
    st.info("Nothing flagged to map yet.")
else:
    map_df = flagged.copy()
    map_df["predicted_fraud_type"] = map_df["predicted_fraud_type"].fillna("unknown")
    fig_map = px.scatter_geo(
        map_df,
        lat="latitude",
        lon="longitude",
        color="predicted_fraud_type",
        size="amount",
        hover_data=["merchant", "amount", "fraud_probability", "city"],
        color_discrete_map=FRAUD_COLORS,
        projection="natural earth",
    )
    fig_map.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=10))
    st.plotly_chart(fig_map, use_container_width=True)


# ---------------------------------------------------------------------------
# Auto-refresh
# ---------------------------------------------------------------------------

if not paused:
    time.sleep(refresh_seconds)
    st.rerun()
