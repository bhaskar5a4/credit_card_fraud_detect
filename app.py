"""
app.py
────────────────────────────────────────────────────────────────────────────────
Credit Card Fraud Detection System  ·  Production-Grade Fintech Dashboard
Run:  streamlit run app.py
────────────────────────────────────────────────────────────────────────────────
"""

import os, sys, time, uuid, random, json
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Bootstrap: auto-train if models not found ─────────────────────────────────
MODEL_DIR = "models"
if not os.path.exists(os.path.join(MODEL_DIR, "rf_model.joblib")):
    st.sidebar.warning("⏳ First run — training models …")
    import subprocess, sys
    subprocess.run([sys.executable, "train_model.py"], check=True)

from predict import predictor, CITIES, MERCHANTS, CATEGORIES, PredictionResult

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FraudShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════════════════════
# GLOBAL CSS — dark fintech theme
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* ── Base ─────────────────────────────────────────── */
html, body, [data-testid="stAppViewContainer"] {
    background-color: #0A0E1A !important;
    color: #E2E8F0 !important;
    font-family: 'Inter', 'Segoe UI', sans-serif;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1424 0%, #0A0E1A 100%) !important;
    border-right: 1px solid #1E2A45;
}
[data-testid="stHeader"] { background: transparent !important; }

/* ── Metric cards ─────────────────────────────────── */
div[data-testid="metric-container"] {
    background: linear-gradient(135deg, #0F1729 0%, #131E36 100%);
    border: 1px solid #1E2A45;
    border-radius: 12px;
    padding: 18px 20px;
    box-shadow: 0 4px 24px rgba(0,0,0,0.4);
}
div[data-testid="metric-container"] label {
    color: #64748B !important;
    font-size: 11px !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
div[data-testid="metric-container"] [data-testid="metric-value"] {
    color: #F1F5F9 !important;
    font-size: 28px !important;
    font-weight: 700;
}
div[data-testid="metric-container"] [data-testid="metric-delta"] {
    font-size: 12px !important;
}

/* ── Cards & panels ───────────────────────────────── */
.fin-card {
    background: linear-gradient(135deg, #0F1729 0%, #131E36 100%);
    border: 1px solid #1E2A45;
    border-radius: 14px;
    padding: 20px 24px;
    margin-bottom: 14px;
    box-shadow: 0 4px 24px rgba(0,0,0,0.35);
}
.fin-card-accent {
    border-left: 4px solid #3B82F6;
}
.fin-card-danger {
    border-left: 4px solid #EF4444;
    background: linear-gradient(135deg, #1A0A0A 0%, #200D0D 100%);
}
.fin-card-warn {
    border-left: 4px solid #F59E0B;
    background: linear-gradient(135deg, #1A150A 0%, #1E1800 100%);
}
.fin-card-success {
    border-left: 4px solid #10B981;
    background: linear-gradient(135deg, #0A1A10 0%, #0A1E12 100%);
}

/* ── Badges ───────────────────────────────────────── */
.badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
.badge-green  { background:#064E3B; color:#34D399; border:1px solid #065F46; }
.badge-yellow { background:#451A03; color:#FCD34D; border:1px solid #78350F; }
.badge-red    { background:#450A0A; color:#F87171; border:1px solid #7F1D1D; }
.badge-purple { background:#2D1B69; color:#A78BFA; border:1px solid #4C1D95; }
.badge-blue   { background:#1E3A5F; color:#93C5FD; border:1px solid #1D4ED8; }

/* ── Transaction table ────────────────────────────── */
.txn-row {
    display: flex;
    align-items: center;
    padding: 10px 14px;
    border-radius: 8px;
    margin-bottom: 5px;
    font-size: 13px;
    border: 1px solid #1E2A45;
    background: #0D1424;
    transition: all 0.2s;
}
.txn-row-fraud {
    border-left: 4px solid #EF4444 !important;
    background: linear-gradient(90deg, #1A0808 0%, #0D1424 100%) !important;
    animation: pulse-red 1.5s ease-in-out;
}
@keyframes pulse-red {
    0%   { box-shadow: 0 0 0 0 rgba(239,68,68,0.4); }
    70%  { box-shadow: 0 0 0 8px rgba(239,68,68,0); }
    100% { box-shadow: 0 0 0 0 rgba(239,68,68,0); }
}

/* ── Risk gauge label ─────────────────────────────── */
.risk-label {
    text-align: center;
    font-size: 42px;
    font-weight: 900;
    letter-spacing: -1px;
}
.risk-sublabel {
    text-align: center;
    font-size: 13px;
    color: #64748B;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

/* ── Section headers ──────────────────────────────── */
.section-header {
    font-size: 18px;
    font-weight: 700;
    color: #F1F5F9;
    border-left: 4px solid #3B82F6;
    padding-left: 12px;
    margin: 18px 0 12px 0;
}

/* ── Sidebar nav ──────────────────────────────────── */
[data-testid="stSidebarNav"] a {
    color: #94A3B8 !important;
    font-size: 14px;
}
[data-testid="stSidebarNav"] a:hover {
    color: #3B82F6 !important;
}

/* ── Inputs ───────────────────────────────────────── */
div[data-testid="stNumberInput"] input,
div[data-testid="stTextInput"]   input,
div[data-testid="stSelectbox"]   > div > div {
    background: #0F1729 !important;
    border: 1px solid #1E2A45 !important;
    color: #E2E8F0 !important;
    border-radius: 8px !important;
}

/* ── Button ───────────────────────────────────────── */
div[data-testid="stButton"] button {
    background: linear-gradient(135deg, #1D4ED8, #7C3AED) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    letter-spacing: 0.04em;
    padding: 10px 24px !important;
    transition: opacity 0.2s;
}
div[data-testid="stButton"] button:hover { opacity: 0.88; }

/* ── Hide Streamlit chrome ────────────────────────── */
#MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ═══════════════════════════════════════════════════════════════════════════════
def _init_state():
    defaults = {
        "transactions"    : [],          # list of PredictionResult
        "alerts"          : [],          # fraud-only subset
        "velocity_store"  : {},          # card_last4 → [timestamps]
        "model_ready"     : False,
        "total_processed" : 0,
        "total_fraud"     : 0,
        "total_amount"    : 0.0,
        "amount_blocked"  : 0.0,
        "auto_refresh"    : False,
        "selected_page"   : "🖥️  Live Dashboard",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ── Load models ───────────────────────────────────────────────────────────────
if not st.session_state.model_ready:
    ok = predictor.load()
    st.session_state.model_ready = ok

# ═══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════
def _decision_badge(decision: str) -> str:
    m = {"APPROVED": "badge-green", "FLAGGED": "badge-yellow", "BLOCKED": "badge-red"}
    cls = m.get(decision, "badge-blue")
    return f"<span class='badge {cls}'>{decision}</span>"

def _risk_badge(level: str) -> str:
    m = {"LOW": "badge-green", "MEDIUM": "badge-yellow",
         "HIGH": "badge-red", "CRITICAL": "badge-red"}
    cls = m.get(level, "badge-blue")
    return f"<span class='badge {cls}'>{level}</span>"

def _gauge(value: int, title: str = "Risk Score") -> go.Figure:
    """Animated risk gauge."""
    if value < 25:
        color = "#10B981"
    elif value < 50:
        color = "#F59E0B"
    elif value < 75:
        color = "#EF4444"
    else:
        color = "#DC2626"

    fig = go.Figure(go.Indicator(
        mode  = "gauge+number",
        value = value,
        title = {"text": title, "font": {"size": 14, "color": "#94A3B8"}},
        number= {"font": {"size": 36, "color": color}, "suffix": "%"},
        gauge = {
            "axis": {
                "range": [0, 100],
                "tickwidth": 1,
                "tickcolor": "#1E2A45",
                "tickfont" : {"color": "#64748B", "size": 9},
            },
            "bar"           : {"color": color, "thickness": 0.22},
            "bgcolor"       : "rgba(0,0,0,0)",
            "borderwidth"   : 0,
            "steps": [
                {"range": [0,  25], "color": "#0A2010"},
                {"range": [25, 50], "color": "#1A1200"},
                {"range": [50, 75], "color": "#1A0800"},
                {"range": [75,100], "color": "#1A0000"},
            ],
            "threshold": {
                "line"     : {"color": color, "width": 3},
                "thickness": 0.75,
                "value"    : value,
            },
        },
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=40, b=10),
        height=220,
    )
    return fig


def _score_txn(txn: dict, model_name: str = "rf") -> PredictionResult:
    """Score one transaction and update session state."""
    vel = st.session_state.velocity_store.get(txn.get("card_last4", ""), [])
    result = predictor.predict(txn, velocity_store=vel, model=model_name)

    # Update velocity
    card = txn.get("card_last4", "????")
    ts   = time.time()
    if card not in st.session_state.velocity_store:
        st.session_state.velocity_store[card] = []
    st.session_state.velocity_store[card].append(ts)
    st.session_state.velocity_store[card] = \
        st.session_state.velocity_store[card][-10:]   # keep last 10

    # Update counters
    st.session_state.total_processed += 1
    st.session_state.total_amount    += result.amount
    if result.decision in ("FLAGGED", "BLOCKED"):
        st.session_state.total_fraud  += 1
        st.session_state.amount_blocked += result.amount
        st.session_state.alerts.insert(0, result)
        st.session_state.alerts = st.session_state.alerts[:100]

    st.session_state.transactions.insert(0, result)
    st.session_state.transactions = st.session_state.transactions[:200]
    return result

# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 16px 0 8px 0;'>
      <div style='font-size:36px;'>🛡️</div>
      <div style='font-size:20px; font-weight:900; color:#3B82F6;
                  letter-spacing:-0.5px;'>FraudShield AI</div>
      <div style='font-size:11px; color:#64748B; letter-spacing:0.08em;'>
        CREDIT CARD MONITORING SYSTEM
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    page = st.radio(
        "Navigation",
        ["🖥️  Live Dashboard", "🔍  Fraud Detection", "📊  Analytics", "🚨  Alerts Center"],
        label_visibility="collapsed",
    )
    st.session_state.selected_page = page

    st.divider()

    # Status indicator
    if st.session_state.model_ready:
        st.markdown("""
        <div style='background:#0A1E12; border:1px solid #065F46;
                    border-radius:8px; padding:10px 14px; font-size:12px;'>
          <span style='color:#34D399; font-weight:700;'>● SYSTEM ONLINE</span><br>
          <span style='color:#64748B;'>Models loaded & ready</span>
        </div>""", unsafe_allow_html=True)
    else:
        st.error("⚠️ Models not loaded")
        if st.button("🔄 Train Models"):
            with st.spinner("Training …"):
                import train_model
                train_model.train()
                predictor.load()
                st.session_state.model_ready = True
            st.rerun()

    st.divider()
    st.markdown(
        "<div style='font-size:11px; color:#475569; text-align:center;'>"
        "EEDULA BHASKAR · GAJULA UMESH<br>"
        "GATLA BHUVANESH · CHIRANJI ABHIRAM<br><br>"
        "B.Tech CSE · NRCM · 2026"
        "</div>",
        unsafe_allow_html=True
    )

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — LIVE TRANSACTIONS DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🖥️  Live Dashboard":
    # Header
    st.markdown("""
    <div style='display:flex; align-items:center; gap:16px; margin-bottom:8px;'>
      <div>
        <div style='font-size:26px; font-weight:900; color:#F1F5F9;'>
          Live Transaction Monitor
        </div>
        <div style='font-size:13px; color:#64748B;'>
          Real-time fraud detection · Auto-updating
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # KPI row
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.metric("Total Processed",
                  f"{st.session_state.total_processed:,}",
                  delta=None)
    with k2:
        fraud_rate = (
            round(st.session_state.total_fraud /
                  max(st.session_state.total_processed, 1) * 100, 1)
        )
        st.metric("Fraud Detected",
                  f"{st.session_state.total_fraud:,}",
                  delta=f"{fraud_rate}% rate",
                  delta_color="inverse")
    with k3:
        st.metric("Total Volume",
                  f"₹{st.session_state.total_amount:,.0f}")
    with k4:
        st.metric("Amount Blocked",
                  f"₹{st.session_state.amount_blocked:,.0f}",
                  delta_color="inverse",
                  delta=f"-{round(st.session_state.amount_blocked / max(st.session_state.total_amount,1)*100,1)}%" if st.session_state.total_amount else None)
    with k5:
        st.metric("Active Alerts",
                  len(st.session_state.alerts),
                  delta_color="inverse")

    st.markdown("<br>", unsafe_allow_html=True)

    # Controls row
    c1, c2, c3, c4, c5 = st.columns([1, 1, 1, 1, 2])
    with c1:
        if st.button("▶  Simulate 1", use_container_width=True):
            if st.session_state.model_ready:
                txn = predictor.generate_transaction()
                _score_txn(txn)
                st.rerun()
    with c2:
        if st.button("⚡  Simulate 10", use_container_width=True):
            if st.session_state.model_ready:
                for _ in range(10):
                    txn = predictor.generate_transaction()
                    _score_txn(txn)
                st.rerun()
    with c3:
        if st.button("🚨  Force Fraud", use_container_width=True):
            if st.session_state.model_ready:
                for _ in range(3):
                    txn = predictor.generate_transaction(force_fraud=True)
                    _score_txn(txn)
                st.rerun()
    with c4:
        if st.button("🔄  Reset All", use_container_width=True):
            for k in ["transactions", "alerts", "velocity_store",
                      "total_processed", "total_fraud",
                      "total_amount", "amount_blocked"]:
                st.session_state[k] = ([] if isinstance(st.session_state[k], list)
                                       else {} if isinstance(st.session_state[k], dict)
                                       else 0 if isinstance(st.session_state[k], int)
                                       else 0.0)
            st.rerun()
    with c5:
        auto = st.toggle("🔁  Auto-refresh (5s)", value=st.session_state.auto_refresh)
        st.session_state.auto_refresh = auto

    # Auto-refresh logic
    if st.session_state.auto_refresh and st.session_state.model_ready:
        for _ in range(random.randint(1, 3)):
            txn = predictor.generate_transaction()
            _score_txn(txn)
        time.sleep(5)
        st.rerun()

    # Transaction table
    if st.session_state.transactions:
        st.markdown("<div class='section-header'>Recent Transactions</div>",
                    unsafe_allow_html=True)

        # Build display dataframe
        rows = []
        for r in st.session_state.transactions[:50]:
            rows.append({
                "TXN ID"    : r.transaction_id,
                "Time"      : r.timestamp[-8:],
                "Merchant"  : r.merchant[:20],
                "Category"  : r.category,
                "City"      : r.city,
                "Amount"    : f"₹{r.amount:,.0f}",
                "Risk Score": r.risk_score,
                "Decision"  : r.decision,
            })
        df_display = pd.DataFrame(rows)

        # Color code
        def color_decision(val):
            colors = {
                "APPROVED": "color: #34D399",
                "FLAGGED" : "color: #FCD34D",
                "BLOCKED" : "color: #F87171; font-weight:bold",
            }
            return colors.get(val, "")

        def color_risk(val):
            if val >= 75: return "color: #F87171; font-weight:bold"
            if val >= 50: return "color: #FCD34D"
            if val >= 25: return "color: #FB923C"
            return "color: #34D399"

        styled = (
            df_display.style
            .apply(lambda x: x.map(color_decision) if x.name == "Decision" else x)
            .applymap(color_risk,     subset=["Risk Score"])
            .set_properties(**{
                "background-color": "#0D1424",
                "color"           : "#CBD5E1",
                "border-color"    : "#1E2A45",
                "font-size"       : "12px",
            })
            .set_table_styles([{
                "selector": "th",
                "props": [
                    ("background-color", "#0F1729"),
                    ("color",            "#64748B"),
                    ("font-size",        "10px"),
                    ("text-transform",   "uppercase"),
                    ("letter-spacing",   "0.06em"),
                    ("border",           "1px solid #1E2A45"),
                ]
            }])
            .hide(axis="index")
        )
        st.dataframe(df)
    else:
        st.markdown("""
        <div class='fin-card' style='text-align:center; padding:40px;'>
          <div style='font-size:40px;'>📡</div>
          <div style='color:#64748B; margin-top:10px;'>
            No transactions yet. Click <b>Simulate</b> to generate live data.
          </div>
        </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — FRAUD DETECTION PANEL
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔍  Fraud Detection":
    st.markdown("""
    <div style='font-size:26px; font-weight:900; color:#F1F5F9; margin-bottom:4px;'>
      Fraud Detection Panel
    </div>
    <div style='font-size:13px; color:#64748B; margin-bottom:24px;'>
      Submit a transaction for instant ML-powered fraud analysis
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns([1, 1], gap="large")

    # ── Input form ────────────────────────────────────────────────────────────
    with left:
        st.markdown("<div class='section-header'>Transaction Details</div>",
                    unsafe_allow_html=True)

        with st.container():
            c1, c2 = st.columns(2)
            with c1:
                amount = st.number_input(
                    "Transaction Amount (₹)", min_value=1.0,
                    max_value=500_000.0, value=1500.0, step=100.0)
            with c2:
                credit_limit = st.selectbox(
                    "Card Credit Limit (₹)",
                    [25_000, 50_000, 75_000, 1_00_000, 2_00_000, 5_00_000],
                    index=1)

            c3, c4 = st.columns(2)
            with c3:
                txn_city = st.selectbox("Transaction City", CITIES, index=0)
            with c4:
                home_city = st.selectbox("Card Home City", CITIES[:10], index=1)

            c5, c6 = st.columns(2)
            with c5:
                merchant = st.selectbox("Merchant", MERCHANTS)
            with c6:
                category = st.selectbox("Category", CATEGORIES)

            c7, c8 = st.columns(2)
            with c7:
                hour = st.slider("Transaction Hour (0–23)", 0, 23, 14)
            with c8:
                model_choice = st.selectbox("ML Model", ["Random Forest", "Logistic Regression"])

            card_last4 = st.text_input("Card Last 4 Digits", value="4521", max_chars=4)

        model_key = "rf" if "Forest" in model_choice else "lr"

        predict_btn = st.button("🔍  Analyse Transaction", use_container_width=True)

    # ── Results ───────────────────────────────────────────────────────────────
    with right:
        st.markdown("<div class='section-header'>Analysis Result</div>",
                    unsafe_allow_html=True)

        if predict_btn:
            if not st.session_state.model_ready:
                st.error("Models not loaded yet. Please train first.")
            else:
                import numpy as np
                # Build V features (random for manual input)
                v_vals = {f"V{i}": float(np.random.randn() * 0.8)
                          for i in range(1, 29)}

                txn = {
                    "Time"        : hour * 3600 + 1800,
                    "Amount"      : float(amount),
                    "city"        : txn_city,
                    "home_city"   : home_city,
                    "merchant"    : merchant,
                    "category"    : category,
                    "hour"        : hour,
                    "card_last4"  : card_last4,
                    "credit_limit": float(credit_limit),
                    **v_vals,
                }

                with st.spinner("Analysing transaction …"):
                    time.sleep(0.6)  # visual effect
                    result = _score_txn(txn, )

                st.session_state["last_result"] = result

        # Show result
        if "last_result" in st.session_state:
            res: PredictionResult = st.session_state.last_result

            # Gauge
            st.plotly_chart(_gauge(res.risk_score, "Fraud Risk Score"),
                            use_container_width=True)

            # Decision badge
            decision_colors = {
                "APPROVED": ("#064E3B", "#34D399"),
                "FLAGGED" : ("#451A03", "#FCD34D"),
                "BLOCKED" : ("#450A0A", "#F87171"),
            }
            bg, fg = decision_colors.get(res.decision, ("#1E2A45", "#93C5FD"))
            st.markdown(f"""
            <div style='background:{bg}; border-radius:10px; padding:14px 20px;
                        text-align:center; margin-bottom:12px;'>
              <div style='font-size:11px; color:#94A3B8; letter-spacing:0.08em;
                          text-transform:uppercase; margin-bottom:4px;'>Decision</div>
              <div style='font-size:28px; font-weight:900; color:{fg};'>
                {res.decision}
              </div>
              <div style='font-size:13px; color:#94A3B8; margin-top:4px;'>
                Fraud Probability: <b style='color:{fg};'>
                {res.fraud_probability*100:.1f}%</b> &nbsp;|&nbsp;
                Risk: <b style='color:{fg};'>{res.risk_level}</b>
              </div>
            </div>
            """, unsafe_allow_html=True)

            # TXN summary
            st.markdown(f"""
            <div class='fin-card'>
              <div style='display:grid; grid-template-columns:1fr 1fr;
                          gap:8px; font-size:12px;'>
                <div><span style='color:#64748B;'>TXN ID</span><br>
                     <b>{res.transaction_id}</b></div>
                <div><span style='color:#64748B;'>Amount</span><br>
                     <b>₹{res.amount:,.0f}</b></div>
                <div><span style='color:#64748B;'>Merchant</span><br>
                     <b>{res.merchant}</b></div>
                <div><span style='color:#64748B;'>City</span><br>
                     <b>{res.city}</b></div>
                <div><span style='color:#64748B;'>Model</span><br>
                     <b>{res.model_used}</b></div>
                <div><span style='color:#64748B;'>Timestamp</span><br>
                     <b>{res.timestamp}</b></div>
              </div>
            </div>
            """, unsafe_allow_html=True)

    # ── Fraud Signals ─────────────────────────────────────────────────────────
    if "last_result" in st.session_state:
        res = st.session_state.last_result
        st.markdown("<div class='section-header'>Why Was This Flagged?</div>",
                    unsafe_allow_html=True)

        sig_col, feat_col = st.columns([1, 1], gap="large")

        with sig_col:
            if res.fraud_signals:
                for sig in res.fraud_signals:
                    card_cls = "fin-card-danger" if "⚠️" in sig or "🌍" in sig else "fin-card-warn"
                    st.markdown(
                        f"<div class='fin-card {card_cls}' style='padding:10px 16px; "
                        f"font-size:13px;'>{sig}</div>",
                        unsafe_allow_html=True
                    )
            else:
                st.markdown(
                    "<div class='fin-card fin-card-success' style='font-size:13px;'>"
                    "✅ No significant fraud signals detected — transaction appears legitimate.</div>",
                    unsafe_allow_html=True
                )

        with feat_col:
            if res.top_features:
                names = [f[0][:14] for f in res.top_features]
                vals  = [f[1] * 100 for f in res.top_features]
                fig_fi = go.Figure(go.Bar(
                    x=vals, y=names, orientation="h",
                    marker=dict(
                        color=vals,
                        colorscale=[[0,"#1E3A5F"],[0.5,"#3B82F6"],[1,"#7C3AED"]],
                    ),
                    text=[f"{v:.1f}%" for v in vals],
                    textposition="outside",
                    textfont=dict(color="#94A3B8", size=10),
                ))
                fig_fi.update_layout(
                    title=dict(text="Top Feature Contributions",
                               font=dict(size=13, color="#94A3B8")),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor ="rgba(0,0,0,0)",
                    font=dict(color="#94A3B8", size=10),
                    xaxis=dict(showgrid=False, showticklabels=False,
                               color="#64748B"),
                    yaxis=dict(showgrid=False, color="#94A3B8"),
                    margin=dict(l=10, r=40, t=40, b=10),
                    height=260,
                )
                st.plotly_chart(fig_fi, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — ANALYTICS DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊  Analytics":
    st.markdown("""
    <div style='font-size:26px; font-weight:900; color:#F1F5F9; margin-bottom:4px;'>
      Analytics Dashboard
    </div>
    <div style='font-size:13px; color:#64748B; margin-bottom:24px;'>
      Model performance metrics · Transaction insights · Feature analysis
    </div>
    """, unsafe_allow_html=True)

    # ── Load saved metrics ────────────────────────────────────────────────────
    import joblib as jl
    metrics_path = os.path.join(MODEL_DIR, "metrics.joblib")
    dataset_path = os.path.join(MODEL_DIR, "dataset.joblib")

    if not os.path.exists(metrics_path):
        st.warning("No model metrics found. Train the model first.")
        st.stop()

    all_metrics = jl.load(metrics_path)
    rf_m = all_metrics["rf"]
    lr_m = all_metrics["lr"]

    # ── Model comparison KPIs ─────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Model Performance Comparison</div>",
                unsafe_allow_html=True)

    m_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
    rf_vals  = [rf_m["accuracy"], rf_m["precision"], rf_m["recall"],
                rf_m["f1"], rf_m["roc_auc"], rf_m["pr_auc"]]
    lr_vals  = [lr_m["accuracy"], lr_m["precision"], lr_m["recall"],
                lr_m["f1"], lr_m["roc_auc"], lr_m["pr_auc"]]

    fig_compare = go.Figure()
    fig_compare.add_trace(go.Bar(
        name="Random Forest", x=m_labels, y=rf_vals,
        marker_color="#3B82F6",
        text=[f"{v:.1f}%" for v in rf_vals],
        textposition="outside", textfont=dict(size=10, color="#94A3B8"),
    ))
    fig_compare.add_trace(go.Bar(
        name="Logistic Regression", x=m_labels, y=lr_vals,
        marker_color="#8B5CF6",
        text=[f"{v:.1f}%" for v in lr_vals],
        textposition="outside", textfont=dict(size=10, color="#94A3B8"),
    ))
    fig_compare.update_layout(
        barmode="group",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94A3B8", size=11),
        xaxis=dict(showgrid=False, color="#64748B"),
        yaxis=dict(showgrid=True, gridcolor="#1E2A45", range=[0, 115],
                   color="#64748B"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#94A3B8")),
        margin=dict(l=10, r=10, t=10, b=10),
        height=300,
    )
    st.plotly_chart(fig_compare, use_container_width=True)

    # ── Confusion matrices ────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Confusion Matrices</div>",
                unsafe_allow_html=True)

    cm_col1, cm_col2 = st.columns(2)

    def _cm_heatmap(cm_data, title):
        z  = cm_data
        labels = ["Legitimate", "Fraud"]
        fig = go.Figure(go.Heatmap(
            z=z, x=labels, y=labels,
            colorscale=[[0,"#0A0E1A"],[0.5,"#1D4ED8"],[1,"#7C3AED"]],
            showscale=False,
            text=[[str(v) for v in row] for row in z],
            texttemplate="%{text}",
            textfont=dict(size=20, color="white"),
        ))
        fig.update_layout(
            title=dict(text=title, font=dict(size=13, color="#94A3B8")),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#94A3B8"),
            xaxis=dict(title="Predicted", color="#64748B"),
            yaxis=dict(title="Actual",    color="#64748B"),
            margin=dict(l=60, r=10, t=50, b=50),
            height=280,
        )
        return fig

    with cm_col1:
        st.plotly_chart(
            _cm_heatmap(rf_m["confusion"], "Random Forest — Confusion Matrix"),
            use_container_width=True)
    with cm_col2:
        st.plotly_chart(
            _cm_heatmap(lr_m["confusion"], "Logistic Regression — Confusion Matrix"),
            use_container_width=True)

    # ── Feature importance ────────────────────────────────────────────────────
    if "feature_importance" in rf_m:
        st.markdown("<div class='section-header'>Random Forest — Feature Importance</div>",
                    unsafe_allow_html=True)
        fi = rf_m["feature_importance"]
        top20 = dict(list(fi.items())[:20])
        fig_fi2 = go.Figure(go.Bar(
            y=list(top20.keys()), x=[v*100 for v in top20.values()],
            orientation="h",
            marker=dict(
                color=[v*100 for v in top20.values()],
                colorscale=[[0,"#1E3A5F"],[0.4,"#3B82F6"],[1,"#7C3AED"]],
            ),
        ))
        fig_fi2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#94A3B8", size=10),
            xaxis=dict(showgrid=True, gridcolor="#1E2A45", color="#64748B",
                       title="Importance (%)"),
            yaxis=dict(showgrid=False, color="#94A3B8", autorange="reversed"),
            margin=dict(l=10, r=10, t=10, b=30),
            height=450,
        )
        st.plotly_chart(fig_fi2, use_container_width=True)

    # ── Live session analytics ────────────────────────────────────────────────
    if st.session_state.transactions:
        st.markdown("<div class='section-header'>Current Session Analytics</div>",
                    unsafe_allow_html=True)

        txns = st.session_state.transactions
        decisions = [t.decision for t in txns]
        categories = [t.category for t in txns]

        ana1, ana2 = st.columns(2)

        with ana1:
            cnt = {"APPROVED": decisions.count("APPROVED"),
                   "FLAGGED" : decisions.count("FLAGGED"),
                   "BLOCKED" : decisions.count("BLOCKED")}
            fig_pie = go.Figure(go.Pie(
                labels=list(cnt.keys()), values=list(cnt.values()),
                marker=dict(colors=["#10B981","#F59E0B","#EF4444"]),
                hole=0.6,
                textfont=dict(color="white", size=11),
            ))
            fig_pie.update_layout(
                title=dict(text="Decision Distribution", font=dict(size=13, color="#94A3B8")),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#94A3B8")),
                margin=dict(l=10, r=10, t=50, b=10), height=260,
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with ana2:
            risk_scores = [t.risk_score for t in txns]
            fig_hist = go.Figure(go.Histogram(
                x=risk_scores, nbinsx=20,
                marker=dict(
                    color=risk_scores,
                    colorscale=[[0,"#10B981"],[0.5,"#F59E0B"],[1,"#EF4444"]],
                    line=dict(color="#0A0E1A", width=0.5),
                ),
            ))
            fig_hist.update_layout(
                title=dict(text="Risk Score Distribution", font=dict(size=13, color="#94A3B8")),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#94A3B8", size=10),
                xaxis=dict(showgrid=False, color="#64748B", range=[0,100]),
                yaxis=dict(showgrid=True, gridcolor="#1E2A45", color="#64748B"),
                bargap=0.05,
                margin=dict(l=10, r=10, t=50, b=30), height=260,
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        # Amount over time
        amounts  = [t.amount for t in reversed(txns[-40:])]
        is_fraud = [t.decision != "APPROVED" for t in reversed(txns[-40:])]
        x_idx    = list(range(len(amounts)))

        fig_time = go.Figure()
        fig_time.add_trace(go.Scatter(
            x=x_idx, y=amounts, mode="lines+markers",
            name="Amount",
            line=dict(color="#3B82F6", width=2),
            marker=dict(
                color=["#EF4444" if f else "#3B82F6" for f in is_fraud],
                size=[10 if f else 5 for f in is_fraud],
                symbol=["x" if f else "circle" for f in is_fraud],
            ),
            hovertemplate="₹%{y:,.0f}<extra></extra>",
        ))
        fig_time.update_layout(
            title=dict(text="Transaction Amounts (🔴 = Fraud/Flagged)",
                       font=dict(size=13, color="#94A3B8")),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#94A3B8", size=10),
            xaxis=dict(showgrid=False, color="#64748B"),
            yaxis=dict(showgrid=True, gridcolor="#1E2A45", color="#64748B"),
            margin=dict(l=10, r=10, t=50, b=30), height=250,
            showlegend=False,
        )
        st.plotly_chart(fig_time, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — ALERTS CENTER
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🚨  Alerts Center":
    st.markdown("""
    <div style='font-size:26px; font-weight:900; color:#F1F5F9; margin-bottom:4px;'>
      Alerts Center
    </div>
    <div style='font-size:13px; color:#64748B; margin-bottom:24px;'>
      All FLAGGED and BLOCKED transactions requiring review
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.alerts:
        st.markdown("""
        <div class='fin-card' style='text-align:center; padding:50px;'>
          <div style='font-size:40px;'>✅</div>
          <div style='color:#34D399; font-size:18px; font-weight:700; margin-top:12px;'>
            No Active Alerts
          </div>
          <div style='color:#64748B; margin-top:6px; font-size:13px;'>
            All transactions are currently clean.
            Go to Live Dashboard and simulate fraud transactions to populate this view.
          </div>
        </div>""", unsafe_allow_html=True)
    else:
        # Summary row
        blocked  = [a for a in st.session_state.alerts if a.decision == "BLOCKED"]
        flagged  = [a for a in st.session_state.alerts if a.decision == "FLAGGED"]
        total_blocked_amt = sum(a.amount for a in blocked)

        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Total Alerts",      len(st.session_state.alerts))
        a2.metric("Blocked",           len(blocked),   delta_color="inverse")
        a3.metric("Flagged",           len(flagged),   delta_color="off")
        a4.metric("Amount at Risk",    f"₹{total_blocked_amt:,.0f}", delta_color="inverse")

        st.markdown("<br>", unsafe_allow_html=True)

        # Filters
        f1, f2 = st.columns(2)
        with f1:
            filter_type = st.selectbox("Filter by Decision",
                                       ["All", "BLOCKED", "FLAGGED"])
        with f2:
            filter_risk = st.selectbox("Filter by Risk Level",
                                       ["All", "CRITICAL", "HIGH", "MEDIUM"])

        alerts_to_show = st.session_state.alerts
        if filter_type != "All":
            alerts_to_show = [a for a in alerts_to_show if a.decision == filter_type]
        if filter_risk != "All":
            alerts_to_show = [a for a in alerts_to_show if a.risk_level == filter_risk]

        st.markdown(f"<div style='color:#64748B; font-size:12px; margin-bottom:10px;'>"
                    f"Showing {len(alerts_to_show)} alerts</div>",
                    unsafe_allow_html=True)

        # Alert cards
        for alert in alerts_to_show[:30]:
            is_blocked = alert.decision == "BLOCKED"
            card_cls   = "fin-card-danger" if is_blocked else "fin-card-warn"
            risk_color = "#F87171" if alert.risk_score >= 75 else "#FCD34D"

            signals_html = ""
            for sig in alert.fraud_signals[:3]:
                signals_html += f"<div style='font-size:11px; color:#94A3B8; margin-top:3px;'>{sig}</div>"

            st.markdown(f"""
            <div class='fin-card {card_cls}'>
              <div style='display:flex; justify-content:space-between;
                          align-items:flex-start;'>
                <div>
                  <div style='font-size:14px; font-weight:700; color:#F1F5F9;'>
                    TXN #{alert.transaction_id} &nbsp;
                    <span class='badge {"badge-red" if is_blocked else "badge-yellow"}'>
                      {alert.decision}
                    </span>
                  </div>
                  <div style='font-size:12px; color:#64748B; margin-top:4px;'>
                    {alert.timestamp} &nbsp;·&nbsp; {alert.merchant}
                    &nbsp;·&nbsp; {alert.city}
                  </div>
                  {signals_html}
                </div>
                <div style='text-align:right; min-width:120px;'>
                  <div style='font-size:22px; font-weight:900; color:{risk_color};'>
                    {alert.risk_score}%
                  </div>
                  <div style='font-size:11px; color:#64748B;'>Risk Score</div>
                  <div style='font-size:18px; font-weight:700; color:#F1F5F9;
                              margin-top:4px;'>
                    ₹{alert.amount:,.0f}
                  </div>
                  <div style='font-size:11px; color:#64748B;'>Amount</div>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

        # Export
        if alerts_to_show:
            export_data = [{
                "TXN_ID"     : a.transaction_id,
                "Timestamp"  : a.timestamp,
                "Amount"     : a.amount,
                "Merchant"   : a.merchant,
                "City"       : a.city,
                "Risk_Score" : a.risk_score,
                "Risk_Level" : a.risk_level,
                "Decision"   : a.decision,
                "Fraud_Prob" : f"{a.fraud_probability*100:.2f}%",
                "Signals"    : " | ".join(a.fraud_signals),
            } for a in alerts_to_show]

            df_export = pd.DataFrame(export_data)
            csv_bytes = df_export.to_csv(index=False).encode()

            st.download_button(
                label="⬇️  Export Alerts CSV",
                data=csv_bytes,
                file_name=f"fraud_alerts_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
            )
