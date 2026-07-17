"""
🏦 Bank Loan Analysis Dashboard
Main entry point — renders the multi-page Streamlit app.
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st

st.set_page_config(
    page_title="Bank Loan Analysis",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.main-title {
    font-size: 2.6rem; font-weight: 800;
    background: linear-gradient(135deg, #1e3a8a, #3b82f6);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    text-align: center; margin-bottom: 4px;
}
.main-sub {
    text-align: center; color: #64748b; font-size: 1.05rem; margin-bottom: 1.8rem;
}
.kpi-card {
    background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 100%);
    border-radius: 14px; padding: 1.3rem 1rem;
    color: white; text-align: center;
    box-shadow: 0 4px 15px rgba(37,99,235,0.25);
}
.kpi-val  { font-size: 2rem; font-weight: 800; line-height: 1; }
.kpi-lbl  { font-size: 0.78rem; opacity: 0.85; margin-top: 6px; letter-spacing:.4px; }
.kpi-delta{ font-size: 0.78rem; margin-top: 4px; }

.sec-title {
    font-size: 1.25rem; font-weight: 700; color: #1e3a8a;
    border-left: 5px solid #3b82f6; padding-left: 10px;
    margin: 1.6rem 0 0.9rem;
}
.badge-approved {
    display:inline-block; background:#dcfce7; color:#166534;
    padding:4px 14px; border-radius:20px; font-weight:700; font-size:1rem;
}
.badge-rejected {
    display:inline-block; background:#fee2e2; color:#991b1b;
    padding:4px 14px; border-radius:20px; font-weight:700; font-size:1rem;
}
div[data-testid="stSidebar"] { background: #f0f6ff; }
.stTabs [data-baseweb="tab"] { font-weight: 600; font-size: 0.9rem; }
</style>
""", unsafe_allow_html=True)

# ── Import page modules ────────────────────────────────────────────────────────
from pages import overview, eda, correlation, ml_model, predictor, data_view, risk_dashboard

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏦 Bank Loan Analysis")
    st.markdown("---")

    from utils.data_generator import generate_loan_data
    import pandas as pd

    @st.cache_data
    def get_data(n):
        return generate_loan_data(n)

    n_rows = st.slider("📊 Dataset Size", 500, 5000, 2000, 250)
    df_full = get_data(n_rows)

    st.markdown("### 🔍 Global Filters")
    status_opts = df_full["Loan_Status"].unique().tolist()
    status_sel = st.multiselect("Loan Status", status_opts, default=status_opts)

    purpose_opts = sorted(df_full["Loan_Purpose"].unique().tolist())
    purpose_sel = st.multiselect("Loan Purpose", purpose_opts, default=purpose_opts)

    loan_type_opts = sorted(df_full["Loan_Type"].unique().tolist())
    loan_type_sel = st.multiselect("Loan Type", loan_type_opts, default=loan_type_opts)

    inc_min, inc_max = int(df_full["Annual_Income"].min()), int(df_full["Annual_Income"].max())
    income_rng = st.slider("Annual Income (₹)", inc_min, inc_max, (inc_min, inc_max), step=5000)

    cr_min, cr_max = int(df_full["Credit_Score"].min()), int(df_full["Credit_Score"].max())
    credit_rng = st.slider("Credit Score", cr_min, cr_max, (cr_min, cr_max))

    df = df_full[
        df_full["Loan_Status"].isin(status_sel)
        & df_full["Loan_Purpose"].isin(purpose_sel)
        & df_full["Loan_Type"].isin(loan_type_sel)
        & df_full["Annual_Income"].between(*income_rng)
        & df_full["Credit_Score"].between(*credit_rng)
    ].reset_index(drop=True)

    st.markdown("---")
    st.caption(f"**{len(df):,}** of **{len(df_full):,}** records shown")
    st.markdown("---")
    st.markdown("**Built with** 🐍 Python + Streamlit")

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🏦 Bank Loan Analysis Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="main-sub">Comprehensive loan data analytics & machine learning prediction platform</div>', unsafe_allow_html=True)

# ── Navigation tabs ────────────────────────────────────────────────────────────
tabs = st.tabs([
    "🏠 Overview",
    "📊 EDA",
    "🔗 Correlation",
    "⚠️ Risk Analysis",
    "🤖 ML Models",
    "🔮 Loan Predictor",
    "📋 Data Explorer",
])

with tabs[0]: overview.render(df)
with tabs[1]: eda.render(df)
with tabs[2]: correlation.render(df)
with tabs[3]: risk_dashboard.render(df)
with tabs[4]: ml_model.render(df_full)
with tabs[5]: predictor.render(df_full)
with tabs[6]: data_view.render(df)
