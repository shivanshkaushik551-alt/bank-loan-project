"""Risk Analysis Dashboard page."""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

APPROVED = "#10b981"
REJECTED = "#ef4444"
BLUE     = "#2563eb"
NAVY     = "#1e3a8a"
ORANGE   = "#f59e0b"
PURPLE   = "#8b5cf6"

RISK_COLORS = {
    "Low Risk":       "#10b981",
    "Medium Risk":    "#f59e0b",
    "High Risk":      "#ef4444",
    "Very High Risk": "#7f1d1d",
}


def render(df: pd.DataFrame):
    df = df.copy()

    # ── KPI row ────────────────────────────────────────────────────────────────
    low    = (df["Risk_Category"] == "Low Risk").sum()
    medium = (df["Risk_Category"] == "Medium Risk").sum()
    high   = (df["Risk_Category"] == "High Risk").sum()
    vhigh  = (df["Risk_Category"] == "Very High Risk").sum()
    default_rate = df["Previous_Defaults"].mean() * 100

    st.markdown('<div class="sec-title">⚠️ Risk Overview</div>', unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    for col, label, value, color in zip(
        [c1, c2, c3, c4, c5],
        ["Low Risk", "Medium Risk", "High Risk", "Very High Risk", "Default Rate"],
        [f"{low:,}", f"{medium:,}", f"{high:,}", f"{vhigh:,}", f"{default_rate:.1f}%"],
        ["#dcfce7", "#fef9c3", "#fee2e2", "#fde8e8", "#e0e7ff"]
    ):
        col.markdown(
            f'<div style="background:{color};border-radius:12px;padding:1rem;text-align:center;">'
            f'<div style="font-size:1.7rem;font-weight:800;">{value}</div>'
            f'<div style="font-size:0.78rem;color:#374151;margin-top:4px;">{label}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ── Row 1 ──────────────────────────────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="sec-title">Risk Category Distribution</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        rc = df["Risk_Category"].value_counts()
        colors = [RISK_COLORS.get(r, BLUE) for r in rc.index]
        wedges, _, autotexts = ax.pie(
            rc, labels=rc.index, autopct="%1.1f%%", colors=colors,
            startangle=90, wedgeprops=dict(edgecolor="white", linewidth=2)
        )
        for at in autotexts:
            at.set_fontsize(10); at.set_fontweight("bold")
        ax.set_title("Risk Category Breakdown", fontweight="bold", fontsize=12)
        fig.tight_layout(); st.pyplot(fig); plt.close()

    with col2:
        st.markdown('<div class="sec-title">Approval Rate by Risk Category</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        risk_order = ["Low Risk", "Medium Risk", "High Risk", "Very High Risk"]
        risk_pivot = df.groupby(["Risk_Category", "Loan_Status"]).size().unstack(fill_value=0)
        risk_pivot = risk_pivot.reindex([r for r in risk_order if r in risk_pivot.index])
        approval_r = risk_pivot.get("Approved", 0) / risk_pivot.sum(axis=1) * 100
        bars = ax.bar(approval_r.index, approval_r.values,
                      color=[RISK_COLORS.get(r, BLUE) for r in approval_r.index],
                      edgecolor="white", width=0.55)
        ax.bar_label(bars, fmt="%.1f%%", fontsize=9, fontweight="bold", padding=3)
        ax.set_ylabel("Approval Rate (%)")
        ax.set_title("Approval Rate by Risk Category", fontweight="bold", fontsize=12)
        ax.spines[["top", "right"]].set_visible(False)
        plt.xticks(rotation=20, ha="right", fontsize=9)
        fig.tight_layout(); st.pyplot(fig); plt.close()

    # ── Row 2 ──────────────────────────────────────────────────────────────────
    col3, col4 = st.columns(2)

    with col3:
        st.markdown('<div class="sec-title">Credit Score Distribution by Risk</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        for risk in risk_order:
            sub = df[df["Risk_Category"] == risk]["Credit_Score"]
            if len(sub) > 0:
                ax.hist(sub, bins=25, alpha=0.55, label=risk,
                        color=RISK_COLORS.get(risk, BLUE), edgecolor="white")
        ax.set_xlabel("Credit Score", fontsize=10)
        ax.set_ylabel("Frequency", fontsize=10)
        ax.set_title("Credit Score by Risk Category", fontweight="bold", fontsize=12)
        ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); st.pyplot(fig); plt.close()

    with col4:
        st.markdown('<div class="sec-title">DTI Ratio vs Credit Score</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        for risk in risk_order:
            sub = df[df["Risk_Category"] == risk]
            ax.scatter(sub["Credit_Score"], sub["Debt_to_Income_Ratio"],
                       alpha=0.30, s=16, color=RISK_COLORS.get(risk, BLUE), label=risk)
        ax.set_xlabel("Credit Score", fontsize=10)
        ax.set_ylabel("Debt-to-Income Ratio", fontsize=10)
        ax.set_title("DTI vs Credit Score", fontweight="bold", fontsize=12)
        ax.legend(fontsize=8, markerscale=2)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); st.pyplot(fig); plt.close()

    # ── Default Analysis ───────────────────────────────────────────────────────
    st.markdown('<div class="sec-title">🔴 Default & Bankruptcy Analysis</div>', unsafe_allow_html=True)
    col5, col6 = st.columns(2)

    with col5:
        fig, ax = plt.subplots(figsize=(6, 4))
        default_by_purpose = df.groupby("Loan_Purpose")["Previous_Defaults"].mean() * 100
        default_by_purpose = default_by_purpose.sort_values(ascending=True)
        colors = plt.cm.Reds(np.linspace(0.3, 0.85, len(default_by_purpose)))
        bars = ax.barh(default_by_purpose.index, default_by_purpose.values,
                       color=colors, edgecolor="white")
        ax.bar_label(bars, fmt="%.1f%%", fontsize=9, padding=3)
        ax.set_xlabel("Default Rate (%)", fontsize=10)
        ax.set_title("Default Rate by Loan Purpose", fontweight="bold", fontsize=12)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); st.pyplot(fig); plt.close()

    with col6:
        fig, ax = plt.subplots(figsize=(5, 4))
        bankrupt_counts = df["Bankruptcies"].value_counts().sort_index()
        ax.bar(bankrupt_counts.index.astype(str), bankrupt_counts.values,
               color=[APPROVED, ORANGE, REJECTED][:len(bankrupt_counts)], edgecolor="white", width=0.5)
        ax.set_xlabel("Number of Bankruptcies", fontsize=10)
        ax.set_ylabel("Count", fontsize=10)
        ax.set_title("Bankruptcy History Distribution", fontweight="bold", fontsize=12)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); st.pyplot(fig); plt.close()

    # ── Risk table ─────────────────────────────────────────────────────────────
    st.markdown('<div class="sec-title">📋 Risk Summary Table</div>', unsafe_allow_html=True)
    risk_summary = df.groupby("Risk_Category").agg(
        Count=("Loan_Amount", "count"),
        Avg_Credit_Score=("Credit_Score", "mean"),
        Avg_DTI=("Debt_to_Income_Ratio", "mean"),
        Avg_Income=("Annual_Income", "mean"),
        Default_Rate=("Previous_Defaults", "mean"),
        Approval_Rate=("Loan_Status", lambda x: (x == "Approved").mean()),
    ).round(3)
    risk_summary["Default_Rate"] = (risk_summary["Default_Rate"] * 100).round(1).astype(str) + "%"
    risk_summary["Approval_Rate"] = (risk_summary["Approval_Rate"] * 100).round(1).astype(str) + "%"
    risk_summary.columns = ["Count", "Avg Credit Score", "Avg DTI",
                             "Avg Income (₹)", "Default Rate", "Approval Rate"]
    st.dataframe(
        risk_summary.style.background_gradient(cmap="RdYlGn", subset=["Avg Credit Score"]),
        use_container_width=True
    )
