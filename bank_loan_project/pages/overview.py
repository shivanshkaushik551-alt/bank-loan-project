"""Overview / KPI summary page."""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

APPROVED  = "#10b981"
REJECTED  = "#ef4444"
BLUE      = "#2563eb"
NAVY      = "#1e3a8a"
PALETTE   = [BLUE, REJECTED, "#f59e0b", "#8b5cf6", "#06b6d4", "#ec4899", APPROVED, "#f97316"]


def kpi(label, value, delta=""):
    delta_html = f'<div class="kpi-delta">{delta}</div>' if delta else ""
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-val">{value}</div>'
        f'<div class="kpi-lbl">{label}</div>{delta_html}</div>',
        unsafe_allow_html=True,
    )


def render(df: pd.DataFrame):
    approved = df[df["Loan_Status"] == "Approved"]
    rejected = df[df["Loan_Status"] == "Rejected"]
    app_rate = len(approved) / len(df) * 100 if len(df) else 0
    avg_loan  = df["Loan_Amount"].mean()
    avg_credit = df["Credit_Score"].mean()
    total_disbursed = approved["Loan_Amount"].sum()

    # ── KPI Row ────────────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1: kpi("Total Applications",  f"{len(df):,}")
    with c2: kpi("Approved",            f"{len(approved):,}", "✅")
    with c3: kpi("Rejected",            f"{len(rejected):,}", "❌")
    with c4: kpi("Approval Rate",       f"{app_rate:.1f}%")
    with c5: kpi("Avg Loan Amount",     f"₹{avg_loan:,.0f}")
    with c6: kpi("Total Disbursed",     f"₹{total_disbursed/1e6:.1f}M")

    st.markdown("---")

    # ── Row 1: Pie + Bar ───────────────────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="sec-title">Loan Approval Distribution</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        counts = df["Loan_Status"].value_counts()
        colors = [APPROVED if s == "Approved" else REJECTED for s in counts.index]
        wedges, _, autotexts = ax.pie(
            counts, labels=counts.index, autopct="%1.1f%%",
            colors=colors, startangle=90,
            wedgeprops=dict(edgecolor="white", linewidth=2.5),
            pctdistance=0.75,
        )
        for at in autotexts:
            at.set_fontsize(12); at.set_fontweight("bold"); at.set_color("white")
        centre = plt.Circle((0, 0), 0.5, fc="white")
        ax.add_patch(centre)
        ax.text(0, 0, f"{app_rate:.0f}%\nApproved", ha="center", va="center",
                fontsize=13, fontweight="bold", color=NAVY)
        ax.set_title("Status Breakdown", fontsize=13, fontweight="bold", pad=12)
        fig.tight_layout()
        st.pyplot(fig); plt.close()

    with col2:
        st.markdown('<div class="sec-title">Applications by Loan Purpose</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        purpose_counts = df.groupby(["Loan_Purpose", "Loan_Status"]).size().unstack(fill_value=0)
        purpose_counts.plot(kind="barh", ax=ax, color=[APPROVED, REJECTED], edgecolor="white", width=0.7)
        ax.set_xlabel("Count", fontsize=10)
        ax.set_title("Purpose × Status", fontsize=13, fontweight="bold")
        ax.legend(title="Status", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig); plt.close()

    # ── Row 2: Loan Amount dist + Monthly trend ────────────────────────────────
    col3, col4 = st.columns(2)

    with col3:
        st.markdown('<div class="sec-title">Loan Amount Distribution</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        for status, color in [("Approved", APPROVED), ("Rejected", REJECTED)]:
            data = df[df["Loan_Status"] == status]["Loan_Amount"]
            ax.hist(data, bins=30, alpha=0.65, color=color, label=status, edgecolor="white")
        ax.axvline(avg_loan, color=NAVY, linestyle="--", linewidth=1.5, label=f"Mean ₹{avg_loan:,.0f}")
        ax.set_xlabel("Loan Amount (₹)", fontsize=10)
        ax.set_ylabel("Frequency", fontsize=10)
        ax.set_title("Loan Amount by Status", fontsize=13, fontweight="bold")
        ax.legend(fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig); plt.close()

    with col4:
        st.markdown('<div class="sec-title">Loan Type Distribution</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        lt_counts = df["Loan_Type"].value_counts()
        bars = ax.bar(lt_counts.index, lt_counts.values, color=PALETTE[:len(lt_counts)], edgecolor="white", width=0.6)
        ax.bar_label(bars, fontsize=9, fontweight="bold")
        ax.set_ylabel("Count", fontsize=10)
        ax.set_title("Applications by Loan Type", fontsize=13, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        plt.xticks(rotation=20, ha="right", fontsize=9)
        fig.tight_layout()
        st.pyplot(fig); plt.close()

    # ── Summary table ──────────────────────────────────────────────────────────
    st.markdown('<div class="sec-title">Key Averages by Loan Status</div>', unsafe_allow_html=True)
    summary = df.groupby("Loan_Status").agg(
        Applications=("Loan_Amount", "count"),
        Avg_Income=("Annual_Income", "mean"),
        Avg_Credit_Score=("Credit_Score", "mean"),
        Avg_Loan_Amount=("Loan_Amount", "mean"),
        Avg_DTI=("Debt_to_Income_Ratio", "mean"),
        Avg_Employment_Years=("Employment_Years", "mean"),
    ).round(2)
    summary.columns = ["Applications", "Avg Income (₹)", "Avg Credit Score",
                       "Avg Loan (₹)", "Avg DTI", "Avg Emp. Years"]
    st.dataframe(
        summary.style
               .background_gradient(cmap="Blues", axis=None)
               .format({"Avg Income (₹)": "₹{:,.0f}", "Avg Loan (₹)": "₹{:,.0f}",
                        "Avg DTI": "{:.3f}"}),
        use_container_width=True
    )
