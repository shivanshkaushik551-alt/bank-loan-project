"""Exploratory Data Analysis page."""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

APPROVED = "#10b981"
REJECTED = "#ef4444"
BLUE     = "#2563eb"
NAVY     = "#1e3a8a"


def render(df: pd.DataFrame):

    # ── 1. Categorical Explorer ────────────────────────────────────────────────
    st.markdown('<div class="sec-title">📂 Categorical Feature Explorer</div>', unsafe_allow_html=True)

    cat_cols = ["Loan_Purpose", "Loan_Type", "Education", "Employment_Type",
                "Home_Ownership", "Gender", "Marital_Status", "Risk_Category"]
    sel_cat = st.selectbox("Select a categorical feature", cat_cols, key="cat_sel")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    # Count chart
    counts = df[sel_cat].value_counts()
    colors = plt.cm.Blues(np.linspace(0.4, 0.85, len(counts)))
    bars = axes[0].barh(counts.index, counts.values, color=colors[::-1], edgecolor="white")
    axes[0].bar_label(bars, fmt="%d", fontsize=9, padding=3)
    axes[0].set_title(f"{sel_cat} — Count", fontweight="bold", fontsize=12)
    axes[0].spines[["top", "right"]].set_visible(False)

    # Status breakdown
    pivot = df.groupby([sel_cat, "Loan_Status"]).size().unstack(fill_value=0)
    if "Approved" not in pivot.columns: pivot["Approved"] = 0
    if "Rejected" not in pivot.columns: pivot["Rejected"] = 0
    pivot[["Approved", "Rejected"]].plot(
        kind="barh", ax=axes[1],
        color=[APPROVED, REJECTED], edgecolor="white", width=0.65
    )
    axes[1].set_title(f"{sel_cat} — Approval Breakdown", fontweight="bold", fontsize=12)
    axes[1].set_xlabel("Count")
    axes[1].legend(title="Status", fontsize=9)
    axes[1].spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # ── 2. Numerical Explorer ──────────────────────────────────────────────────
    st.markdown('<div class="sec-title">📈 Numerical Feature Explorer</div>', unsafe_allow_html=True)

    num_cols = ["Annual_Income", "Credit_Score", "Loan_Amount", "Debt_to_Income_Ratio",
                "Age", "Employment_Years", "Credit_Utilization", "Collateral_Value",
                "Monthly_Income", "Num_Credit_Lines"]
    sel_num = st.selectbox("Select a numerical feature", num_cols, key="num_sel")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # Histogram
    for status, color in [("Approved", APPROVED), ("Rejected", REJECTED)]:
        sub = df[df["Loan_Status"] == status][sel_num].dropna()
        axes[0].hist(sub, bins=30, alpha=0.65, color=color, label=status, edgecolor="white")
    axes[0].set_title(f"{sel_num} — Distribution", fontweight="bold", fontsize=12)
    axes[0].set_xlabel(sel_num); axes[0].set_ylabel("Frequency")
    axes[0].legend(fontsize=9)
    axes[0].spines[["top", "right"]].set_visible(False)

    # KDE
    for status, color in [("Approved", APPROVED), ("Rejected", REJECTED)]:
        sub = df[df["Loan_Status"] == status][sel_num].dropna()
        if len(sub) > 1:
            sub.plot.kde(ax=axes[1], color=color, linewidth=2, label=status)
    axes[1].set_title(f"{sel_num} — KDE", fontweight="bold", fontsize=12)
    axes[1].set_xlabel(sel_num)
    axes[1].legend(fontsize=9)
    axes[1].spines[["top", "right"]].set_visible(False)

    # Box
    groups = [df[df["Loan_Status"] == s][sel_num].dropna().values
              for s in ["Approved", "Rejected"]]
    # tick_labels used for matplotlib>=3.9 compatibility (replaces deprecated labels=)
    bp = axes[2].boxplot(groups, tick_labels=["Approved", "Rejected"], patch_artist=True,
                         medianprops=dict(color=NAVY, linewidth=2))
    bp["boxes"][0].set_facecolor("#bbf7d0")
    bp["boxes"][1].set_facecolor("#fecaca")
    axes[2].set_title(f"{sel_num} — Box Plot", fontweight="bold", fontsize=12)
    axes[2].spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # ── 3. Age groups analysis ─────────────────────────────────────────────────
    st.markdown('<div class="sec-title">👥 Age Group Analysis</div>', unsafe_allow_html=True)

    df2 = df.copy()
    df2["Age_Group"] = pd.cut(df2["Age"], bins=[20, 30, 40, 50, 60, 70],
                               labels=["21-30", "31-40", "41-50", "51-60", "61+"])
    age_pivot = df2.groupby(["Age_Group", "Loan_Status"]).size().unstack(fill_value=0)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    age_pivot.plot(kind="bar", ax=axes[0], color=[APPROVED, REJECTED],
                   edgecolor="white", rot=0, width=0.7)
    axes[0].set_title("Applications by Age Group", fontweight="bold", fontsize=12)
    axes[0].set_xlabel("Age Group"); axes[0].set_ylabel("Count")
    axes[0].legend(title="Status", fontsize=9)
    axes[0].spines[["top", "right"]].set_visible(False)

    approval_rate = age_pivot["Approved"] / age_pivot.sum(axis=1) * 100
    axes[1].plot(approval_rate.index.astype(str), approval_rate.values,
                 marker="o", color=BLUE, linewidth=2.5, markersize=8, markerfacecolor=NAVY)
    axes[1].fill_between(range(len(approval_rate)), approval_rate.values, alpha=0.15, color=BLUE)
    axes[1].set_title("Approval Rate by Age Group", fontweight="bold", fontsize=12)
    axes[1].set_xlabel("Age Group"); axes[1].set_ylabel("Approval Rate (%)")
    axes[1].spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # ── 4. Scatter ─────────────────────────────────────────────────────────────
    st.markdown('<div class="sec-title">🔵 Scatter Analysis</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1: x_axis = st.selectbox("X axis", num_cols, index=4, key="sx")
    with c2: y_axis = st.selectbox("Y axis", num_cols, index=0, key="sy")

    fig, ax = plt.subplots(figsize=(9, 5))
    for status, color in [("Approved", APPROVED), ("Rejected", REJECTED)]:
        sub = df[df["Loan_Status"] == status]
        ax.scatter(sub[x_axis], sub[y_axis], alpha=0.30, s=18, color=color, label=status)
    ax.set_xlabel(x_axis, fontsize=11); ax.set_ylabel(y_axis, fontsize=11)
    ax.set_title(f"{x_axis} vs {y_axis}", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig); plt.close()
