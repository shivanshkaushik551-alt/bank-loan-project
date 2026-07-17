"""Correlation & multivariate analysis page."""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

BLUE = "#2563eb"
NAVY = "#1e3a8a"

NUM_COLS = [
    "Age", "Annual_Income", "Monthly_Income", "Loan_Amount", "Loan_Term_Months",
    "Credit_Score", "Credit_Utilization", "Num_Credit_Lines", "Num_Open_Accounts",
    "Debt_to_Income_Ratio", "Employment_Years", "Dependents",
    "Months_Since_Delinquency", "Collateral_Value", "Existing_Loans",
]


def render(df: pd.DataFrame):

    num_df = df[[c for c in NUM_COLS if c in df.columns]].dropna()

    # ── 1. Correlation heatmap ──────────────────────────────────────────────────
    st.markdown('<div class="sec-title">🔥 Correlation Heatmap</div>', unsafe_allow_html=True)

    corr = num_df.corr()
    fig, ax = plt.subplots(figsize=(12, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
        center=0, ax=ax, linewidths=0.4, annot_kws={"size": 8},
        cbar_kws={"shrink": 0.8}
    )
    ax.set_title("Feature Correlation Matrix (Lower Triangle)", fontsize=14,
                 fontweight="bold", pad=14)
    plt.xticks(rotation=40, ha="right", fontsize=9)
    plt.yticks(fontsize=9)
    fig.tight_layout()
    st.pyplot(fig); plt.close()

    # ── 2. Top correlations with Loan_Amount ───────────────────────────────────
    st.markdown('<div class="sec-title">📊 Top Correlations with Loan Amount</div>', unsafe_allow_html=True)
    if "Loan_Amount" in corr:
        top_corr = corr["Loan_Amount"].drop("Loan_Amount").sort_values(key=abs, ascending=False).head(10)
        fig, ax = plt.subplots(figsize=(8, 4))
        colors = [BLUE if v > 0 else "#ef4444" for v in top_corr.values]
        bars = ax.barh(top_corr.index, top_corr.values, color=colors, edgecolor="white")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title("Top Correlations with Loan Amount", fontweight="bold", fontsize=12)
        ax.set_xlabel("Correlation Coefficient")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig); plt.close()

    # ── 3. Pair Plot ────────────────────────────────────────────────────────────
    st.markdown('<div class="sec-title">🔷 Pair Plot (key features)</div>', unsafe_allow_html=True)
    st.caption("Sampled to 400 rows for performance.")
    pair_features = ["Credit_Score", "Annual_Income", "Loan_Amount",
                     "Debt_to_Income_Ratio", "Employment_Years"]
    pair_df = df[[f for f in pair_features if f in df.columns] + ["Loan_Status"]].dropna()
    sample = pair_df.sample(min(400, len(pair_df)), random_state=42)

    fig = sns.pairplot(
        sample, hue="Loan_Status",
        palette={"Approved": "#10b981", "Rejected": "#ef4444"},
        plot_kws={"alpha": 0.35, "s": 14},
        diag_kind="kde",
    )
    fig.fig.suptitle("Pair Plot — Key Features", y=1.01, fontsize=13, fontweight="bold")
    st.pyplot(fig); plt.close()

    # ── 4. Clustermap ─────────────────────────────────────────────────────────
    st.markdown('<div class="sec-title">🗺️ Feature Cluster Map</div>', unsafe_allow_html=True)
    st.caption("Hierarchical clustering of features based on correlation.")
    subset = num_df[[c for c in ["Credit_Score", "Annual_Income", "Loan_Amount",
                                  "Debt_to_Income_Ratio", "Credit_Utilization",
                                  "Employment_Years", "Age", "Collateral_Value"] if c in num_df]]
    g = sns.clustermap(
        subset.corr(), cmap="coolwarm", center=0, annot=True, fmt=".2f",
        annot_kws={"size": 8}, figsize=(9, 7), linewidths=0.5
    )
    g.fig.suptitle("Hierarchical Cluster Map", fontsize=13, fontweight="bold", y=1.01)
    st.pyplot(g.fig); plt.close()
