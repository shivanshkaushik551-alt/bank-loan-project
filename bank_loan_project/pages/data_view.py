"""Data Explorer page — browse, search, filter, download."""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BLUE = "#2563eb"
NAVY = "#1e3a8a"


def render(df: pd.DataFrame):
    st.markdown('<div class="sec-title">📋 Data Explorer</div>', unsafe_allow_html=True)

    # ── Quick stats ────────────────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Rows",    f"{len(df):,}")
    col2.metric("Total Columns", f"{df.shape[1]}")
    col3.metric("Missing Values", f"{df.isnull().sum().sum():,}")
    col4.metric("Duplicate Rows", f"{df.duplicated().sum():,}")

    st.markdown("---")

    # ── Column selector ────────────────────────────────────────────────────────
    st.markdown('<div class="sec-title">🔎 Browse & Filter</div>', unsafe_allow_html=True)
    all_cols = df.columns.tolist()
    sel_cols = st.multiselect("Choose columns to display", all_cols, default=all_cols[:10])

    search_col = st.selectbox("Search within column", ["— None —"] + all_cols)
    search_val = ""
    if search_col != "— None —":
        search_val = st.text_input(f"Search value in '{search_col}'")

    display_df = df[sel_cols] if sel_cols else df
    if search_val and search_col in df.columns:
        mask = df[search_col].astype(str).str.contains(search_val, case=False, na=False)
        display_df = df.loc[mask, sel_cols] if sel_cols else df[mask]

    st.dataframe(display_df.reset_index(drop=True), use_container_width=True, height=420)
    st.caption(f"Showing {len(display_df):,} rows")

    # ── Descriptive statistics ─────────────────────────────────────────────────
    st.markdown('<div class="sec-title">📊 Descriptive Statistics</div>', unsafe_allow_html=True)
    tab1, tab2 = st.tabs(["Numerical", "Categorical"])
    with tab1:
        st.dataframe(df.describe().round(3), use_container_width=True)
    with tab2:
        cat_cols = df.select_dtypes(include="object").columns.tolist()
        cat_stats = pd.DataFrame({
            "Unique Values": df[cat_cols].nunique(),
            "Most Frequent": [df[c].mode()[0] for c in cat_cols],
            "Frequency":     [df[c].value_counts().iloc[0] for c in cat_cols],
            "Missing":       df[cat_cols].isnull().sum(),
        })
        st.dataframe(cat_stats, use_container_width=True)

    # ── Missing value heatmap ──────────────────────────────────────────────────
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        st.markdown('<div class="sec-title">⚠️ Missing Values</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.bar(missing.index, missing.values, color=BLUE, edgecolor="white")
        ax.set_ylabel("Missing Count")
        ax.set_title("Missing Values per Column", fontweight="bold", fontsize=12)
        ax.spines[["top", "right"]].set_visible(False)
        plt.xticks(rotation=30, ha="right")
        fig.tight_layout()
        st.pyplot(fig); plt.close()
    else:
        st.success("✅ No missing values in the current filtered dataset!")

    # ── Download ───────────────────────────────────────────────────────────────
    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Full Dataset (CSV)", csv,
            file_name="loan_data.csv", mime="text/csv",
            use_container_width=True
        )
    with c2:
        filtered_csv = display_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Filtered View (CSV)", filtered_csv,
            file_name="loan_data_filtered.csv", mime="text/csv",
            use_container_width=True
        )
