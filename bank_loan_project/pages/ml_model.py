"""Machine Learning Model Training & Evaluation page."""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

BLUE  = "#2563eb"
NAVY  = "#1e3a8a"
GREEN = "#10b981"
RED   = "#ef4444"


def render(df: pd.DataFrame):
    st.markdown('<div class="sec-title">🤖 Train & Evaluate ML Models</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        model_name = st.selectbox(
            "Select Model",
            ["Random Forest", "Gradient Boosting", "Logistic Regression", "SVM"]
        )
    with col2:
        test_size = st.slider("Test Set Size (%)", 10, 40, 20) / 100
    with col3:
        st.markdown("<br>", unsafe_allow_html=True)
        train_btn = st.button("🚀 Train Model", use_container_width=True)

    if not train_btn:
        st.info("👆 Configure your model above and click **Train Model** to begin.")
        return

    with st.spinner(f"Training {model_name}…"):
        from utils.helpers import train_model
        results = train_model(df, model_name, test_size)

    # ── Metrics row ────────────────────────────────────────────────────────────
    st.success(f"✅ **{model_name}** trained successfully!")
    st.markdown('<div class="sec-title">📊 Performance Metrics</div>', unsafe_allow_html=True)

    m1, m2, m3, m4, m5 = st.columns(5)
    for col, label, value in zip(
        [m1, m2, m3, m4, m5],
        ["Accuracy", "Precision", "Recall", "F1 Score", "AUC-ROC"],
        [results["accuracy"], results["precision"], results["recall"],
         results["f1"], results["auc"]],
    ):
        col.metric(label, f"{value:.4f}")

    st.caption(f"5-Fold CV Accuracy: **{results['cv_mean']:.4f}** ± {results['cv_std']:.4f}")

    # ── Confusion matrix + ROC ─────────────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="sec-title">Confusion Matrix</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        cm = results["cm"]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Rejected", "Approved"],
                    yticklabels=["Rejected", "Approved"],
                    linewidths=1, cbar=False, annot_kws={"size": 14, "weight": "bold"})
        ax.set_xlabel("Predicted", fontsize=11, fontweight="bold")
        ax.set_ylabel("Actual", fontsize=11, fontweight="bold")
        ax.set_title("Confusion Matrix", fontsize=13, fontweight="bold")
        fig.tight_layout(); st.pyplot(fig); plt.close()

    with col2:
        st.markdown('<div class="sec-title">ROC Curve</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(results["fpr"], results["tpr"], color=BLUE, lw=2.5,
                label=f"AUC = {results['auc']:.4f}")
        ax.fill_between(results["fpr"], results["tpr"], alpha=0.10, color=BLUE)
        ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random Classifier")
        ax.set_xlabel("False Positive Rate", fontsize=10)
        ax.set_ylabel("True Positive Rate", fontsize=10)
        ax.set_title("ROC Curve", fontsize=13, fontweight="bold")
        ax.legend(loc="lower right", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); st.pyplot(fig); plt.close()

    # ── Feature Importance ─────────────────────────────────────────────────────
    if results["feature_importance"] is not None:
        st.markdown('<div class="sec-title">🎯 Feature Importances</div>', unsafe_allow_html=True)
        imp_df = pd.DataFrame({
            "Feature": results["feat_names"],
            "Importance": results["feature_importance"]
        }).sort_values("Importance", ascending=True).tail(15)

        fig, ax = plt.subplots(figsize=(9, 5))
        colors = plt.cm.Blues(np.linspace(0.35, 0.85, len(imp_df)))
        bars = ax.barh(imp_df["Feature"], imp_df["Importance"], color=colors, edgecolor="white")
        ax.bar_label(bars, fmt="%.4f", fontsize=8, padding=3)
        ax.set_title(f"Top Feature Importances — {model_name}", fontsize=13, fontweight="bold")
        ax.set_xlabel("Importance Score")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); st.pyplot(fig); plt.close()

    # ── Classification Report ──────────────────────────────────────────────────
    st.markdown('<div class="sec-title">📋 Classification Report</div>', unsafe_allow_html=True)
    report_df = pd.DataFrame(results["report"]).transpose().round(4)
    st.dataframe(
        report_df.style.background_gradient(cmap="Greens", subset=["precision", "recall", "f1-score"]),
        use_container_width=True
    )

    # ── Model comparison ───────────────────────────────────────────────────────
    st.markdown('<div class="sec-title">⚖️ Compare All Models</div>', unsafe_allow_html=True)
    if st.button("🔄 Run All Models & Compare"):
        with st.spinner("Training all models…"):
            all_models = ["Random Forest", "Gradient Boosting", "Logistic Regression", "SVM"]
            rows = []
            for m in all_models:
                r = train_model(df, m, test_size)
                rows.append({
                    "Model": m,
                    "Accuracy": round(r["accuracy"], 4),
                    "Precision": round(r["precision"], 4),
                    "Recall": round(r["recall"], 4),
                    "F1 Score": round(r["f1"], 4),
                    "AUC-ROC": round(r["auc"], 4),
                    "CV Mean": round(r["cv_mean"], 4),
                })

        comp_df = pd.DataFrame(rows).set_index("Model")
        st.dataframe(
            comp_df.style
                   .highlight_max(color="#bbf7d0", axis=0)
                   .highlight_min(color="#fecaca", axis=0),
            use_container_width=True
        )

        fig, ax = plt.subplots(figsize=(10, 4))
        x = np.arange(len(all_models))
        metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "AUC-ROC"]
        width = 0.15
        for i, metric in enumerate(metrics):
            ax.bar(x + i * width, comp_df[metric], width, label=metric, edgecolor="white")
        ax.set_xticks(x + width * 2)
        ax.set_xticklabels(all_models, fontsize=10)
        ax.set_ylim(0.5, 1.05)
        ax.set_ylabel("Score")
        ax.set_title("Model Comparison", fontsize=13, fontweight="bold")
        ax.legend(fontsize=8, loc="lower right")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); st.pyplot(fig); plt.close()
