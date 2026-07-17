"""Live Loan Approval Predictor page."""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer

APPROVED = "#10b981"
REJECTED = "#ef4444"
BLUE     = "#2563eb"
NAVY     = "#1e3a8a"

CAT_FEATURES = [
    "Gender", "Marital_Status", "Education", "Employment_Type",
    "Loan_Purpose", "Loan_Type", "Home_Ownership", "Risk_Category"
]
DROP_COLS = ["Applicant_ID", "Loan_Status", "Interest_Rate", "EMI"]


@st.cache_resource
def build_predictor(df):
    """Train a cached RF model for prediction."""
    data = df.copy()
    data["Target"] = (data["Loan_Status"] == "Approved").astype(int)
    label_maps = {}
    for col in CAT_FEATURES:
        if col in data.columns:
            le = LabelEncoder()
            data[col] = le.fit_transform(data[col].astype(str))
            label_maps[col] = le

    feat_cols = [c for c in data.columns if c not in DROP_COLS + ["Target"]]
    X = data[feat_cols]
    y = data["Target"]

    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X)
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X_imp)

    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    clf.fit(X_s, y)
    return clf, scaler, imputer, feat_cols, label_maps


def render(df: pd.DataFrame):
    st.markdown('<div class="sec-title">🔮 Loan Approval Predictor</div>', unsafe_allow_html=True)
    st.info("Enter the applicant's details below for an **instant approval prediction** powered by a Random Forest model trained on your dataset.")

    clf, scaler, imputer, feat_cols, label_maps = build_predictor(df)

    # ── Input form ─────────────────────────────────────────────────────────────
    with st.form("loan_form"):
        st.markdown("#### 👤 Applicant Demographics")
        d1, d2, d3, d4 = st.columns(4)
        with d1: age         = st.number_input("Age", 18, 70, 30)
        with d2: gender      = st.selectbox("Gender", ["Male", "Female"])
        with d3: marital     = st.selectbox("Marital Status", ["Single", "Married", "Divorced", "Widowed"])
        with d4: dependents  = st.number_input("Dependents", 0, 10, 0)

        st.markdown("#### 🎓 Education & Employment")
        e1, e2, e3, e4 = st.columns(4)
        with e1: education   = st.selectbox("Education", ["High School", "Bachelor's", "Master's", "PhD"])
        with e2: emp_type    = st.selectbox("Employment Type", ["Salaried", "Self-Employed", "Business Owner", "Freelancer"])
        with e3: emp_years   = st.slider("Employment Years", 0, 40, 5)
        with e4: annual_inc  = st.number_input("Annual Income (₹)", 10000, 500000, 60000, step=5000)

        st.markdown("#### 🏦 Loan Details")
        l1, l2, l3, l4 = st.columns(4)
        with l1: loan_amount = st.number_input("Loan Amount (₹)", 1000, 200000, 25000, step=1000)
        with l2: loan_term   = st.selectbox("Loan Term (months)", [12, 24, 36, 48, 60, 84])
        with l3: loan_purpose = st.selectbox("Loan Purpose", ["Home Improvement", "Debt Consolidation", "Education", "Medical", "Car Purchase", "Business", "Personal", "Vacation"])
        with l4: loan_type   = st.selectbox("Loan Type", ["Personal Loan", "Home Loan", "Auto Loan", "Education Loan", "Business Loan"])

        st.markdown("#### 📊 Credit Profile")
        c1, c2, c3, c4 = st.columns(4)
        with c1: credit_score = st.slider("Credit Score", 300, 850, 650)
        with c2: credit_util  = st.slider("Credit Utilization", 0.01, 0.99, 0.30)
        with c3: num_cl       = st.number_input("# Credit Lines", 1, 30, 5)
        with c4: open_accts   = st.number_input("# Open Accounts", 1, 15, 3)

        st.markdown("#### 🏠 Assets & Liabilities")
        a1, a2, a3, a4, a5 = st.columns(5)
        with a1: home_own     = st.selectbox("Home Ownership", ["Rent", "Own", "Mortgage", "Other"])
        with a2: exist_loans  = st.number_input("Existing Loans", 0, 10, 1)
        with a3: dti          = st.slider("Debt-to-Income Ratio", 0.01, 0.70, 0.25)
        with a4: collateral   = st.number_input("Collateral Value (₹)", 0, 500000, 0, step=5000)
        with a5: bankruptcies = st.selectbox("Bankruptcies", [0, 1, 2])

        st.markdown("#### ⚠️ Risk & Delinquency")
        r1, r2, r3 = st.columns(3)
        with r1: prev_def     = st.selectbox("Previous Defaults", [0, 1])
        with r2: months_del   = st.slider("Months Since Delinquency", 0, 120, 24)
        with r3: risk_cat     = st.selectbox("Risk Category", ["Low Risk", "Medium Risk", "High Risk", "Very High Risk"])

        submitted = st.form_submit_button("🔍 Predict Approval", use_container_width=True)

    if not submitted:
        return

    # Derive monthly income
    monthly_income = annual_inc // 12

    input_dict = {
        "Age": age, "Gender": gender, "Marital_Status": marital,
        "Dependents": dependents, "Education": education,
        "Employment_Type": emp_type, "Employment_Years": emp_years,
        "Annual_Income": annual_inc, "Monthly_Income": monthly_income,
        "Loan_Amount": loan_amount, "Loan_Term_Months": loan_term,
        "Loan_Purpose": loan_purpose, "Loan_Type": loan_type,
        "Credit_Score": credit_score, "Credit_Utilization": credit_util,
        "Num_Credit_Lines": num_cl, "Num_Open_Accounts": open_accts,
        "Previous_Defaults": prev_def, "Months_Since_Delinquency": months_del,
        "Bankruptcies": bankruptcies, "Home_Ownership": home_own,
        "Existing_Loans": exist_loans, "Debt_to_Income_Ratio": dti,
        "Collateral_Value": collateral, "Risk_Category": risk_cat,
    }

    input_df = pd.DataFrame([input_dict])
    for col in CAT_FEATURES:
        if col in label_maps and col in input_df.columns:
            le = label_maps[col]
            input_df[col] = input_df[col].apply(
                lambda x: le.transform([x])[0] if x in le.classes_ else 0
            )

    # Align columns
    for c in feat_cols:
        if c not in input_df.columns:
            input_df[c] = 0
    input_df = input_df[feat_cols]

    X_imp = imputer.transform(input_df)
    X_s   = scaler.transform(X_imp)
    pred  = clf.predict(X_s)[0]
    prob  = clf.predict_proba(X_s)[0][1]

    st.markdown("---")
    st.markdown("### 🏁 Prediction Result")

    if pred == 1:
        st.markdown(
            f'<div style="background:#dcfce7;border:2px solid #10b981;border-radius:14px;'
            f'padding:1.5rem;text-align:center;">'
            f'<div style="font-size:2rem;font-weight:800;color:#166534;">✅ LOAN APPROVED</div>'
            f'<div style="color:#166534;margin-top:6px;">Approval Probability: <b>{prob*100:.1f}%</b></div>'
            f'</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div style="background:#fee2e2;border:2px solid #ef4444;border-radius:14px;'
            f'padding:1.5rem;text-align:center;">'
            f'<div style="font-size:2rem;font-weight:800;color:#991b1b;">❌ LOAN REJECTED</div>'
            f'<div style="color:#991b1b;margin-top:6px;">Approval Probability: <b>{prob*100:.1f}%</b></div>'
            f'</div>',
            unsafe_allow_html=True
        )

    st.markdown("#### Approval Confidence")
    st.progress(float(prob))

    # Factor breakdown
    st.markdown("#### 🔍 Key Decision Factors")
    factor_data = {
        "Factor": ["Credit Score", "Annual Income", "Debt-to-Income Ratio",
                   "Previous Defaults", "Employment Years", "Collateral Value"],
        "Your Value": [credit_score, f"₹{annual_inc:,}", dti,
                       prev_def, emp_years, f"₹{collateral:,}"],
        "Signal": [
            "🟢 Good" if credit_score >= 700 else "🟡 Fair" if credit_score >= 580 else "🔴 Poor",
            "🟢 Good" if annual_inc >= 60000 else "🟡 Fair" if annual_inc >= 30000 else "🔴 Poor",
            "🟢 Good" if dti <= 0.25 else "🟡 Fair" if dti <= 0.40 else "🔴 Poor",
            "🟢 None" if prev_def == 0 else "🔴 Present",
            "🟢 Stable" if emp_years >= 3 else "🟡 Short",
            "🟢 Yes" if collateral > 0 else "🟡 None",
        ]
    }
    st.dataframe(pd.DataFrame(factor_data), use_container_width=True, hide_index=True)
