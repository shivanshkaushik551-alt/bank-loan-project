"""
Synthetic Bank Loan Dataset Generator
Generates realistic loan application data for analysis.
"""

import pandas as pd
import numpy as np


def generate_loan_data(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    np.random.seed(seed)

    # ── Demographics ──────────────────────────────────────────────────────────
    ages = np.random.randint(21, 65, n)
    genders = np.random.choice(["Male", "Female"], n, p=[0.55, 0.45])
    marital = np.random.choice(["Single", "Married", "Divorced", "Widowed"], n,
                               p=[0.35, 0.45, 0.15, 0.05])
    education = np.random.choice(
        ["High School", "Bachelor's", "Master's", "PhD"], n,
        p=[0.25, 0.45, 0.22, 0.08]
    )
    dependents = np.random.randint(0, 5, n)

    # ── Employment & Income ───────────────────────────────────────────────────
    employment_type = np.random.choice(
        ["Salaried", "Self-Employed", "Business Owner", "Freelancer"], n,
        p=[0.55, 0.25, 0.12, 0.08]
    )
    employment_years = np.random.randint(0, 35, n)
    annual_income = np.random.randint(20000, 200000, n)
    monthly_income = (annual_income / 12).astype(int)

    # ── Loan Details ──────────────────────────────────────────────────────────
    loan_amounts = np.random.randint(5000, 75000, n)
    loan_terms = np.random.choice([12, 24, 36, 48, 60, 84], n,
                                  p=[0.10, 0.20, 0.30, 0.20, 0.15, 0.05])
    loan_purpose = np.random.choice(
        ["Home Improvement", "Debt Consolidation", "Education",
         "Medical", "Car Purchase", "Business", "Personal", "Vacation"], n,
        p=[0.20, 0.22, 0.10, 0.08, 0.15, 0.10, 0.10, 0.05]
    )
    loan_type = np.random.choice(
        ["Personal Loan", "Home Loan", "Auto Loan", "Education Loan", "Business Loan"], n,
        p=[0.30, 0.25, 0.20, 0.15, 0.10]
    )

    # ── Credit Profile ────────────────────────────────────────────────────────
    credit_scores = np.random.randint(300, 850, n)
    num_credit_lines = np.random.randint(1, 20, n)
    num_open_accounts = np.random.randint(1, 10, n)
    credit_utilization = np.round(np.random.uniform(0.01, 0.95, n), 2)
    previous_defaults = np.random.choice([0, 1], n, p=[0.80, 0.20])
    months_since_delinq = np.random.randint(0, 120, n)
    bankruptcies = np.random.choice([0, 1, 2], n, p=[0.88, 0.10, 0.02])

    # ── Assets & Liabilities ──────────────────────────────────────────────────
    home_ownership = np.random.choice(["Rent", "Own", "Mortgage", "Other"], n,
                                      p=[0.35, 0.25, 0.35, 0.05])
    existing_loans = np.random.randint(0, 5, n)
    debt_to_income = np.round(np.random.uniform(0.05, 0.60, n), 2)
    collateral_value = np.random.randint(0, 150000, n)

    # ── Approval Logic ────────────────────────────────────────────────────────
    score = (
        (credit_scores - 300) / 550 * 0.35
        + (annual_income / 200000) * 0.20
        - debt_to_income * 0.20
        + (employment_years / 35) * 0.10
        - previous_defaults * 0.15
        - credit_utilization * 0.05
        - bankruptcies * 0.08
        + np.random.normal(0, 0.04, n)
    )
    loan_status = np.where(score > 0.38, "Approved", "Rejected")

    # ── Interest Rate (only for approved) ─────────────────────────────────────
    base_rate = 15 - (credit_scores - 300) / 550 * 10 + debt_to_income * 6
    interest_rates = np.where(
        loan_status == "Approved",
        np.round(np.clip(base_rate + np.random.normal(0, 0.5, n), 3.0, 28.0), 2),
        np.nan,
    )

    # ── EMI calculation (for approved) ────────────────────────────────────────
    monthly_rate = interest_rates / 100 / 12
    emi = np.where(
        loan_status == "Approved",
        np.round(
            loan_amounts * monthly_rate * (1 + monthly_rate) ** loan_terms
            / ((1 + monthly_rate) ** loan_terms - 1), 2
        ),
        np.nan,
    )

    # ── Risk Category ─────────────────────────────────────────────────────────
    risk = np.select(
        [credit_scores >= 750, credit_scores >= 650, credit_scores >= 550],
        ["Low Risk", "Medium Risk", "High Risk"],
        default="Very High Risk"
    )

    df = pd.DataFrame({
        "Applicant_ID": [f"LOAN{str(i+1).zfill(5)}" for i in range(n)],
        "Age": ages,
        "Gender": genders,
        "Marital_Status": marital,
        "Dependents": dependents,
        "Education": education,
        "Employment_Type": employment_type,
        "Employment_Years": employment_years,
        "Annual_Income": annual_income,
        "Monthly_Income": monthly_income,
        "Loan_Amount": loan_amounts,
        "Loan_Term_Months": loan_terms,
        "Loan_Purpose": loan_purpose,
        "Loan_Type": loan_type,
        "Credit_Score": credit_scores,
        "Credit_Utilization": credit_utilization,
        "Num_Credit_Lines": num_credit_lines,
        "Num_Open_Accounts": num_open_accounts,
        "Previous_Defaults": previous_defaults,
        "Months_Since_Delinquency": months_since_delinq,
        "Bankruptcies": bankruptcies,
        "Home_Ownership": home_ownership,
        "Existing_Loans": existing_loans,
        "Debt_to_Income_Ratio": debt_to_income,
        "Collateral_Value": collateral_value,
        "Interest_Rate": interest_rates,
        "EMI": emi,
        "Risk_Category": risk,
        "Loan_Status": loan_status,
    })
    return df


if __name__ == "__main__":
    df = generate_loan_data(2000)
    df.to_csv("loan_data.csv", index=False)
    print(f"✅ Dataset: {df.shape[0]} rows × {df.shape[1]} cols")
    print(df["Loan_Status"].value_counts())
