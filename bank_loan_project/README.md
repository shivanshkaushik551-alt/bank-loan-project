# 🏦 Bank Loan Analysis Dashboard

A **complete intermediate-level Data Analytics project** built with Python & Streamlit.
Covers synthetic data generation → EDA → Risk Analysis → Correlation → ML modelling → Live prediction.

---

## 📁 Project Structure

```
bank_loan_project/
├── app.py                    ← Main Streamlit entry point
├── requirements.txt          ← Python dependencies
├── README.md                 ← This file
├── utils/
│   ├── __init__.py
│   ├── data_generator.py     ← Synthetic dataset (2000 rows, 29 columns)
│   └── helpers.py            ← ML preprocessing & training utilities
└── pages/
    ├── __init__.py
    ├── overview.py           ← KPI dashboard & summary charts
    ├── eda.py                ← Exploratory Data Analysis
    ├── correlation.py        ← Heatmap, pair plot, cluster map
    ├── risk_dashboard.py     ← Risk category & default analysis
    ├── ml_model.py           ← Train & evaluate 4 ML models
    ├── predictor.py          ← Live loan approval predictor
    └── data_view.py          ← Browse, search & download data
```

---

## 🚀 Quick Start

### 1. Create & activate a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the dashboard
```bash
streamlit run app.py
```
Opens at **http://localhost:8501**

---

## 📊 Dashboard Tabs (7 Pages)

| Tab | Description |
|-----|-------------|
| 🏠 **Overview** | KPI cards, status pie chart, loan purpose breakdown, summary table |
| 📊 **EDA** | Categorical explorer, numerical distributions, KDE, box plots, age group analysis, scatter |
| 🔗 **Correlation** | Full heatmap, top-N correlations, pair plot, hierarchical cluster map |
| ⚠️ **Risk Analysis** | Risk category KPIs, approval by risk, default rates, bankruptcy distribution |
| 🤖 **ML Models** | Train Random Forest / Gradient Boosting / Logistic Regression / SVM; confusion matrix, ROC, feature importance, model comparison |
| 🔮 **Loan Predictor** | 25-field form → instant approval prediction with confidence score & factor breakdown |
| 📋 **Data Explorer** | Browse, column selector, in-table search, descriptive stats, download CSV |

---

## 🧠 Dataset Features (29 columns)

| Category | Features |
|----------|----------|
| Demographics | Age, Gender, Marital Status, Dependents, Education |
| Employment | Employment Type, Employment Years, Annual Income, Monthly Income |
| Loan | Loan Amount, Term, Purpose, Type |
| Credit | Credit Score, Utilization, # Credit Lines, # Open Accounts |
| Risk | Previous Defaults, Months Since Delinquency, Bankruptcies, Risk Category |
| Assets | Home Ownership, Existing Loans, DTI Ratio, Collateral Value |
| Targets | Loan Status (Approved/Rejected), Interest Rate, EMI |

---

## 🤖 ML Models Available

- **Random Forest** — ensemble of decision trees (best overall)
- **Gradient Boosting** — sequential boosting classifier
- **Logistic Regression** — interpretable linear baseline
- **SVM** — support vector machine with RBF kernel

**Metrics reported:** Accuracy, Precision, Recall, F1 Score, AUC-ROC, 5-Fold CV

---

## 🛠️ Tech Stack

| Library | Role |
|---------|------|
| `streamlit` | Interactive multi-page dashboard UI |
| `pandas` | Data wrangling & aggregation |
| `numpy` | Numerical operations & synthetic data |
| `matplotlib` | Custom charts & plots |
| `seaborn` | Statistical visualizations |
| `scikit-learn` | ML models, preprocessing, evaluation |

---

## 💡 Possible Extensions

- Upload your own real loan CSV via the sidebar
- Add SHAP explainability (pip install shap)
- Deploy to Streamlit Cloud for free
- Connect to a SQLite / PostgreSQL database
- Add email alerts for rejected applications
