"""
Utility helpers: preprocessing, model training, evaluation.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, roc_auc_score, classification_report,
    confusion_matrix, roc_curve, precision_score, recall_score, f1_score
)


CAT_FEATURES = [
    "Gender", "Marital_Status", "Education", "Employment_Type",
    "Loan_Purpose", "Loan_Type", "Home_Ownership", "Risk_Category"
]

DROP_COLS = ["Applicant_ID", "Loan_Status", "Interest_Rate", "EMI"]


def preprocess(df: pd.DataFrame):
    """Encode categoricals, return X, y, feature names."""
    data = df.copy()
    data["Target"] = (data["Loan_Status"] == "Approved").astype(int)

    le = LabelEncoder()
    for col in CAT_FEATURES:
        if col in data.columns:
            data[col] = le.fit_transform(data[col].astype(str))

    feature_cols = [c for c in data.columns if c not in DROP_COLS + ["Target"]]
    X = data[feature_cols]
    y = data["Target"]
    return X, y, feature_cols


def train_model(df: pd.DataFrame, model_name: str, test_size: float = 0.2):
    """Train selected model, return metrics dict."""
    X, y, feat_cols = preprocess(df)

    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_imp, y, test_size=test_size, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=120, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "SVM": SVC(probability=True, random_state=42),
    }
    clf = models[model_name]
    clf.fit(X_train_s, y_train)

    y_pred = clf.predict(X_test_s)
    y_prob = clf.predict_proba(X_test_s)[:, 1]

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    cv_scores = cross_val_score(clf, X_train_s, y_train, cv=5, scoring="accuracy")

    result = {
        "model": clf,
        "scaler": scaler,
        "imputer": imputer,
        "feature_cols": feat_cols,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "auc": roc_auc_score(y_test, y_prob),
        "cm": confusion_matrix(y_test, y_pred),
        "fpr": fpr,
        "tpr": tpr,
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std(),
        "report": classification_report(y_test, y_pred,
                                        target_names=["Rejected", "Approved"],
                                        output_dict=True),
        "feature_importance": (
            clf.feature_importances_ if hasattr(clf, "feature_importances_") else None
        ),
        "feat_names": feat_cols,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }
    return result
