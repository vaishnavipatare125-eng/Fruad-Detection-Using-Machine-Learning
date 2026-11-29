"""
Fraud Detection using Machine Learning
========================================
End-to-end project: synthetic transaction data -> feature engineering ->
model training (Logistic Regression + Random Forest) -> evaluation ->
export of a lightweight scoring model (coefficients) for the live dashboard.

Run:
    python fraud_detection.py

Outputs (in ./output/):
    transactions.csv        -> synthetic dataset used for training
    model_metrics.json      -> accuracy / precision / recall / F1 / ROC-AUC
    logreg_coefficients.json-> trained logistic regression weights (used by
                                the live dashboard to score transactions
                                instantly in the browser, no server needed)
    confusion_matrix.png    -> visual evaluation output
    roc_curve.png           -> visual evaluation output
    fraud_model.pkl         -> saved Random Forest model (best performer)
"""

import json
import os
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
OUT_DIR = "output"
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Generate a realistic synthetic transaction dataset
# ---------------------------------------------------------------------------
def generate_dataset(n_samples=20000, fraud_rate=0.03):
    """
    Creates a synthetic but realistic credit-card style transaction dataset.
    Fraudulent transactions are simulated with different statistical
    patterns (higher amount, odd hours, higher velocity, new merchant,
    distance from home) so the model has real signal to learn from -
    mirroring how real fraud datasets (e.g. Kaggle's ULB Credit Card set)
    behave, without needing to download anything.
    """
    n_fraud = int(n_samples * fraud_rate)
    n_legit = n_samples - n_fraud

    def make_block(n, is_fraud):
        if is_fraud:
            amount = np.random.exponential(scale=450, size=n) + 50
            hour = np.random.choice(
                range(24), size=n,
                p=_night_weighted_probs()  # fraud skews to odd hours
            )
            txn_velocity_1h = np.random.poisson(4, size=n)       # rapid-fire txns
            distance_from_home_km = np.abs(np.random.normal(180, 90, size=n))
            merchant_risk_score = np.random.beta(4, 2, size=n)   # riskier merchants
            is_new_merchant = np.random.binomial(1, 0.7, size=n)
            account_age_days = np.random.exponential(scale=120, size=n)
        else:
            amount = np.random.exponential(scale=60, size=n) + 5
            hour = np.random.choice(range(24), size=n, p=_day_weighted_probs())
            txn_velocity_1h = np.random.poisson(0.6, size=n)
            distance_from_home_km = np.abs(np.random.normal(8, 12, size=n))
            merchant_risk_score = np.random.beta(2, 5, size=n)
            is_new_merchant = np.random.binomial(1, 0.08, size=n)
            account_age_days = np.random.exponential(scale=800, size=n) + 30

        return pd.DataFrame({
            "amount": amount,
            "hour": hour,
            "txn_velocity_1h": txn_velocity_1h,
            "distance_from_home_km": distance_from_home_km,
            "merchant_risk_score": merchant_risk_score,
            "is_new_merchant": is_new_merchant,
            "account_age_days": account_age_days,
            "is_fraud": is_fraud,
        })

    df = pd.concat([make_block(n_legit, 0), make_block(n_fraud, 1)], ignore_index=True)
    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    df["transaction_id"] = [f"TXN{100000+i}" for i in range(len(df))]
    cols = ["transaction_id"] + [c for c in df.columns if c != "transaction_id"]
    return df[cols]


def _night_weighted_probs():
    w = np.array([3 if (h <= 5 or h >= 22) else 1 for h in range(24)], dtype=float)
    return w / w.sum()


def _day_weighted_probs():
    w = np.array([0.3 if (h <= 5) else (2.5 if 9 <= h <= 21 else 1) for h in range(24)], dtype=float)
    return w / w.sum()


# ---------------------------------------------------------------------------
# 2. Train models
# ---------------------------------------------------------------------------
def train_and_evaluate(df):
    feature_cols = [
        "amount", "hour", "txn_velocity_1h", "distance_from_home_km",
        "merchant_risk_score", "is_new_merchant", "account_age_days",
    ]
    X = df[feature_cols]
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # --- Logistic Regression (fast, interpretable, powers the live dashboard) ---
    logreg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    logreg.fit(X_train_s, y_train)
    logreg_probs = logreg.predict_proba(X_test_s)[:, 1]
    logreg_preds = (logreg_probs >= 0.5).astype(int)

    # --- Random Forest (higher accuracy, saved as the production model) ---
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=10, class_weight="balanced_subsample",
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    rf_probs = rf.predict_proba(X_test)[:, 1]
    rf_preds = (rf_probs >= 0.5).astype(int)

    metrics = {}
    for name, y_pred, y_prob in [("logistic_regression", logreg_preds, logreg_probs),
                                  ("random_forest", rf_preds, rf_probs)]:
        metrics[name] = {
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "precision": round(precision_score(y_test, y_pred), 4),
            "recall": round(recall_score(y_test, y_pred), 4),
            "f1_score": round(f1_score(y_test, y_pred), 4),
            "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
        }
        print(f"\n--- {name} ---")
        print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

    with open(os.path.join(OUT_DIR, "model_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # Export logistic regression weights -> used for instant client-side
    # scoring in the live dashboard (no backend needed for the demo).
    coef_export = {
        "features": feature_cols,
        "weights": logreg.coef_[0].round(5).tolist(),
        "intercept": round(float(logreg.intercept_[0]), 5),
        "scaler_mean": scaler.mean_.round(5).tolist(),
        "scaler_scale": scaler.scale_.round(5).tolist(),
    }
    with open(os.path.join(OUT_DIR, "logreg_coefficients.json"), "w") as f:
        json.dump(coef_export, f, indent=2)

    # Save the best model (Random Forest) for production use
    with open(os.path.join(OUT_DIR, "fraud_model.pkl"), "wb") as f:
        pickle.dump({"model": rf, "scaler": scaler, "features": feature_cols}, f)

    _plot_confusion_matrix(y_test, rf_preds)
    _plot_roc_curve(y_test, rf_probs, logreg_probs)

    return metrics


def _plot_confusion_matrix(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Legit", "Fraud"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Legit", "Fraud"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix - Random Forest")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"), dpi=150)
    plt.close(fig)


def _plot_roc_curve(y_test, rf_probs, logreg_probs):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name, probs in [("Random Forest", rf_probs), ("Logistic Regression", logreg_probs)]:
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc = roc_auc_score(y_test, probs)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve"); ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "roc_curve.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    print("Generating synthetic transaction dataset...")
    df = generate_dataset(n_samples=20000, fraud_rate=0.03)
    df.to_csv(os.path.join(OUT_DIR, "transactions.csv"), index=False)
    print(f"Dataset saved: {len(df)} rows, {df['is_fraud'].sum()} fraud cases")

    print("\nTraining models...")
    metrics = train_and_evaluate(df)

    print("\n=== Final Metrics ===")
    print(json.dumps(metrics, indent=2))
    print(f"\nAll outputs saved in ./{OUT_DIR}/")
