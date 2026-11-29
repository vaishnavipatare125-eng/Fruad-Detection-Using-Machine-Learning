import streamlit as st
import pandas as pd
import json
from pathlib import Path

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="FraudGuard AI | Transaction Monitoring",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE = Path(__file__).parent

# ---------------- MODERN FINTECH CSS ----------------
st.markdown("""
<style>
    /* Main Background */
    .stApp {
        background-color: #f4f6f9;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Hide default Streamlit branding & sidebar */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    [data-testid="stSidebar"] {display: none;}
    
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1300px;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        padding: 28px 35px;
        border-radius: 16px;
        color: white;
        margin-bottom: 22px;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.2);
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .hero-title {
        font-size: 28px;
        font-weight: 800;
        letter-spacing: 0.5px;
        margin: 0;
        color: #ffffff;
    }
    .hero-subtitle {
        font-size: 15px;
        color: #cbd5e1;
        margin-top: 6px;
        margin-bottom: 0;
    }
    .hero-badge {
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.25);
        padding: 8px 16px;
        border-radius: 30px;
        font-size: 13px;
        font-weight: 600;
        color: #e2e8f0;
        text-align: right;
    }

    /* Unique Floating Pill Navigation */
    div[role="radiogroup"] {
        background-color: #ffffff;
        padding: 8px;
        border-radius: 14px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        border: 1px solid #e2e8f0;
        display: flex;
        justify-content: space-between;
        gap: 8px;
        margin-bottom: 24px;
    }
    div[role="radiogroup"] > label {
        flex: 1;
        text-align: center;
        background-color: transparent;
        padding: 10px 16px;
        border-radius: 10px;
        cursor: pointer;
        transition: all 0.25s ease;
        border: none;
        justify-content: center;
    }
    div[role="radiogroup"] > label:hover {
        background-color: #f1f5f9;
    }
    /* Hide radio circle */
    div[role="radiogroup"] > label > div:first-child {
        display: none;
    }
    /* Active Tab Styling */
    div[role="radiogroup"] > label[data-checked="true"] {
        background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 100%);
        color: white !important;
        box-shadow: 0 4px 10px rgba(37, 99, 235, 0.3);
    }
    div[role="radiogroup"] > label[data-checked="true"] p {
        color: white !important;
        font-weight: 600;
    }
    div[role="radiogroup"] > label p {
        font-size: 14.5px;
        font-weight: 500;
        color: #475569;
        margin: 0;
    }

    /* Modern KPI Metric Cards */
    [data-testid="stMetric"] {
        background: #ffffff;
        padding: 20px 22px;
        border-radius: 14px;
        border: 1px solid #e2e8f0;
        border-top: 4px solid #2563eb;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.04);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.08);
    }
    [data-testid="stMetricLabel"] {
        font-size: 13.5px;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.4px;
    }
    [data-testid="stMetricValue"] {
        font-size: 28px;
        font-weight: 800;
        color: #0f172a;
    }

    /* Section Headings */
    h2 {
        color: #0f172a;
        font-weight: 700;
        font-size: 22px;
        margin-bottom: 16px;
    }
    h3 {
        color: #1e293b;
        font-weight: 600;
        font-size: 18px;
    }
</style>
""", unsafe_allow_html=True)

# ---------------- HERO HEADER ----------------
st.markdown("""
<div class="hero-banner">
    <div>
        <h1 class="hero-title">🛡️ FRAUD DETECTION SYSTEM</h1>
        <p class="hero-subtitle">Machine Learning Based Real-Time Transaction Monitoring & Risk Analytics</p>
    </div>
    <div class="hero-badge">
        🎓 BSc Data Science • TY Project<br>
        <span style="color: #93c5fd;">Model: Random Forest Classifier</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ---------------- TOP PILL NAVIGATION ----------------
page = st.radio(
    "Navigation",
    [
        "📊 Dashboard Overview",
        "📁 Dataset Analysis",
        "📈 Model Performance",
        "🎯 Confusion Matrix",
        "📉 ROC Curve"
    ],
    horizontal=True,
    label_visibility="collapsed"
)

# ---------------- LOAD DATA ----------------
csv_path = BASE / "transactions.csv"
metrics_path = BASE / "model_metrics.json"

if not csv_path.exists():
    st.error("⚠️ `transactions.csv` file not found in the project directory!")
    st.stop()

df = pd.read_csv(csv_path)

metrics_data = {}
if metrics_path.exists():
    with open(metrics_path, "r") as f:
        metrics_data = json.load(f)

models = {}
if isinstance(metrics_data, dict):
    for key, value in metrics_data.items():
        if isinstance(value, dict):
            models[key] = value

def identify_model(keyword_list):
    for key, value in models.items():
        normalized = key.lower().replace("_", " ").replace("-", " ")
        if any(word in normalized for word in keyword_list):
            return key, value
    return None, None

rf_name, rf_metrics = identify_model(["random forest", "randomforest", "rf"])
lr_name, lr_metrics = identify_model(["logistic", "logreg", "log reg"])

# ---------------- HELPER FUNCTIONS ----------------
def metric_value(data, names):
    if not data:
        return None
    for name in names:
        for key, value in data.items():
            if key.lower().replace("-", "_").replace(" ", "_") == name:
                try:
                    return float(value)
                except (ValueError, TypeError):
                    pass
    return None

def show_metric(label, data, names):
    value = metric_value(data, names)
    if value is not None:
        st.metric(label, f"{value * 100:.2f}%")
    else:
        st.metric(label, "N/A")

# Find Target Column
target_col = None
possible_targets = ["is_fraud", "fraud", "class", "target", "label", "fraud_label"]
for col in df.columns:
    if col.lower() in possible_targets:
        target_col = col
        break

# Highlight Fraud Rows in Table
def highlight_fraud(row):
    if target_col and row[target_col] == 1:
        return ['background-color: #fee2e2; color: #991b1b; font-weight: 500'] * len(row)
    return [''] * len(row)

# ---------------- PAGE 1: DASHBOARD OVERVIEW ----------------
if page == "📊 Dashboard Overview":

    st.subheader("📌 System & Dataset KPIs")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Transactions", f"{len(df):,}")
    c2.metric("Total Features", len(df.columns))
    c3.metric("Primary Algorithm", "Random Forest")
    c4.metric("Missing Values", int(df.isnull().sum().sum()))

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("🌳 Random Forest Model Evaluation")

    if rf_metrics:
        a, b, c, d, e = st.columns(5)
        with a:
            show_metric("Accuracy", rf_metrics, ["accuracy"])
        with b:
            show_metric("Precision", rf_metrics, ["precision"])
        with c:
            show_metric("Recall", rf_metrics, ["recall"])
        with d:
            show_metric("F1 Score", rf_metrics, ["f1_score", "f1"])
        with e:
            show_metric("ROC AUC", rf_metrics, ["roc_auc", "auc"])
    else:
        st.warning("Random Forest metrics not identified. Check `model_metrics.json`.")

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("📋 Recent Transactions Feed")
    st.caption("Red highlighted rows indicate flagged fraudulent transactions (`is_fraud = 1`).")
    st.dataframe(df.head(10).style.apply(highlight_fraud, axis=1), use_container_width=True)

# ---------------- PAGE 2: DATASET ANALYSIS ----------------
elif page == "📁 Dataset Analysis":

    col_stat1, col_stat2, col_stat3 = st.columns(3)
    col_stat1.metric("Total Rows (Records)", f"{df.shape[0]:,}")
    col_stat2.metric("Total Columns (Features)", df.shape[1])
    if target_col:
        fraud_count = int(df[target_col].sum())
        col_stat3.metric("Detected Frauds in Data", f"{fraud_count:,} ({(fraud_count/len(df))*100:.2f}%)")

    st.markdown("<br>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📄 Data Preview", "📊 Statistical Summary", "⚖️ Class Distribution & Nulls"])

    with tab1:
        st.dataframe(df.head(25).style.apply(highlight_fraud, axis=1), use_container_width=True)

    with tab2:
        st.dataframe(df.describe(), use_container_width=True)

    with tab3:
        c_left, c_right = st.columns([2, 1])
        with c_left:
            if target_col:
                st.subheader("Fraud (1) vs Normal (0) Distribution")
                counts = df[target_col].value_counts()
                st.bar_chart(counts, color="#2563eb")
            else:
                st.info("Fraud target column was not identified.")
        with c_right:
            st.subheader("Missing Values Check")
            missing = df.isnull().sum()
            st.dataframe(missing.rename("Null Count"), use_container_width=True)

# ---------------- PAGE 3: MODEL PERFORMANCE ----------------
elif page == "📈 Model Performance":

    if rf_metrics:
        st.subheader("🌳 Random Forest Classifier Metrics")
        a, b, c, d, e = st.columns(5)
        with a:
            show_metric("Accuracy", rf_metrics, ["accuracy"])
        with b:
            show_metric("Precision", rf_metrics, ["precision"])
        with c:
            show_metric("Recall", rf_metrics, ["recall"])
        with d:
            show_metric("F1 Score", rf_metrics, ["f1_score", "f1"])
        with e:
            show_metric("ROC AUC", rf_metrics, ["roc_auc", "auc"])
    else:
        st.warning("Random Forest metrics not found.")

    if lr_metrics:
        st.markdown("<br>", unsafe_allow_html=True)
        st.subheader("📐 Logistic Regression Classifier Metrics")
        a, b, c, d, e = st.columns(5)
        with a:
            show_metric("Accuracy", lr_metrics, ["accuracy"])
        with b:
            show_metric("Precision", lr_metrics, ["precision"])
        with c:
            show_metric("Recall", lr_metrics, ["recall"])
        with d:
            show_metric("F1 Score", lr_metrics, ["f1_score", "f1"])
        with e:
            show_metric("ROC AUC", lr_metrics, ["roc_auc", "auc"])

    st.divider()

    if models:
        c_table, c_chart = st.columns([1, 1.2])
        comparison = pd.DataFrame(models).T

        with c_table:
            st.subheader("📋 Comparative Metrics Table")
            st.dataframe(comparison, use_container_width=True)

        with c_chart:
            st.subheader("📊 Visual Performance Benchmark")
            chart_data = comparison.apply(pd.to_numeric, errors="coerce")
            selected_metrics = [
                col for col in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
                if col in chart_data.columns
            ]
            if selected_metrics:
                st.bar_chart(chart_data[selected_metrics])
    else:
        st.warning("No model metrics available.")

# ---------------- PAGE 4: CONFUSION MATRIX ----------------
elif page == "🎯 Confusion Matrix":

    c_img, c_info = st.columns([1.3, 1])

    with c_img:
        st.subheader("Random Forest Confusion Matrix")
        cm_path = BASE / "confusion_matrix.png"
        if cm_path.exists():
            st.image(str(cm_path), use_container_width=True)
        else:
            st.error("`confusion_matrix.png` not found.")

    with c_info:
        st.subheader("📖 Matrix Interpretation Guide")
        st.markdown("""
        Confusion Matrix evaluates how accurately the Random Forest model classifies transactions into **Fraud** and **Normal** categories:
        
        * **True Positive (TP):** Actual fraud correctly caught by the model.
        * **True Negative (TN):** Genuine transaction correctly approved.
        * **False Positive (FP):** Genuine transaction mistakenly flagged as fraud *(False Alarm)*.
        * **False Negative (FN):** Actual fraud missed by the model *(Critical Risk)*.
        """)
        st.success("✅ High TP & TN with minimal FN makes this model reliable for banking security.")

# ---------------- PAGE 5: ROC CURVE ----------------
elif page == "📉 ROC Curve":

    c_img, c_info = st.columns([1.3, 1])

    with c_img:
        st.subheader("Receiver Operating Characteristic (ROC)")
        roc_path = BASE / "roc_curve.png"
        if roc_path.exists():
            st.image(str(roc_path), use_container_width=True)
        else:
            st.error("`roc_curve.png` not found.")

    with c_info:
        st.subheader("📖 AUC Score & Curve Analysis")
        if rf_metrics:
            auc = metric_value(rf_metrics, ["roc_auc", "auc"])
            if auc is not None:
                st.metric("Random Forest ROC-AUC Score", f"{auc:.4f}")
                st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("""
        * **ROC Curve:** Plots **True Positive Rate (Recall)** against **False Positive Rate** at various threshold settings.
        * **AUC (Area Under Curve):** Measures the model's ability to distinguish between normal and fraudulent transactions.
        * **Benchmark:** An AUC close to **1.00 (100%)** indicates near-perfect classification performance.
        """)

# ---------------- FOOTER ----------------
st.markdown("<br><hr>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align: center; color: #64748b; font-size: 13px;'>"
    "🛡️ <b>FraudGuard AI</b> • Machine Learning Transaction Monitoring System • BSc Data Science Third Year Project"
    "</p>",
    unsafe_allow_html=True
)