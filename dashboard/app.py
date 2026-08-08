
import streamlit as st
from pathlib import Path
from PIL import Image
import pandas as pd
import numpy as np

# ============================================================
# AI CYBER-FRAUD DETECTION DASHBOARD
# ============================================================

st.set_page_config(
    page_title="AI Cyber-Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / "models"
FIGURES_DIR = BASE_DIR / "reports" / "figures"


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_csv(filename):
    path = MODELS_DIR / filename

    if path.exists():
        return pd.read_csv(path)

    return None


predictions = load_csv("model_evaluation_predictions.csv")
model_comparison = load_csv("model_comparison.csv")
attack_profile = load_csv("attack_behavior_profile.csv")
attack_performance = load_csv("attack_detection_performance.csv")
feature_importance = load_csv("feature_importance.csv")


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def find_column(df, possible_names):

    if df is None:
        return None

    normalized = {
        str(column).lower().strip(): column
        for column in df.columns
    }

    for name in possible_names:

        if name.lower() in normalized:
            return normalized[name.lower()]

    return None


def show_figure(filename, caption=None):

    path = FIGURES_DIR / filename

    if path.exists():

        st.image(
            Image.open(path),
            use_container_width=True,
            caption=caption,
        )

    else:

        st.warning(
            f"Figure not found: {filename}"
        )


# ============================================================
# CALCULATE REAL METRICS
# ============================================================

total_events = 0
fraud_cases = 0
fraud_rate = 0.0

if predictions is not None:

    total_events = len(predictions)

    actual_column = find_column(
        predictions,
        [
            "fraud",
            "is_fraud",
            "fraud_label",
            "actual",
            "actual_fraud",
            "y_true",
            "target",
        ],
    )

    prediction_column = find_column(
        predictions,
        [
            "prediction",
            "predicted",
            "fraud_prediction",
            "predicted_fraud",
            "y_pred",
        ],
    )

    if actual_column:

        fraud_cases = int(
            pd.to_numeric(
                predictions[actual_column],
                errors="coerce",
            ).fillna(0).sum()
        )

        fraud_rate = (
            fraud_cases / total_events * 100
            if total_events > 0
            else 0
        )

    elif prediction_column:

        fraud_cases = int(
            pd.to_numeric(
                predictions[prediction_column],
                errors="coerce",
            ).fillna(0).sum()
        )

        fraud_rate = (
            fraud_cases / total_events * 100
            if total_events > 0
            else 0
        )


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main {
        padding-top: 1rem;
    }

    .dashboard-title {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }

    .dashboard-subtitle {
        font-size: 1.05rem;
        color: #6b7280;
        margin-bottom: 2rem;
    }

    .metric-card {
        padding: 1.2rem;
        border-radius: 12px;
        border: 1px solid rgba(128,128,128,0.25);
        background: rgba(128,128,128,0.06);
        text-align: center;
    }

    .metric-title {
        font-size: 0.9rem;
        color: #6b7280;
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        margin-top: 0.3rem;
    }

    .section-title {
        font-size: 1.45rem;
        font-weight: 650;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("## 🛡️ AI Cyber-Fraud")

    st.markdown("---")

    st.markdown("### System")

    st.success("● Detection Engine Online")

    st.markdown("### Models")

    st.markdown(
        """
        - XGBoost
        - Random Forest
        """
    )

    st.markdown("### Analytics")

    st.markdown(
        """
        - Attack Detection
        - Risk Probability
        - Feature Importance
        - ROC Analysis
        - Precision / Recall
        """
    )

    st.markdown("---")

    if (MODELS_DIR / "cyber_fraud_model.pkl").exists():

        st.success("ML Model Loaded")

    else:

        st.warning("ML Model Not Found")

    st.caption(
        "AI Cyber-Fraud Detection Platform"
    )

    st.caption(
        "Machine Learning Security Analytics"
    )


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="dashboard-title">'
    '🛡️ AI Cyber-Fraud Detection Dashboard'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="dashboard-subtitle">
    Machine-learning powered cybersecurity analytics for detecting
    fraudulent and high-risk activity.
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# DATA STATUS
# ============================================================

if predictions is not None:

    st.info(
        f"📁 Live evaluation data loaded: "
        f"{len(predictions):,} records"
    )

else:

    st.warning(
        "model_evaluation_predictions.csv was not found."
    )


# ============================================================
# TOP METRICS
# ============================================================

st.markdown(
    "### 📊 Fraud Operations Overview"
)

col1, col2, col3, col4 = st.columns(4)


with col1:

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">
                Evaluation Events
            </div>
            <div class="metric-value">
                {total_events:,}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


with col2:

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">
                Fraud Cases
            </div>
            <div class="metric-value">
                {fraud_cases:,}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


with col3:

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">
                Fraud Rate
            </div>
            <div class="metric-value">
                {fraud_rate:.2f}%
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


with col4:

    models_count = 2

    if model_comparison is not None:

        models_count = len(model_comparison)

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">
                Models Evaluated
            </div>
            <div class="metric-value">
                {models_count}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# MODEL STATUS
# ============================================================

st.markdown("### 🤖 Model Status")

status_col1, status_col2, status_col3 = st.columns(3)

with status_col1:
    st.success("XGBoost — Trained")

with status_col2:
    st.success("Random Forest — Trained")

with status_col3:
    st.success("Evaluation Pipeline — Complete")


# ============================================================
# ATTACK ANALYTICS
# ============================================================

st.markdown(
    '<div class="section-title">'
    '🚨 Cyber-Fraud Analytics'
    '</div>',
    unsafe_allow_html=True,
)

col1, col2 = st.columns(2)

with col1:

    show_figure(
        "attack_distribution.png",
        "Attack Distribution",
    )

with col2:

    show_figure(
        "attack_detection_rate.png",
        "Attack Detection Rate",
    )


# ============================================================
# RISK ANALYSIS
# ============================================================

st.markdown(
    '<div class="section-title">'
    '⚠️ Risk Analysis'
    '</div>',
    unsafe_allow_html=True,
)

col1, col2 = st.columns(2)

with col1:

    show_figure(
        "attack_risk_probability.png",
        "Attack Risk Probability",
    )

with col2:

    show_figure(
        "request_velocity_vs_cards_ip.png",
        "Request Velocity vs Cards/IP",
    )


# ============================================================
# BEHAVIORAL ANALYSIS
# ============================================================

st.markdown(
    '<div class="section-title">'
    '🔎 Behavioral Fraud Signals'
    '</div>',
    unsafe_allow_html=True,
)

show_figure(
    "failed_attempts_vs_request_velocity.png",
    "Failed Attempts vs Request Velocity",
)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

st.markdown(
    '<div class="section-title">'
    '🧠 AI Feature Importance'
    '</div>',
    unsafe_allow_html=True,
)

show_figure(
    "feature_importance.png",
    "Features contributing to fraud detection",
)


# ============================================================
# MODEL EVALUATION
# ============================================================

st.markdown(
    '<div class="section-title">'
    '📈 Model Evaluation'
    '</div>',
    unsafe_allow_html=True,
)

col1, col2 = st.columns(2)

with col1:

    show_figure(
        "roc_curve_comparison.png",
        "ROC Curve — XGBoost vs Random Forest",
    )

with col2:

    show_figure(
        "precision_recall_curve.png",
        "Precision-Recall Curve",
    )


# ============================================================
# CONFUSION MATRIX
# ============================================================

st.markdown(
    '<div class="section-title">'
    '🎯 Classification Results'
    '</div>',
    unsafe_allow_html=True,
)

show_figure(
    "random_forest_confusion_matrix.png",
    "Random Forest Confusion Matrix",
)


# ============================================================
# MODEL COMPARISON
# ============================================================

st.markdown(
    '<div class="section-title">'
    '🏆 Model Performance Comparison'
    '</div>',
    unsafe_allow_html=True,
)

if model_comparison is not None:

    st.dataframe(
        model_comparison,
        use_container_width=True,
        hide_index=True,
    )

else:

    st.warning(
        "model_comparison.csv was not found."
    )


# ============================================================
# ATTACK PERFORMANCE DATA
# ============================================================

if attack_performance is not None:

    st.markdown(
        '<div class="section-title">'
        '🛡️ Attack Detection Performance'
        '</div>',
        unsafe_allow_html=True,
    )

    st.dataframe(
        attack_performance,
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# ATTACK BEHAVIOR PROFILE
# ============================================================

if attack_profile is not None:

    st.markdown(
        '<div class="section-title">'
        '🔬 Attack Behavior Profile'
        '</div>',
        unsafe_allow_html=True,
    )

    st.dataframe(
        attack_profile,
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#6b7280;">

    <b>AI Cyber-Fraud Detection Platform</b><br>

    Machine Learning • Cybersecurity • Fraud Analytics

    </div>
    """,
    unsafe_allow_html=True,
)

