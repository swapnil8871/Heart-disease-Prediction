"""HeartPredict AI — Interactive Heart Disease Analytics Streamlit App.

Converted from `Heart_Disease_Prediction.ipynb` for local execution in VS Code
using Streamlit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from train_model import (
    DATA_PATH,
    FEATURE_COLUMNS,
    METRICS_PATH,
    MODEL_PATH,
    OUTPUTS_DIR,
    SCALER_PATH,
    train_and_save,
)

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="HeartPredict AI | Heart Disease Analytics",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Helper: render raw HTML without Markdown indented-code-block parsing
# ---------------------------------------------------------------------------
def render_html(html: str) -> None:
    cleaned = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Custom CSS (faithful to the HeartPredict AI dashboard design)
# ---------------------------------------------------------------------------
render_html(
    """
    <style>
    .stApp {
        background-color: #f1f5f9;
        font-family: Arial, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }

    .block-container {
        max-width: 1080px;
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }

    /* Hide default Streamlit chrome for a clean app look */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Metric Cards Grid */
    .hp-metrics-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 14px;
        margin: 18px 0 20px 0;
    }

    @media (max-width: 768px) {
        .hp-metrics-grid {
            grid-template-columns: repeat(2, 1fr);
        }
    }

    .hp-metric-card {
        background: #ffffff;
        padding: 20px;
        border-radius: 14px;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
        border: 1px solid #e2e8f0;
    }

    .hp-metric-card small {
        color: #64748b;
        font-weight: 700;
        letter-spacing: 0.6px;
        font-size: 12px;
    }

    .hp-metric-card h1 {
        margin: 8px 0 0 0;
        font-size: 32px;
        font-weight: 800;
        line-height: 1.1;
    }

    /* Styled bordered containers as crisp white cards */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff;
        border: 1px solid #e2e8f0 !important;
        border-radius: 16px !important;
        padding: 1.25rem 1.5rem !important;
        box-shadow: 0 4px 15px rgba(15, 23, 42, 0.05);
    }

    /* Field label styling */
    .hp-field-label {
        margin-top: 8px;
        margin-bottom: 4px;
    }

    .hp-field-label b {
        color: #0f172a;
        font-size: 14px;
    }

    .hp-field-label small {
        color: #64748b;
        font-size: 12px;
    }

    /* Primary Predict button */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0d9488, #0891b2);
        color: #ffffff;
        border: none;
        border-radius: 10px;
        height: 48px;
        font-size: 15px;
        font-weight: 700;
        box-shadow: 0 4px 12px rgba(13, 148, 136, 0.25);
        transition: transform 0.12s ease, opacity 0.12s ease;
    }

    div.stButton > button[kind="primary"]:hover {
        opacity: 0.94;
        transform: translateY(-1px);
        color: #ffffff;
    }

    /* Secondary Reset button */
    div.stButton > button[kind="secondary"] {
        background: #e2e8f0;
        color: #334155;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        height: 48px;
        font-size: 15px;
        font-weight: 700;
    }

    div.stButton > button[kind="secondary"]:hover {
        background: #cbd5e1;
        color: #0f172a;
    }

    /* Tabs polish */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: transparent;
        margin-bottom: 12px;
    }

    .stTabs [data-baseweb="tab"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 10px 18px;
        font-weight: 600;
        color: #334155;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #0f172a, #164e63) !important;
        color: #ffffff !important;
        border-color: transparent !important;
    }

    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }

    /* Summary pills */
    .hp-pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin: 14px 0 18px 0;
    }

    .hp-pill {
        background: #f1f5f9;
        border: 1px solid #e2e8f0;
        color: #334155;
        padding: 6px 12px;
        border-radius: 999px;
        font-size: 12.5px;
        font-weight: 600;
    }
    </style>
    """
)


# ---------------------------------------------------------------------------
# Artifact loading (auto-trains if artifacts are missing)
# ---------------------------------------------------------------------------
def _ensure_artifacts() -> None:
    required_files = [
        MODEL_PATH,
        SCALER_PATH,
        METRICS_PATH,
        OUTPUTS_DIR / "heart_disease_distribution.png",
        OUTPUTS_DIR / "age_distribution.png",
        OUTPUTS_DIR / "cholesterol_vs_heart_disease.png",
        OUTPUTS_DIR / "confusion_matrix.png",
    ]
    if not all(path.exists() for path in required_files):
        train_and_save(verbose=False)


@st.cache_resource
def load_model_and_scaler() -> tuple[Any, Any]:
    _ensure_artifacts()
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


@st.cache_data
def load_metrics() -> dict[str, Any]:
    _ensure_artifacts()
    with METRICS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    return df.dropna().drop_duplicates().reset_index(drop=True)


model, scaler = load_model_and_scaler()
metadata = load_metrics()
df = load_dataset()

metrics = metadata["metrics"]
dataset_info = metadata["dataset"]

# ---------------------------------------------------------------------------
# Session state defaults and callbacks
# ---------------------------------------------------------------------------
DEFAULTS = {
    "hp_age": 50,
    "hp_sex": "Male",
    "hp_bp": 120,
    "hp_chol": 200,
    "hp_hr": 150,
    "hp_result": None,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


def run_prediction() -> None:
    sex_numeric = 1 if st.session_state["hp_sex"] == "Male" else 0
    patient = pd.DataFrame(
        [
            {
                "age": st.session_state["hp_age"],
                "sex": sex_numeric,
                "trestbps": st.session_state["hp_bp"],
                "chol": st.session_state["hp_chol"],
                "thalach": st.session_state["hp_hr"],
            }
        ]
    )[FEATURE_COLUMNS]

    scaled = scaler.transform(patient)
    prediction = int(model.predict(scaled)[0])
    probabilities = model.predict_proba(scaled)[0]

    st.session_state["hp_result"] = {
        "prediction": prediction,
        "positive": float(probabilities[1] * 100),
        "negative": float(probabilities[0] * 100),
        "inputs": {
            "Age": f"{st.session_state['hp_age']} yrs",
            "Sex": st.session_state["hp_sex"],
            "Blood Pressure": f"{st.session_state['hp_bp']} mmHg",
            "Cholesterol": f"{st.session_state['hp_chol']} mg/dL",
            "Max Heart Rate": f"{st.session_state['hp_hr']} bpm",
        },
    }


def reset_inputs() -> None:
    for key, value in DEFAULTS.items():
        st.session_state[key] = value


# ---------------------------------------------------------------------------
# Header Banner
# ---------------------------------------------------------------------------
render_html(
    """
    <div style="
        background: linear-gradient(135deg, #0f172a, #164e63);
        color: white;
        padding: 32px;
        border-radius: 18px;
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.15);
    ">
        <span style="
            background: #134e4a;
            color: #5eead4;
            padding: 7px 14px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 1px;
        ">MACHINE LEARNING SYSTEM</span>

        <h1 style="
            font-size: 38px;
            margin: 18px 0 6px 0;
            color: white;
            font-weight: 800;
        ">HeartPredict AI</h1>

        <p style="color: #cbd5e1; font-size: 17px; margin: 0 0 10px 0;">
            Intelligent Heart Disease Analytics
        </p>

        <svg viewBox="0 0 600 50" style="width: 100%; height: 50px; display: block;">
            <polyline
                points="0,30 100,30 120,20 140,30
                160,30 175,45 190,3 205,48
                220,30 320,30 340,20 360,30
                380,30 395,45 410,3 425,48
                440,30 600,30"
                fill="none"
                stroke="#2dd4bf"
                stroke-width="2.5"
                stroke-linecap="round"
                stroke-linejoin="round"
            />
        </svg>

        <p style="color: #5eead4; font-size: 13px; font-weight: 600; margin: 8px 0 0 0; letter-spacing: 0.6px;">
            LOGISTIC REGRESSION &nbsp;|&nbsp; DATA ANALYTICS
        </p>
    </div>
    """
)

# ---------------------------------------------------------------------------
# Model Performance Cards
# ---------------------------------------------------------------------------
render_html(
    f"""
    <div class="hp-metrics-grid">
        <div class="hp-metric-card" style="border-top: 4px solid #0d9488;">
            <small>ACCURACY</small>
            <h1 style="color: #0d9488;">{metrics['accuracy'] * 100:.2f}%</h1>
        </div>
        <div class="hp-metric-card" style="border-top: 4px solid #2563eb;">
            <small>PRECISION</small>
            <h1 style="color: #2563eb;">{metrics['precision'] * 100:.2f}%</h1>
        </div>
        <div class="hp-metric-card" style="border-top: 4px solid #7c3aed;">
            <small>RECALL</small>
            <h1 style="color: #7c3aed;">{metrics['recall'] * 100:.2f}%</h1>
        </div>
        <div class="hp-metric-card" style="border-top: 4px solid #ea580c;">
            <small>F1 SCORE</small>
            <h1 style="color: #ea580c;">{metrics['f1_score'] * 100:.2f}%</h1>
        </div>
    </div>
    """
)

# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------
tab_predict, tab_eda, tab_eval = st.tabs(
    [
        "❤️ Heart Disease Prediction",
        "📊 Data Analytics & EDA",
        "📈 Model Evaluation",
    ]
)

# ========================== TAB 1: PREDICTION ==============================
with tab_predict:
    with st.container(border=True):
        render_html(
            """
            <h2 style="color: #0f172a; margin: 0 0 4px 0; font-size: 24px;">
                Patient Information
            </h2>
            <p style="color: #64748b; margin: 0 0 12px 0; font-size: 14px;">
                Enter sample health parameters for model analysis.
            </p>
            <hr style="border: none; border-top: 1px solid #e2e8f0; margin: 0 0 12px 0;">
            """
        )

        col_left, col_right = st.columns(2, gap="large")

        with col_left:
            render_html(
                """
                <div class="hp-field-label">
                    <b>Age</b><br>
                    <small>Patient age in years</small>
                </div>
                """
            )
            st.number_input(
                "Age",
                min_value=20,
                max_value=100,
                step=1,
                key="hp_age",
                label_visibility="collapsed",
            )

            render_html(
                """
                <div class="hp-field-label">
                    <b>Blood Pressure</b><br>
                    <small>Resting blood pressure (mmHg)</small>
                </div>
                """
            )
            st.number_input(
                "Blood Pressure",
                min_value=80,
                max_value=200,
                step=1,
                key="hp_bp",
                label_visibility="collapsed",
            )

            render_html(
                """
                <div class="hp-field-label">
                    <b>Maximum Heart Rate</b><br>
                    <small>Maximum heart rate achieved (bpm)</small>
                </div>
                """
            )
            st.number_input(
                "Maximum Heart Rate",
                min_value=60,
                max_value=220,
                step=1,
                key="hp_hr",
                label_visibility="collapsed",
            )

        with col_right:
            render_html(
                """
                <div class="hp-field-label">
                    <b>Sex</b><br>
                    <small>Recorded sex</small>
                </div>
                """
            )
            st.selectbox(
                "Sex",
                options=["Male", "Female"],
                key="hp_sex",
                label_visibility="collapsed",
            )

            render_html(
                """
                <div class="hp-field-label">
                    <b>Cholesterol</b><br>
                    <small>Serum cholesterol (mg/dL)</small>
                </div>
                """
            )
            st.number_input(
                "Cholesterol",
                min_value=100,
                max_value=600,
                step=1,
                key="hp_chol",
                label_visibility="collapsed",
            )

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

        btn_col1, btn_col2 = st.columns([7, 3], gap="medium")
        with btn_col1:
            st.button(
                "❤️ Analyse & Predict",
                type="primary",
                on_click=run_prediction,
                width="stretch",
            )
        with btn_col2:
            st.button(
                "🔄 Reset",
                type="secondary",
                on_click=reset_inputs,
                width="stretch",
            )

    # Prediction Result Section
    result = st.session_state["hp_result"]

    if result is None:
        render_html(
            """
            <div style="
                background: #ffffff;
                padding: 32px;
                border-radius: 16px;
                text-align: center;
                border: 2px dashed #cbd5e1;
                margin-top: 16px;
            ">
                <h2 style="color: #334155; margin: 0 0 8px 0;">
                    Ready for Analysis
                </h2>
                <p style="color: #64748b; margin: 0;">
                    Enter patient information and click <b>Analyse &amp; Predict</b>.
                </p>
            </div>
            """
        )
    else:
        positive = result["positive"]
        negative = result["negative"]
        if result["prediction"] == 1:
            message = "Positive Classification"
            color = "#dc2626"
            bg = "#fef2f2"
        else:
            message = "Negative Classification"
            color = "#059669"
            bg = "#ecfdf5"

        pills_html = "".join(
            f'<span class="hp-pill">{label}: {val}</span>'
            for label, val in result["inputs"].items()
        )

        render_html(
            f"""
            <div style="
                background: #ffffff;
                padding: 26px;
                border-radius: 16px;
                margin-top: 16px;
                border: 1px solid #e2e8f0;
                box-shadow: 0 4px 15px rgba(15, 23, 42, 0.05);
            ">
                <h2 style="color: #0f172a; margin: 0 0 14px 0;">
                    Prediction Analysis
                </h2>

                <div style="
                    background: {bg};
                    padding: 22px;
                    border-radius: 12px;
                    border-left: 5px solid {color};
                ">
                    <small style="color: {color}; font-weight: 700; letter-spacing: 0.6px;">
                        MODEL CLASSIFICATION
                    </small>
                    <h1 style="color: {color}; margin: 6px 0 0 0; font-size: 30px;">
                        {message}
                    </h1>
                </div>

                <div class="hp-pill-row">
                    {pills_html}
                </div>

                <h3 style="color: #334155; margin: 18px 0 12px 0; font-size: 18px;">
                    Model Probability Distribution
                </h3>

                <div style="display: flex; justify-content: space-between; color: #dc2626; font-size: 14px;">
                    <b>Positive Class</b>
                    <b>{positive:.2f}%</b>
                </div>
                <div style="
                    background: #fee2e2;
                    border-radius: 20px;
                    height: 15px;
                    margin: 8px 0 18px 0;
                    overflow: hidden;
                ">
                    <div style="
                        width: {positive:.2f}%;
                        height: 15px;
                        border-radius: 20px;
                        background: linear-gradient(90deg, #ef4444, #dc2626);
                    "></div>
                </div>

                <div style="display: flex; justify-content: space-between; color: #059669; font-size: 14px;">
                    <b>Negative Class</b>
                    <b>{negative:.2f}%</b>
                </div>
                <div style="
                    background: #d1fae5;
                    border-radius: 20px;
                    height: 15px;
                    margin: 8px 0 20px 0;
                    overflow: hidden;
                ">
                    <div style="
                        width: {negative:.2f}%;
                        height: 15px;
                        border-radius: 20px;
                        background: linear-gradient(90deg, #10b981, #059669);
                    "></div>
                </div>

                <div style="
                    background: #f8fafc;
                    color: #64748b;
                    padding: 14px;
                    border-radius: 10px;
                    border: 1px solid #e2e8f0;
                    font-size: 12.5px;
                ">
                    This result is generated by an educational machine learning model.
                    It is not a medical diagnosis or validated clinical risk assessment.
                </div>
            </div>
            """
        )

# ========================== TAB 2: EDA & DATA ==============================
with tab_eda:
    with st.container(border=True):
        st.subheader("Dataset Overview (`heart_simple.csv`)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Records", dataset_info["cleaned_rows"])
        m2.metric("Input Features", len(FEATURE_COLUMNS))
        m3.metric("Negative Class (0)", dataset_info["class_counts"]["negative_0"])
        m4.metric("Positive Class (1)", dataset_info["class_counts"]["positive_1"])

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    chart_col1, chart_col2 = st.columns(2, gap="medium")
    with chart_col1:
        with st.container(border=True):
            st.markdown("#### Heart Disease Distribution")
            st.image(
                str(OUTPUTS_DIR / "heart_disease_distribution.png"),
                width="stretch",
            )
    with chart_col2:
        with st.container(border=True):
            st.markdown("#### Age Distribution")
            st.image(
                str(OUTPUTS_DIR / "age_distribution.png"),
                width="stretch",
            )

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("#### Cholesterol vs Heart Disease")
        _, center_col, _ = st.columns([1, 2, 1])
        with center_col:
            st.image(
                str(OUTPUTS_DIR / "cholesterol_vs_heart_disease.png"),
                width="stretch",
            )

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("#### Descriptive Statistics")
        st.dataframe(df.describe().round(2), width="stretch")

        with st.expander("View Raw Dataset (`heart_simple.csv`)"):
            st.dataframe(df, width="stretch", height=320)

# ======================== TAB 3: MODEL EVALUATION ==========================
with tab_eval:
    eval_col1, eval_col2 = st.columns(2, gap="medium")

    with eval_col1:
        with st.container(border=True):
            st.markdown("#### Confusion Matrix (Test Set: 61 samples)")
            st.image(
                str(OUTPUTS_DIR / "confusion_matrix.png"),
                width="stretch",
            )
            cm = metadata["confusion_matrix"]
            tn, fp = cm[0]
            fn, tp = cm[1]
            st.caption(
                f"True Negatives: {tn} | False Positives: {fp} | "
                f"False Negatives: {fn} | True Positives: {tp}"
            )

    with eval_col2:
        with st.container(border=True):
            st.markdown("#### Logistic Regression Feature Weights")
            st.caption(
                "Standardized coefficients showing each feature's direction of influence "
                "on predicting the Positive Class."
            )
            coef_df = (
                pd.DataFrame(
                    {
                        "Feature": list(metadata["coefficients"].keys()),
                        "Coefficient": list(metadata["coefficients"].values()),
                    }
                )
                .sort_values("Coefficient")
                .reset_index(drop=True)
            )
            fig, ax = plt.subplots(figsize=(6, 4.2))
            colors = ["#dc2626" if v > 0 else "#0d9488" for v in coef_df["Coefficient"]]
            ax.barh(coef_df["Feature"], coef_df["Coefficient"], color=colors)
            ax.axvline(0, color="#64748b", linewidth=1)
            ax.set_xlabel("Standardized Logistic Regression Coefficient")
            ax.set_title("Feature Impact on Positive Prediction", fontweight="bold")
            ax.grid(axis="x", linestyle="--", alpha=0.4)
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("#### Classification Report")
        report_df = pd.DataFrame(metadata["classification_report"]).T.round(4)
        st.dataframe(report_df, width="stretch")

        st.caption(
            f"Train/Test Split: {dataset_info['train_rows']} training samples / "
            f"{dataset_info['test_rows']} test samples (80/20 stratified, random_state=42) "
            f"with StandardScaler + LogisticRegression."
        )

# ---------------------------------------------------------------------------
# Footer Banner
# ---------------------------------------------------------------------------
render_html(
    """
    <div style="
        text-align: center;
        background: #0f172a;
        color: #94a3b8;
        padding: 24px;
        border-radius: 14px;
        margin-top: 24px;
    ">
        <h3 style="color: white; margin: 0 0 6px 0;">HeartPredict AI</h3>
        <p style="margin: 4px 0;">Data Analytics Mini Project</p>
        <p style="color: #2dd4bf; margin: 6px 0; font-weight: 600;">
            Python &nbsp;|&nbsp; Logistic Regression &nbsp;|&nbsp; Scikit-learn &nbsp;|&nbsp; Streamlit
        </p>
        <small>Academic Demonstration System</small>
    </div>
    """
)
