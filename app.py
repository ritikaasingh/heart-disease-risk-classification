
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# --------------------------------------------------
# 1. Load model and metadata
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "model.joblib"
METADATA_PATH = BASE_DIR / "models" / "metadata.json"

st.set_page_config(
    page_title="Cardiovascular Disease Prediction",
    page_icon="❤️",
    layout="centered"
)


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r") as file:
        metadata = json.load(file)

    return model, metadata


if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

if not METADATA_PATH.exists():
    st.error(f"Metadata file not found: {METADATA_PATH}")
    st.stop()

try:
    model, metadata = load_model()
except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()


# --------------------------------------------------
# 2. Feature engineering
# Must match training preprocessing
# --------------------------------------------------

def prepare_input(
    age_years,
    gender,
    height,
    weight,
    ap_hi,
    ap_lo,
    cholesterol,
    gluc,
    smoke,
    alco,
    active
):

    bmi = weight / ((height / 100) ** 2)

    pulse_pressure = ap_hi - ap_lo

    map_value = (ap_hi + 2 * ap_lo) / 3

    bp_stage = (
        3 if (ap_hi >= 140 or ap_lo >= 90)
        else 2 if (ap_hi >= 130 or ap_lo >= 80)
        else 1 if (ap_hi >= 120 or ap_lo >= 80)
        else 0
    )

    features = {
        "age_years": float(age_years),
        "gender": float(gender),
        "height": float(height),
        "weight": float(weight),
        "bmi": float(bmi),
        "ap_hi": float(ap_hi),
        "ap_lo": float(ap_lo),
        "pulse_pressure": float(pulse_pressure),
        "map": float(map_value),
        "bp_stage": float(bp_stage),
        "cholesterol": float(cholesterol),
        "gluc": float(gluc),
        "smoke": float(smoke),
        "alco": float(alco),
        "active": float(active)
    }

    input_df = pd.DataFrame([features])
    input_df = input_df[metadata["features"]]

    return input_df


# --------------------------------------------------
# 3. Application interface
# --------------------------------------------------

st.title("❤️ Cardiovascular Disease Risk Prediction")

st.write(
    "Enter the measurements below to obtain a prediction "
    "from the trained Monotonic XGBoost model."
)

st.caption(
    "Model: Monotonic XGBoost | "
    "Training augmentation: 2 mmHg BP jitter"
)

st.divider()

with st.form("prediction_form"):

    st.subheader("Personal Information")

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Age (years)",
            min_value=18,
            max_value=110,
            value=45
        )

        gender = st.selectbox(
            "Gender",
            options=[1, 2],
            format_func=lambda x: {
                1: "Female",
                2: "Male"
            }[x]
        )

        height = st.number_input(
            "Height (cm)",
            min_value=100.0,
            max_value=230.0,
            value=165.0
        )

        weight = st.number_input(
            "Weight (kg)",
            min_value=25.0,
            max_value=300.0,
            value=60.0
        )

    with col2:

        cholesterol = st.selectbox(
            "Cholesterol",
            [1, 2, 3],
            format_func=lambda x: {
                1: "Normal",
                2: "Above normal",
                3: "Well above normal"
            }[x]
        )

        gluc = st.selectbox(
            "Glucose",
            [1, 2, 3],
            format_func=lambda x: {
                1: "Normal",
                2: "Above normal",
                3: "Well above normal"
            }[x]
        )

        smoke = st.selectbox(
            "Smoking",
            [0, 1],
            format_func=lambda x: "Yes" if x == 0 else "No"
        )

        alco = st.selectbox(
            "Alcohol consumption",
            [0, 1],
            format_func=lambda x: "Yes" if x == 0 else "No"
        )

        active = st.selectbox(
            "Physical activity",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

    st.divider()

    st.subheader("Blood Pressure")

    col1, col2 = st.columns(2)

    with col1:
        ap_hi = st.number_input(
            "Systolic BP (mmHg)",
            min_value=70,
            max_value=250,
            value=130
        )

    with col2:
        ap_lo = st.number_input(
            "Diastolic BP (mmHg)",
            min_value=40,
            max_value=180,
            value=85
        )

    submitted = st.form_submit_button(
        "Predict Cardiovascular Risk",
        use_container_width=True
    )


# --------------------------------------------------
# 4. Prediction
# --------------------------------------------------

if submitted:

    if ap_hi <= ap_lo:
        st.error(
            "Systolic BP must be greater than diastolic BP."
        )
        st.stop()

    input_data = prepare_input(
        age,
        gender,
        height,
        weight,
        ap_hi,
        ap_lo,
        cholesterol,
        gluc,
        smoke,
        alco,
        active
    )

    try:

        probability = float(
            model.predict_proba(input_data)[0, 1]
        )

        threshold = float(metadata["threshold"])

        prediction = int(probability >= threshold)

        st.divider()
        st.subheader("Prediction Result")

        st.metric(
            "Predicted probability",
            f"{probability * 100:.2f}%"
        )

        st.progress(float(np.clip(probability, 0, 1)))

        st.caption(
            f"Classification threshold: {threshold:.3f}"
        )

        if prediction == 1:
            st.warning(
                "The model predicts the positive cardiovascular "
                "disease class."
            )
        else:
            st.success(
                "The model predicts the negative cardiovascular "
                "disease class."
            )

        with st.expander("View engineered model inputs"):
            st.dataframe(input_data, use_container_width=True)

    except Exception as e:
        st.error(f"Prediction failed: {e}")


# --------------------------------------------------
# 5. Model information
# --------------------------------------------------

with st.sidebar:

    st.header("Model Information")

    st.write("**Model:** Monotonic XGBoost")

    st.write("**BP jitter:** 2.0 mmHg")

    st.write(
        "**Decision threshold:**",
        f"{metadata['threshold']:.3f}"
    )

    st.write(
        "**Number of features:**",
        len(metadata["features"])
    )

    st.divider()

    st.caption(
        "Research and educational demonstration only. "
        "This model is not clinically validated and must not "
        "be used as a medical diagnosis."
    )
