import streamlit as st
import pandas as pd
import joblib
import os

# ---------- Page Setup ----------
st.set_page_config(
    page_title="Student Result Predictor",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Student Result Predictor")

st.write(
    "This tool predicts whether a student is likely to **Pass** or **Fail** "
    "based on study habits and background information."
)

# ---------- Model Path ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")


# ---------- Load Model ----------
@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"model.pkl not found at: {MODEL_PATH}"
        )

    bundle = joblib.load(MODEL_PATH)

    if not isinstance(bundle, dict):
        raise ValueError("Invalid model.pkl format.")

    required_keys = ["model", "encoders", "columns"]

    for key in required_keys:
        if key not in bundle:
            raise ValueError(f"Missing '{key}' in model.pkl")

    return bundle


try:
    bundle = load_model()

    model = bundle["model"]
    encoders = bundle["encoders"]
    columns = bundle["columns"]

except Exception as e:

    st.error("Unable to load the ML model.")

    st.exception(e)

    st.info(
        "Check model.pkl and ensure that the scikit-learn "
        "version matches the version used during model training."
    )

    st.stop()


# ---------- Input Form ----------
st.subheader("📝 Enter Student Details")

col1, col2 = st.columns(2)

inputs = {}

field_config = {

    "study_hours": {
        "label": "Study Hours Per Week",
        "min": 0.0,
        "max": 40.0,
        "default": 10.0
    },

    "attendance_pct": {
        "label": "Attendance (%)",
        "min": 0.0,
        "max": 100.0,
        "default": 75.0
    },

    "previous_score": {
        "label": "Previous Exam Score",
        "min": 0.0,
        "max": 100.0,
        "default": 60.0
    },

    "extra_curricular": {
        "label": "Participates in Extracurricular Activities?"
    },

    "internet_access": {
        "label": "Has Internet Access at Home?"
    }
}


for i, col in enumerate(columns):

    target_col = col1 if i % 2 == 0 else col2

    cfg = field_config.get(col, {})

    label = cfg.get("label", col.replace("_", " ").title())

    if col in encoders:

        options = list(encoders[col].classes_)

        inputs[col] = target_col.selectbox(
            label,
            options=options
        )

    else:

        inputs[col] = target_col.number_input(
            label,
            min_value=float(cfg.get("min", 0.0)),
            max_value=float(cfg.get("max", 100.0)),
            value=float(cfg.get("default", 0.0))
        )


st.divider()


# ---------- Prediction ----------
if st.button(
    "🔮 Predict Result",
    type="primary",
    use_container_width=True
):

    try:

        row = {}

        for col in columns:

            if col in encoders:

                row[col] = encoders[col].transform(
                    [inputs[col]]
                )[0]

            else:

                row[col] = inputs[col]

        input_df = pd.DataFrame(
            [row],
            columns=columns
        )

        prediction = model.predict(input_df)[0]

        st.subheader("📊 Prediction Result")

        if prediction == "Pass":

            st.success(f"✅ Student Result: {prediction}")

        else:

            st.error(f"❌ Student Result: {prediction}")

        # Confidence calculation
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_df)[0]

            confidence = max(probabilities) * 100

            st.write(f"**Confidence: {confidence:.2f}%**")

            st.progress(confidence / 100)

        # Details
        with st.expander("See Input Details"):

            st.dataframe(
                pd.DataFrame([inputs]),
                use_container_width=True
            )

    except Exception as e:

        st.error("Prediction failed.")

        st.exception(e)


st.divider()

st.caption(
    "Built with a Random Forest model · "
    "For educational demonstration purposes only."
)
