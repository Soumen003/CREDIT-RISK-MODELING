import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# -------------------- Page setup --------------------
st.set_page_config(
    page_title="Credit Risk Assessment",
    page_icon="💳",
    layout="wide",
)

st.title("💳 Credit Risk Assessment")
st.caption("A machine-learning demonstration using your trained XGBoost model.")
st.info(
    "This tool provides an experimental model prediction, not a lending decision "
    "or financial advice. Do not enter real customer-identifying information."
)

# -------------------- Model and encoders --------------------
BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "XGBoost_credit_model.pkl"
TARGET_ENCODER_PATH = BASE_DIR / "target_endcoder.pkl"

# These are the categorical columns included in your notebook's FEATURES list.
CATEGORICAL_ENCODERS = {
    "Sex": BASE_DIR / "Sex_encoder.pkl",
    "Housing": BASE_DIR / "Housing_encoder.pkl",
    "Saving accounts": BASE_DIR / "Saving accounts_encoder.pkl",
    "Checking account": BASE_DIR / "Checking account_encoder.pkl",
}

FEATURES = [
    "Age",
    "Sex",
    "Job",
    "Housing",
    "Saving accounts",
    "Checking account",
    "Credit amount",
    "Duration",
]


@st.cache_resource
def load_artifacts():
    required_files = [MODEL_PATH, TARGET_ENCODER_PATH, *CATEGORICAL_ENCODERS.values()]
    missing_files = [path.name for path in required_files if not path.exists()]

    if missing_files:
        raise FileNotFoundError(
            "Missing model files: " + ", ".join(missing_files)
        )

    model = joblib.load(MODEL_PATH)
    target_encoder = joblib.load(TARGET_ENCODER_PATH)
    encoders = {
        column: joblib.load(path)
        for column, path in CATEGORICAL_ENCODERS.items()
    }
    return model, target_encoder, encoders


try:
    model, target_encoder, encoders = load_artifacts()
except Exception as error:
    st.error(f"Could not load the trained model or encoders: {error}")
    st.markdown(
        """
        **Check that these files are in the same folder as `app.py`:**
        - `XGBoost_credit_model.pkl`
        - `target_endcoder.pkl`
        - `Sex_encoder.pkl`
        - `Housing_encoder.pkl`
        - `Saving accounts_encoder.pkl`
        - `Checking account_encoder.pkl`
        """
    )
    st.stop()


# -------------------- Input form --------------------
st.subheader("Applicant information")
st.write("Enter the applicant details, then click **Assess credit risk**.")

with st.form("credit_risk_form"):
    left, right = st.columns(2)

    with left:
        age = st.number_input("Age (years)", min_value=18, max_value=100, value=30, step=1)

        sex = st.selectbox(
            "Sex",
            options=list(encoders["Sex"].classes_),
        )

        job = st.selectbox(
            "Job category",
            options=[0, 1, 2, 3],
            format_func=lambda value: {
                0: "0 — Unskilled / non-resident",
                1: "1 — Unskilled / resident",
                2: "2 — Skilled",
                3: "3 — Highly skilled",
            }[value],
        )

        housing = st.selectbox(
            "Housing",
            options=list(encoders["Housing"].classes_),
        )

    with right:
        saving_accounts = st.selectbox(
            "Saving accounts",
            options=list(encoders["Saving accounts"].classes_),
        )

        checking_account = st.selectbox(
            "Checking account",
            options=list(encoders["Checking account"].classes_),
        )

        credit_amount = st.number_input(
            "Credit amount",
            min_value=1,
            max_value=1000000,
            value=3000,
            step=100,
        )

        duration = st.number_input(
            "Loan duration (months)",
            min_value=1,
            max_value=120,
            value=12,
            step=1,
        )

    submitted = st.form_submit_button(
        "Assess credit risk",
        type="primary",
        use_container_width=True,
    )


# -------------------- Prediction --------------------
if submitted:
    try:
        # Apply the SAME LabelEncoders used while training.
        input_values = {
            "Age": int(age),
            "Sex": int(encoders["Sex"].transform([sex])[0]),
            "Job": int(job),
            "Housing": int(encoders["Housing"].transform([housing])[0]),
            "Saving accounts": int(
                encoders["Saving accounts"].transform([saving_accounts])[0]
            ),
            "Checking account": int(
                encoders["Checking account"].transform([checking_account])[0]
            ),
            "Credit amount": int(credit_amount),
            "Duration": int(duration),
        }

        # Keep exactly the same feature order as the training notebook.
        input_df = pd.DataFrame([input_values], columns=FEATURES)

        prediction = int(model.predict(input_df)[0])
        predicted_label = str(target_encoder.inverse_transform([prediction])[0]).lower()

        st.divider()
        st.subheader("Assessment result")

        if predicted_label == "bad":
            st.error("Model prediction: Bad credit risk")
        elif predicted_label == "good":
            st.success("Model prediction: Good credit risk")
        else:
            st.warning(f"Model prediction: {predicted_label.title()}")

        # Show class probabilities when the model supports predict_proba.
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_df)[0]
            class_labels = target_encoder.inverse_transform(model.classes_.astype(int))

            probability_by_label = {
                str(label).lower(): float(probability)
                for label, probability in zip(class_labels, probabilities)
            }

            bad_probability = probability_by_label.get("bad")
            good_probability = probability_by_label.get("good")

            col1, col2 = st.columns(2)

            if bad_probability is not None:
                col1.metric("Estimated bad-risk probability", f"{bad_probability:.1%}")
            if good_probability is not None:
                col2.metric("Estimated good-risk probability", f"{good_probability:.1%}")

            if bad_probability is not None:
                st.progress(bad_probability, text="Model-estimated bad-risk probability")

        st.caption(
            "Probabilities are model outputs, not calibrated guarantees. "
            "This prototype should not be used as the sole basis for approving or rejecting a loan."
        )

        with st.expander("View encoded model input"):
            st.dataframe(input_df, use_container_width=True)

    except ValueError as error:
        st.error(
            "An input value was not recognized by the saved training encoder. "
            "Make sure the encoder files came from the same notebook run as the model."
        )
        st.exception(error)
    except Exception as error:
        st.error("Prediction failed. Check that the model and encoder files match.")
        st.exception(error)


with st.sidebar:
    st.header("About this project")
    st.write("**Model:** XGBoost Classifier")
    st.write("**Dataset:** German Credit dataset")
    st.write("**Task:** Binary credit-risk classification")
    st.caption(
        "The app uses the model and LabelEncoders exported from the training notebook. "
        "Keep those artifacts together with this app."
    )
