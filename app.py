import logging
import math
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).with_name("xgb_churn_pipeline.pkl")
FEATURES = ["Age", "Gender", "Tenure", "MonthlyCharges", "InternetService"]
GENDER_CODES = {"Female": 1, "Male": 0}
SERVICE_LABELS = {"Unknown": "No internet service"}


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    if list(model.feature_names_in_) != FEATURES or list(model.classes_) != [0, 1]:
        raise ValueError("Unexpected model schema or churn classes.")
    return model


def predict_churn(model, age, gender, tenure, charges, service):
    row = pd.DataFrame(
        [[age, GENDER_CODES[gender], tenure, charges, service]],
        columns=FEATURES,
    )
    probability = float(model.predict_proba(row)[0, 1])
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Invalid model probability.")
    return probability


def main():
    st.set_page_config(page_title="Customer Churn", layout="centered")
    st.title("Customer churn prediction")
    st.caption("Estimate churn risk for a customer using their account and service details.")

    try:
        model = load_model()
        encoder = model.named_steps["preprocessing"].named_transformers_["categorical"]
        service_options = encoder.categories_[0].tolist()
    except Exception:
        logging.exception("Could not load the churn model")
        st.error("Could not load the trained model. Check the pipeline file and installed dependencies.")
        return

    with st.form("customer"):
        st.subheader("Customer details")
        profile, account = st.columns(2)
        with profile:
            age = st.number_input("Age", min_value=12, max_value=83, value=45, step=1)
            gender = st.selectbox("Gender", list(GENDER_CODES))
        with account:
            tenure = st.slider("Tenure (months)", min_value=0, max_value=122, value=13)
            charges = st.number_input(
                "Monthly charges", min_value=30.0, max_value=119.96, value=74.06,
                step=0.01, format="%.2f",
            )
            service = st.selectbox(
                "Internet service", service_options,
                index=service_options.index("Fiber Optic"),
                format_func=lambda option: SERVICE_LABELS.get(option, option),
            )
        submitted = st.form_submit_button("Predict churn", type="primary", width="stretch")

    if submitted:
        st.session_state.pop("churn_probability", None)
        try:
            st.session_state["churn_probability"] = predict_churn(
                model, age, gender, tenure, charges, service
            )
        except Exception:
            logging.exception("Churn prediction failed")
            st.error("Could not score this customer. Check the inputs and try again.")

    if "churn_probability" in st.session_state:
        probability = st.session_state["churn_probability"]
        with st.container(border=True):
            churn, stay = st.columns(2)
            churn.metric("Estimated churn probability", f"{probability:.1%}")
            stay.metric("Estimated stay probability", f"{1 - probability:.1%}")
            st.progress(probability, text="Churn probability")
            label = "Churn" if probability > 0.5 else "Stay"
            st.caption(f"Predicted class at the default 50% cutoff: {label}.")


if __name__ == "__main__":
    main()
