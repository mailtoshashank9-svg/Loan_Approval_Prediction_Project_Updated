import streamlit as st
from backend import train_model, predict_application


st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="centered"
)

st.title("Loan Approval Prediction")
st.write(
    "Enter the applicant's details to estimate the historical "
    "loan approval outcome using the trained Logistic Regression model."
)
st.caption("Academic AIML project · Educational prototype only")


@st.cache_resource(show_spinner="Training the model from the local dataset...")
def get_model():
    return train_model()


try:
    model, feature_columns, record_count = get_model()
    st.success(f"Model ready · trained using {record_count} labelled records")
except Exception as exc:
    st.error("The model could not be loaded.")
    st.info(
        "Check that data/loan_approval_dataset.csv exists. "
        "You can create it by running download_dataset.bat."
    )
    st.exception(exc)
    st.stop()


st.subheader("Applicant details")

with st.form("loan_application"):
    left, right = st.columns(2)

    with left:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self-employed", ["No", "Yes"])
        property_area = st.selectbox(
            "Property area", ["Urban", "Semiurban", "Rural"]
        )

    with right:
        applicant_income = st.number_input(
            "Applicant income", min_value=0, value=5000, step=100
        )
        coapplicant_income = st.number_input(
            "Co-applicant income", min_value=0, value=0, step=100
        )
        loan_amount = st.number_input(
            "Loan amount (dataset units: thousands)",
            min_value=1, value=120, step=5
        )
        loan_term = st.selectbox(
            "Loan term (months)",
            [360, 180, 120, 240, 300, 84, 60, 36, 12]
        )
        credit_history_text = st.selectbox(
            "Credit history",
            ["Meets guidelines (1)", "Does not meet guidelines (0)"]
        )

    submitted = st.form_submit_button(
        "Predict loan status",
        use_container_width=True
    )


if submitted:
    applicant = {
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": (
            1 if credit_history_text.startswith("Meets") else 0
        ),
        "Property_Area": property_area
    }

    try:
        result = predict_application(
            model=model,
            feature_columns=feature_columns,
            applicant_data=applicant
        )

        st.divider()
        st.subheader("Prediction result")

        if result["prediction"] == 1:
            st.success("Predicted outcome: Loan approved (Y)")
        else:
            st.warning("Predicted outcome: Loan not approved (N)")

        st.metric(
            "Model-estimated probability of approval",
            f"{result['approval_probability']:.1%}"
        )
        st.progress(result["approval_probability"])

        st.caption(
            "This probability is a model estimate based on historical "
            "applications. It is not a guarantee or a real lending decision."
        )

    except Exception as exc:
        st.error("Unable to generate a prediction.")
        st.exception(exc)


with st.expander("About the model and dataset"):
    st.write("**Algorithm:** Logistic Regression")
    st.write(f"**Training records:** {record_count}")
    st.write("**Target:** Loan_Status (Y = approved, N = not approved)")
    st.write(
        "**Preprocessing:** median imputation and standard scaling for "
        "numerical fields; most-frequent imputation and one-hot encoding "
        "for categorical fields."
    )
    st.write(
        "The model is fitted on all labelled rows when the app starts. "
        "The 86.2% accuracy reported in the notebook comes from a separate "
        "80:20 hold-out evaluation; it is not the app's live accuracy."
    )
    st.write(
        "This is an educational project and should not be used to make "
        "actual lending or credit decisions."
    )
