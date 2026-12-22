import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# -------------------------------------------------
# Page configuration
# -------------------------------------------------
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="wide"
)

# -------------------------------------------------
# Load the saved machine learning pipeline
# -------------------------------------------------
MODEL_PATH = Path(__file__).parent / "models" / "titanic_model.pkl"


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}\n"
            "Make sure titanic_model.pkl is inside the models folder."
        )
    return joblib.load(MODEL_PATH)


# -------------------------------------------------
# Application interface
# -------------------------------------------------
st.title("🚢 Titanic Survival Prediction")
st.write(
    "Enter the passenger details below to predict whether "
    "the passenger would have survived the Titanic disaster."
)

st.info(
    "This application uses the trained Random Forest pipeline "
    "saved from the Titanic project notebook."
)

try:
    model = load_model()
except Exception as error:
    st.error(f"Unable to load the model: {error}")
    st.stop()

st.divider()

st.subheader("Passenger Information")

with st.form("passenger_prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        pclass = st.selectbox(
            "Passenger class (Pclass)",
            options=[1, 2, 3],
            index=2,
            help="1 = First class, 2 = Second class, 3 = Third class"
        )

        sex = st.selectbox(
            "Gender (Sex)",
            options=["male", "female"]
        )

        age = st.number_input(
            "Age",
            min_value=0.0,
            max_value=100.0,
            value=25.0,
            step=1.0
        )

        fare = st.number_input(
            "Ticket fare (Fare)",
            min_value=0.0,
            value=32.20,
            step=1.0
        )

    with col2:
        sibsp = st.number_input(
            "Number of siblings/spouses aboard (SibSp)",
            min_value=0,
            max_value=10,
            value=0,
            step=1
        )

        parch = st.number_input(
            "Number of parents/children aboard (Parch)",
            min_value=0,
            max_value=10,
            value=0,
            step=1
        )

        embarked = st.selectbox(
            "Port of embarkation (Embarked)",
            options=["S", "C", "Q"],
            format_func=lambda x: {
                "S": "Southampton (S)",
                "C": "Cherbourg (C)",
                "Q": "Queenstown (Q)"
            }[x]
        )

    submitted = st.form_submit_button(
        "Predict Survival",
        type="primary",
        use_container_width=True
    )

# -------------------------------------------------
# Prediction
# -------------------------------------------------
if submitted:
    # These names and columns match X in pipelining.ipynb.
    input_data = pd.DataFrame(
        [{
            "Pclass": pclass,
            "Age": age,
            "SibSp": sibsp,
            "Parch": parch,
            "Fare": fare,
            "Sex": sex,
            "Embarked": embarked
        }],
        columns=[
            "Pclass",
            "Age",
            "SibSp",
            "Parch",
            "Fare",
            "Sex",
            "Embarked"
        ]
    )

    try:
        prediction = int(model.predict(input_data)[0])

        st.divider()
        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("The model predicts: SURVIVED")
        else:
            st.error("The model predicts: DID NOT SURVIVE")

        # Show probability when the classifier supports it.
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]
            classes = list(model.classes_)

            if 1 in classes:
                survival_probability = float(
                    probabilities[classes.index(1)]
                )
                non_survival_probability = 1 - survival_probability

                metric1, metric2 = st.columns(2)
                metric1.metric(
                    "Survival probability",
                    f"{survival_probability:.1%}"
                )
                metric2.metric(
                    "Non-survival probability",
                    f"{non_survival_probability:.1%}"
                )

                st.write("Survival probability")
                st.progress(survival_probability)

        with st.expander("View submitted passenger details"):
            st.dataframe(input_data, use_container_width=True)

        st.caption(
            "Note: This is a machine-learning prediction based on "
            "historical Titanic passenger data, not a certainty."
        )

    except Exception as error:
        st.error(f"Prediction failed: {error}")
        st.exception(error)

st.divider()
st.caption("Titanic Survival Prediction | Machine Learning + Streamlit")
