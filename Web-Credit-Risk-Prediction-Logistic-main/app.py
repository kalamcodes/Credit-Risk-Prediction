# ==========================================================
# CREDIT RISK PREDICTION
# USING LOGISTIC REGRESSION
# ==========================================================


# ==========================================================
# IMPORT LIBRARIES
# ==========================================================

import streamlit as st
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Credit Risk Prediction",
    page_icon="💳",
    layout="wide"
)
st.markdown(
    '<div class="subtitle">👨‍💻 Developed by KALAM KHAN</div>',
    unsafe_allow_html=True
)


# ==========================================================
# LOAD MODEL AND SCALER
# ==========================================================

@st.cache_resource
def load_resources():

    model = joblib.load(
        "credit_risk_model.pkl"
    )

    scaler = joblib.load(
        "credit_risk_scaler.pkl"
    )

    return model, scaler


model, scaler = load_resources()


# ==========================================================
# LOAD DATASET
# ==========================================================

@st.cache_data
def load_dataset():

    data = pd.read_csv(
        "credit_risk_dataset.csv"
    )

    return data


df = load_dataset()


# ==========================================================
# MODEL PERFORMANCE
# ==========================================================

@st.cache_data
def calculate_metrics(data):

    features = [
        "Income",
        "CreditScore",
        "LoanAmount"
    ]

    X = data[features]
    y = data["Risk"]

    X_scaled = scaler.transform(X)

    predictions = model.predict(
        X_scaled
    )

    accuracy = accuracy_score(
        y,
        predictions
    )

    precision = precision_score(
        y,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y,
        predictions,
        zero_division=0
    )

    cm = confusion_matrix(
        y,
        predictions
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": cm
    }


metrics = calculate_metrics(df)


# ==========================================================
# DEFAULT APPLICANT VALUES
# ==========================================================

default_values = {

    "Income": 50000.0,

    "CreditScore": 650,

    "LoanAmount": 100000.0
}


# ==========================================================
# SAMPLE APPLICANT
# ==========================================================

sample_applicant = {

    "Income": 85000.0,

    "CreditScore": 800,

    "LoanAmount": 70000.0
}


# ==========================================================
# INITIALIZE SESSION STATE
# ==========================================================

if "income" not in st.session_state:

    st.session_state.income = (
        default_values["Income"]
    )


if "credit_score" not in st.session_state:

    st.session_state.credit_score = (
        default_values["CreditScore"]
    )


if "loan_amount" not in st.session_state:

    st.session_state.loan_amount = (
        default_values["LoanAmount"]
    )


if "sample_loaded" not in st.session_state:

    st.session_state.sample_loaded = False


# ==========================================================
# SAMPLE APPLICANT FUNCTION
# ==========================================================

def load_sample_applicant():

    st.session_state.income = (
        sample_applicant["Income"]
    )

    st.session_state.credit_score = (
        sample_applicant["CreditScore"]
    )

    st.session_state.loan_amount = (
        sample_applicant["LoanAmount"]
    )

    st.session_state.sample_loaded = True


# ==========================================================
# RESET FORM FUNCTION
# ==========================================================

def reset_form():

    st.session_state.income = (
        default_values["Income"]
    )

    st.session_state.credit_score = (
        default_values["CreditScore"]
    )

    st.session_state.loan_amount = (
        default_values["LoanAmount"]
    )

    st.session_state.sample_loaded = False


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.title(
        "💳 Credit Risk Prediction"
    )

    st.markdown("---")

    st.subheader(
        "Project Information"
    )

    st.write(
        """
        This application predicts whether a loan
        applicant is likely to have low or high
        credit risk using a Logistic Regression
        machine learning model.
        """
    )

    st.markdown("---")

    st.write(
        "**Algorithm:** Logistic Regression"
    )

    st.write(
        "**Preprocessing:** StandardScaler"
    )

    st.write(
        f"**Dataset:** {len(df):,} Records"
    )

    st.write(
        "**Features:** 3 Applicant Parameters"
    )

    st.write(
        "**Target:** Risk"
    )

    st.write(
        "**Training Split:** 80%"
    )

    st.write(
        "**Testing Split:** 20%"
    )

    st.markdown("---")

    st.subheader(
        "Features Used"
    )

    st.write(
        "• Income"
    )

    st.write(
        "• Credit Score"
    )

    st.write(
        "• Loan Amount"
    )

    st.markdown("---")

    st.write(
        "**Risk Classes:**"
    )

    st.write(
        "• 0 = Low Risk"
    )

    st.write(
        "• 1 = High Risk"
    )

    st.markdown("---")

    st.write(
        "**Developer:** Danish Solkar"
    )


# ==========================================================
# MAIN TITLE
# ==========================================================

st.markdown(
    """
    <h1 style="text-align: center;">
        💳 Credit Risk Prediction
    </h1>
    """,
    unsafe_allow_html=True
)


st.markdown(
    """
    <p style="text-align: center;">
        Predict an applicant's credit risk using
        Machine Learning.
    </p>
    """,
    unsafe_allow_html=True
)


# ==========================================================
# PROJECT DESCRIPTION
# ==========================================================

st.info(
    """
    Enter the applicant's financial information below.
    The trained Logistic Regression model will analyze
    the input and provide a credit risk prediction along
    with separate Low Risk and High Risk probabilities.
    """
)


# ==========================================================
# SAMPLE APPLICANT
# ==========================================================

st.markdown("---")

st.subheader(
    "🧪 Try a Sample Applicant"
)


sample_col1, sample_col2, sample_col3 = st.columns(
    [2, 3, 2]
)


with sample_col2:

    st.button(
        "📋 Use Sample Applicant",
        use_container_width=True,
        on_click=load_sample_applicant
    )


# ==========================================================
# SAMPLE LOADED MESSAGE
# ==========================================================

if st.session_state.sample_loaded:

    st.success(
        "Sample applicant information has been loaded."
    )


# ==========================================================
# APPLICANT INFORMATION
# ==========================================================

st.markdown("---")

st.header(
    "👤 Applicant Information"
)


# ==========================================================
# INPUT FIELDS
# ==========================================================

input_col1, input_col2, input_col3 = st.columns(
    [1, 2, 1]
)

with input_col2:

    income = st.number_input(
        "💰 Income",
        min_value=0.0,
        max_value=1000000.0,
        step=1000.0,
        key="income"
    )

    credit_score = st.number_input(
        "📊 Credit Score",
        min_value=300,
        max_value=900,
        step=1,
        key="credit_score"
    )

    loan_amount = st.number_input(
        "🏦 Loan Amount",
        min_value=0.0,
        max_value=1000000.0,
        step=5000.0,
        key="loan_amount"
    )



# ==========================================================
# PREDICT BUTTON
# ==========================================================

st.markdown("---")


button_col1, button_col2, button_col3 = st.columns(
    [2, 3, 2]
)


with button_col2:

    predict_button = st.button(
        "🔍 Predict Credit Risk",
        use_container_width=True
    )


# ==========================================================
# RESET BUTTON
# ==========================================================

reset_col1, reset_col2, reset_col3 = st.columns(
    [2.5, 2, 2.5]
)


with reset_col2:

    st.button(
        "🔄 Reset Form",
        use_container_width=True,
        on_click=reset_form
    )


# ==========================================================
# MAKE PREDICTION
# ==========================================================

if predict_button:

    # ------------------------------------------------------
    # CREATE APPLICANT DATAFRAME
    # ------------------------------------------------------

    applicant = pd.DataFrame({

        "Income": [income],

        "CreditScore": [credit_score],

        "LoanAmount": [loan_amount]

    })


    # ------------------------------------------------------
    # SCALE INPUT DATA
    # ------------------------------------------------------

    applicant_scaled = scaler.transform(
        applicant
    )


    # ------------------------------------------------------
    # PREDICTION
    # ------------------------------------------------------

    with st.spinner(
        "Analyzing applicant information..."
    ):

        prediction = model.predict(
            applicant_scaled
        )

        probabilities = model.predict_proba(
            applicant_scaled
        )


    # ------------------------------------------------------
    # PROBABILITIES
    # ------------------------------------------------------

    # Model labels:
    # 0 = Low Risk
    # 1 = High Risk

    low_risk_probability = probabilities[0][0]

    high_risk_probability = probabilities[0][1]

    low_risk_percentage = (
        low_risk_probability * 100
    )

    high_risk_percentage = (
        high_risk_probability * 100
    )


    # ======================================================
    # PREDICTION RESULT
    # ======================================================

    st.markdown("---")

    st.header(
        "📊 Prediction Result"
    )


    # ======================================================
    # HIGH RISK RESULT
    # ======================================================

    if prediction[0] == 1:

        st.error(
            "⚠️ Credit Risk Prediction: High Risk"
        )

        st.subheader(
            "The applicant is predicted as High Risk"
        )

        st.write(
            """
            The model predicts that the applicant's
            financial characteristics are more likely
            to correspond to the high-risk class.
            Loan approval may require additional review.
            """
        )

        st.metric(
            label="High Risk Probability",
            value=f"{high_risk_percentage:.2f}%"
        )


    # ======================================================
    # LOW RISK RESULT
    # ======================================================

    else:

        st.success(
            "✅ Credit Risk Prediction: Low Risk"
        )

        st.subheader(
            "The applicant is predicted as Low Risk"
        )

        st.write(
            """
            The model predicts that the applicant's
            financial characteristics are more likely
            to correspond to the low-risk class.
            The applicant is considered less risky
            according to the trained model.
            """
        )

        st.metric(
            label="Low Risk Probability",
            value=f"{low_risk_percentage:.2f}%"
        )


    # ======================================================
    # PROBABILITY DISPLAY
    # ======================================================

    st.markdown("---")

    st.subheader(
        "📈 Prediction Possibilities"
    )


    probability_col1, probability_col2 = st.columns(2)


    # ------------------------------------------------------
    # LOW RISK
    # ------------------------------------------------------

    with probability_col1:

        st.subheader(
            "✅ Low Risk"
        )

        st.progress(
            low_risk_probability
        )

        st.write(
            f"Probability: **{low_risk_percentage:.2f}%**"
        )


    # ------------------------------------------------------
    # HIGH RISK
    # ------------------------------------------------------

    with probability_col2:

        st.subheader(
            "⚠️ High Risk"
        )

        st.progress(
            high_risk_probability
        )

        st.write(
            f"Probability: **{high_risk_percentage:.2f}%**"
        )


    st.info(
        """
        This prediction is generated by a machine
        learning model and should be used as a
        supporting assessment rather than the sole
        basis for a financial or lending decision.
        """
    )


# ==========================================================
# MODEL INFORMATION
# ==========================================================

with st.expander(
    "ℹ️ Model Information"
):

    info_col1, info_col2 = st.columns(2)


    # ------------------------------------------------------
    # LEFT COLUMN
    # ------------------------------------------------------

    with info_col1:

        st.write(
            "**Algorithm:** Logistic Regression"
        )

        st.write(
            f"**Dataset Size:** {len(df):,} Records"
        )

        st.write(
            "**Training Split:** 80%"
        )

        st.write(
            "**Testing Split:** 20%"
        )


    # ------------------------------------------------------
    # RIGHT COLUMN
    # ------------------------------------------------------

    with info_col2:

        st.write(
            "**Number of Features:** 3"
        )

        st.write(
            "**Target Variable:** Risk"
        )

        st.write(
            "**Model Type:** Binary Classification"
        )

        st.write(
            "**Preprocessing:** StandardScaler"
        )


    st.markdown("---")

    st.write(
        "**Features Used:**"
    )

    st.write(
        """
        Income, Credit Score, and Loan Amount.
        These numerical features are standardized
        using StandardScaler before being passed
        to the Logistic Regression model.
        """
    )


# ==========================================================
# MODEL PERFORMANCE
# ==========================================================

with st.expander(
    "📊 Model Performance"
):

    performance_col1, performance_col2 = st.columns(2)


    # ------------------------------------------------------
    # PERFORMANCE LEFT
    # ------------------------------------------------------

    with performance_col1:

        st.metric(
            "🎯 Accuracy",
            f"{metrics['accuracy'] * 100:.2f}%"
        )

        st.metric(
            "🔍 Precision",
            f"{metrics['precision'] * 100:.2f}%"
        )


    # ------------------------------------------------------
    # PERFORMANCE RIGHT
    # ------------------------------------------------------

    with performance_col2:

        st.metric(
            "📌 Recall",
            f"{metrics['recall'] * 100:.2f}%"
        )

        st.metric(
            "⚖️ F1 Score",
            f"{metrics['f1_score'] * 100:.2f}%"
        )


    # ======================================================
    # CONFUSION MATRIX
    # ======================================================

    st.markdown("---")

    st.subheader(
        "🔲 Confusion Matrix"
    )

    cm = metrics["confusion_matrix"]


    # Create compact dataframe

    cm_df = pd.DataFrame(

        cm,

        index=[
            "Actual Low Risk",
            "Actual High Risk"
        ],

        columns=[
            "Predicted Low Risk",
            "Predicted High Risk"
        ]
    )


    # Display confusion matrix

    cm_col1, cm_col2, cm_col3 = st.columns(
        [1, 2, 1]
    )


    with cm_col2:

        st.dataframe(
            cm_df,
            use_container_width=True,
            height=150
        )


# ==========================================================
# VIEW DATASET
# ==========================================================

with st.expander(
    "📂 View Dataset"
):

    st.write(
        "First 10 records from the training dataset:"
    )

    st.dataframe(
        df.head(10),
        use_container_width=True,
        height=350
    )


# ==========================================================
# DATASET INFORMATION
# ==========================================================

with st.expander(
    "📋 Dataset Information"
):

    dataset_col1, dataset_col2, dataset_col3 = st.columns(
        3
    )


    # ------------------------------------------------------
    # TOTAL RECORDS
    # ------------------------------------------------------

    with dataset_col1:

        st.metric(
            "Total Records",
            f"{len(df):,}"
        )


    # ------------------------------------------------------
    # TOTAL COLUMNS
    # ------------------------------------------------------

    with dataset_col2:

        st.metric(
            "Total Columns",
            len(df.columns)
        )


    # ------------------------------------------------------
    # MISSING VALUES
    # ------------------------------------------------------

    with dataset_col3:

        st.metric(
            "Missing Values",
            int(
                df.isnull().sum().sum()
            )
        )


# ==========================================================
# FOOTER
# ==========================================================

st.markdown("---")


footer_col1, footer_col2, footer_col3 = st.columns(
    [2, 3, 2]
)


with footer_col2:

    st.markdown(
        "### 💳 Credit Risk Prediction"
    )

    st.caption(
        "Machine Learning using Logistic Regression"
    )

    st.caption(
        "Built with Streamlit"
    )

    st.caption(
        "Developed by Danish Solkar"
    )