
# ============================================
# CUSTOMER CHURN ANALYTICS DASHBOARD
# ============================================

import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================
# 1. PAGE CONFIGURATION
# ============================================

st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide"
)


# ============================================
# 2. LOAD DATA AND MODEL
# ============================================

@st.cache_data
def load_data():
    return pd.read_csv("data/Telco-Customer-Churn.csv")


@st.cache_resource
def load_model():
    return joblib.load("models/best_model.joblib")


@st.cache_data
def load_model_results():
    return pd.read_csv("models/model_comparison.csv")


try:
    df = load_data()
    model = load_model()
    model_results = load_model_results()

except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()


# ============================================
# 3. SIDEBAR NAVIGATION
# ============================================

st.sidebar.title("📊 Churn Analytics")

st.sidebar.write("Machine Learning Dashboard")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Predict Churn",
        "Model Performance"
    ]
)

st.sidebar.divider()

st.sidebar.success("ML Model: Logistic Regression")

st.sidebar.caption(
    "Built with Python, Scikit-learn, "
    "Pandas and Streamlit"
)


# ============================================
# 4. DASHBOARD PAGE
# ============================================

if page == "Dashboard":

    st.title("📊 Customer Churn Dashboard")

    st.write(
        "Analyse customer behaviour and identify "
        "patterns associated with telecom customer churn."
    )

    st.divider()

    # Calculate statistics

    total_customers = len(df)

    churned = (df["Churn"] == "Yes").sum()

    retained = (df["Churn"] == "No").sum()

    churn_rate = (churned / total_customers) * 100

    avg_monthly = df["MonthlyCharges"].mean()

    # KPI CARDS

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "Churned Customers",
        f"{churned:,}"
    )

    col3.metric(
        "Retained Customers",
        f"{retained:,}"
    )

    col4.metric(
        "Churn Rate",
        f"{churn_rate:.2f}%"
    )

    st.divider()

    # CHURN DISTRIBUTION

    st.subheader("Customer Churn Distribution")

    col1, col2 = st.columns(2)

    with col1:

        fig, ax = plt.subplots(figsize=(6, 4))

        sns.countplot(
            data=df,
            x="Churn",
            hue="Churn",
            palette=["#16A085", "#E76F51"],
            legend=False,
            ax=ax
        )

        ax.set_title("Churn vs Retained Customers")
        ax.set_xlabel("Customer Status")
        ax.set_ylabel("Number of Customers")

        st.pyplot(fig)
        plt.close(fig)

    with col2:

        fig, ax = plt.subplots(figsize=(6, 4))

        churn_counts = df["Churn"].value_counts()

        ax.pie(
            churn_counts,
            labels=churn_counts.index,
            autopct="%1.1f%%",
            startangle=90,
            colors=["#16A085", "#E76F51"]
        )

        ax.set_title("Customer Churn Percentage")

        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    # CONTRACT ANALYSIS

    st.subheader("Churn by Contract Type")

    contract_data = pd.crosstab(
        df["Contract"],
        df["Churn"],
        normalize="index"
    ) * 100

    st.bar_chart(contract_data)

    st.caption(
        "This chart shows the percentage of churned "
        "and retained customers within each contract type."
    )

    st.divider()

    # MONTHLY CHARGES

    st.subheader("Monthly Charges vs Churn")

    fig, ax = plt.subplots(figsize=(9, 4))

    sns.boxplot(
        data=df,
        x="Churn",
        y="MonthlyCharges",
        hue="Churn",
        palette=["#16A085", "#E76F51"],
        legend=False,
        ax=ax
    )

    ax.set_title("Monthly Charges by Customer Status")

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # TENURE ANALYSIS

    st.subheader("Customer Tenure vs Churn")

    fig, ax = plt.subplots(figsize=(9, 4))

    sns.boxplot(
        data=df,
        x="Churn",
        y="tenure",
        hue="Churn",
        palette=["#16A085", "#E76F51"],
        legend=False,
        ax=ax
    )

    ax.set_title("Customer Tenure by Churn Status")

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.metric(
        "Average Monthly Charges",
        f"${avg_monthly:.2f}"
    )


# ============================================
# 5. CUSTOMER PREDICTION PAGE
# ============================================

elif page == "Predict Churn":

    st.title("🔍 Customer Churn Prediction")

    st.write(
        "Enter customer details to predict "
        "their probability of leaving the company."
    )

    st.divider()

    threshold = st.slider(
        "Churn classification threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Adjust the probability cutoff used to classify a customer."
    )

    with st.form("customer_form"):

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Personal Information")

            gender = st.selectbox(
                "Gender", ["Male", "Female"]
            )

            senior = st.selectbox(
                "Senior Citizen", [0, 1]
            )

            partner = st.selectbox(
                "Has Partner?", ["Yes", "No"]
            )

            dependents = st.selectbox(
                "Has Dependents?", ["Yes", "No"]
            )

            st.subheader("Subscription Details")

            tenure = st.slider(
                "Customer Tenure",
                0, 72, 12
            )

            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

            phone = st.selectbox(
                "Phone Service", ["Yes", "No"]
            )

            multiple = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )

            paperless = st.selectbox(
                "Paperless Billing", ["Yes", "No"]
            )

        with col2:

            st.subheader("Internet Services")

            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

            backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

            device = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

            tech = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

            tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

            movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

            st.subheader("Billing Information")

            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

            monthly = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                max_value=200.0,
                value=70.0
            )

            total = st.number_input(
                "Total Charges",
                min_value=0.0,
                max_value=10000.0,
                value=840.0
            )

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True
        )

    if submitted:

        customer = pd.DataFrame([{

            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": device,
            "TechSupport": tech,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total

        }])

        probability = model.predict_proba(customer)[0][1]

        prediction = int(probability >= threshold)

        st.divider()

        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        col1.metric(
            "Churn Probability",
            f"{probability * 100:.2f}%"
        )

        col2.metric(
            "Prediction",
            "Churn" if prediction == 1 else "No Churn"
        )

        st.progress(float(probability))

        if prediction == 1:

            st.error(
                "⚠️ This customer is predicted to churn."
            )

            st.write(
                "Consider reviewing the customer's "
                "experience and possible retention options."
            )

        else:

            st.success(
                "✅ This customer is predicted to stay."
            )

            st.write(
                "The model predicts a lower likelihood of churn."
            )

        st.caption(
            f"Classification threshold: {threshold:.0%}. "
            "Probability is a model estimate, not a guarantee."
        )


# ============================================
# 6. MODEL PERFORMANCE PAGE
# ============================================

elif page == "Model Performance":

    st.title("📈 Model Performance Analysis")

    st.write(
        "Compare the performance of the three "
        "machine learning algorithms."
    )

    st.divider()

    st.subheader("Validation Model Comparison")

    st.dataframe(
        model_results.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1 Score": "{:.2%}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("F1 Score Comparison")

    chart_data = model_results.set_index("Model")[
        ["F1 Score"]
    ]

    st.bar_chart(chart_data)

    st.subheader("Accuracy Comparison")

    accuracy_data = model_results.set_index("Model")[
        ["Accuracy"]
    ]

    st.bar_chart(accuracy_data)

    st.subheader("Precision and Recall Comparison")

    comparison = model_results.set_index("Model")[
        ["Precision", "Recall"]
    ]

    st.bar_chart(comparison)

    st.divider()

    st.info(
        "Logistic Regression was selected using the "
        "highest validation F1-score. Final test results "
        "are reported separately in final_test_results.csv."
    )


# ============================================
# 7. FOOTER
# ============================================

st.sidebar.divider()

st.sidebar.caption(
    "Customer Churn Prediction | Machine Learning Project"
)
